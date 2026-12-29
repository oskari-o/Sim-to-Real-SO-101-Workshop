import threading

import numpy as np
import pytest

from robo_eval.core import Observation
from robo_eval.core.spaces import ActionKind, DeltaAnchor
from robo_eval.embodiments import get_embodiment, so101
from robo_eval.policies import PolicyRunner, make_policy
from robo_eval.policies.openpi import packb, resize_with_pad, unpackb

SO101 = get_embodiment("so101")
HOME = np.array(so101.HOME_RAD)


def _obs(q=HOME):
    imgs = {"ego": np.full((480, 640, 3), 10, np.uint8), "external_D455": np.full((480, 640, 3), 20, np.uint8)}
    return Observation(joint_pos=q, images=imgs)


def test_msgpack_numpy_roundtrip():
    obj = {"a": np.arange(6, dtype=np.float32).reshape(2, 3), "b": np.float64(1.5), "c": "text", "d": [1, 2]}
    out = unpackb(packb(obj))
    np.testing.assert_array_equal(out["a"], obj["a"])
    assert out["a"].dtype == np.float32 and out["b"] == 1.5 and out["c"] == "text"
    with pytest.raises(ValueError):
        packb({"x": np.array([object()])})


def test_resize_with_pad_letterboxes():
    img = np.full((480, 640, 3), 200, np.uint8)
    out = resize_with_pad(img, 224, 224)
    assert out.shape == (224, 224, 3)
    assert out[0, 0, 0] == 0 and out[112, 112, 0] == 200  # 640x480 -> 224x168 with 28 px bars
    assert out[27, 112, 0] == 0 and out[28, 112, 0] == 200
    assert resize_with_pad(img, 480, 640) is img


def test_libero_and_droid_layouts():
    pol = make_policy("openpi", SO101, conn=object())
    pol.reset("pick it")
    req = pol.build_request(_obs())
    assert set(req) == {"observation/image", "observation/wrist_image", "observation/state", "prompt"}
    assert req["observation/image"].shape == (224, 224, 3) and req["observation/image"][112, 112, 0] == 20
    assert req["observation/state"].dtype == np.float32
    np.testing.assert_allclose(req["observation/state"], so101.to_native(HOME), rtol=1e-6)
    assert req["prompt"] == "pick it"

    pol = make_policy("openpi", SO101, conn=object(), layout="droid", image_size=None, state_units="sim")
    req = pol.build_request(_obs())
    assert req["observation/exterior_image_1_left"].shape == (480, 640, 3)
    assert req["observation/joint_position"].shape == (5,) and req["observation/gripper_position"].shape == (1,)
    np.testing.assert_allclose(req["observation/joint_position"], HOME[:5], rtol=1e-6)
    with pytest.raises(ValueError, match="layout"):
        make_policy("openpi", SO101, layout="aloha")


def test_action_kinds():
    a = np.zeros((3, 8))  # padded beyond 6 joints: extra columns dropped
    a[:, 0] = [1, 2, 3]
    a[:, 5] = 40
    pos = make_policy("openpi", SO101, conn=object()).parse_response({"actions": a})
    assert pos.actions.shape == (3, 6) and pos.space.kind == ActionKind.JOINT_POS

    delta = make_policy("openpi", SO101, conn=object(), action_kind="joint_delta").parse_response({"actions": a})
    assert delta.space.delta_anchor == DeltaAnchor.CHUNK_START and delta.space.absolute_joints == (5,)
    t = SO101.to_sim_joint_targets(delta, HOME)
    nat0 = so101.to_native(HOME)
    np.testing.assert_allclose(so101.to_native(t)[:, 0], nat0[0] + np.array([1, 2, 3]))  # relative to chunk start
    np.testing.assert_allclose(so101.to_native(t)[:, 5], 40)  # gripper absolute

    vel = make_policy("openpi", SO101, conn=object(), action_kind="joint_velocity", units="sim",
                      velocity_dt=0.5).parse_response({"actions": a})
    t = SO101.to_sim_joint_targets(vel, HOME)
    np.testing.assert_allclose(t[:, 0] - HOME[0], [0.5, 1.5, 3.0])  # integrated: 0.5*(1, 1+2, 1+2+3)
    np.testing.assert_allclose(t[:, 5], 40)

    with pytest.raises(ValueError, match="velocity_dt"):
        make_policy("openpi", SO101, action_kind="joint_velocity")
    with pytest.raises(ValueError, match=">= 6"):
        make_policy("openpi", SO101, conn=object()).parse_response({"actions": np.zeros((3, 4))})


def test_steps_per_action_repeats_rows():
    pol = make_policy("hold", SO101)
    runner = PolicyRunner(pol, steps_per_action=3)
    runner.reset("x")
    for _ in range(3):
        runner.step(_obs())
    assert runner.num_queries == 1
    runner.step(_obs())
    assert runner.num_queries == 2
    with pytest.raises(ValueError):
        PolicyRunner(pol, steps_per_action=0)


def _serve(handler):
    """A websocket server on an OS-assigned port speaking the openpi protocol."""
    ws = pytest.importorskip("websockets.sync.server")
    server = ws.serve(handler, "127.0.0.1", 0, compression=None, max_size=None)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, thread, server.socket.getsockname()[1]


def test_websocket_roundtrip_and_errors():
    seen = []

    def handler(conn):
        conn.send(packb({"model": "pi05_test", "action_horizon": 10}))
        for msg in conn:
            obs = unpackb(msg)
            seen.append(obs)
            if obs["prompt"] == "fail":
                conn.send("Traceback: boom")  # openpi sends errors as text frames
                continue
            conn.send(packb({"actions": np.tile(so101.to_native(HOME), (10, 1)).astype(np.float32),
                             "policy_timing": {"infer_ms": 12.0}}))

    server, thread, port = _serve(handler)
    pol = make_policy("openpi", SO101, host="127.0.0.1", port=port, timeout_s=5)
    try:
        pol.connect()
        assert pol.server_metadata["model"] == "pi05_test"
        assert pol.describe()["server_metadata"]["model"] == "pi05_test"
        runner = PolicyRunner(pol)
        runner.reset("stack the cubes")
        target = runner.step(_obs())
        np.testing.assert_allclose(target, HOME, atol=1e-5)
        assert seen[0]["prompt"] == "stack the cubes" and seen[0]["observation/image"].shape == (224, 224, 3)
        pol.reset("fail")
        with pytest.raises(RuntimeError, match="boom"):
            pol.infer(_obs())
    finally:
        pol.close()
        server.shutdown()
        thread.join(timeout=5)


def test_connect_errors():
    pytest.importorskip("websockets")
    import socket

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    with pytest.raises(ConnectionError):
        make_policy("openpi", SO101, host="127.0.0.1", port=port, connect_timeout_s=2).connect()
    with pytest.raises(RuntimeError, match="connect"):
        make_policy("openpi", SO101).infer(_obs())


def test_server_that_never_answers_times_out():
    def handler(conn):
        conn.send(packb({}))
        for _ in conn:
            pass  # swallow requests

    server, thread, port = _serve(handler)
    pol = make_policy("openpi", SO101, host="127.0.0.1", port=port, timeout_s=0.3)
    try:
        pol.connect()
        with pytest.raises(TimeoutError):
            pol.infer(_obs())
    finally:
        pol.close()
        server.shutdown()
        thread.join(timeout=5)
