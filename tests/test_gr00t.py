import socket
import threading

import numpy as np
import pytest

from robo_eval.core import Units
from robo_eval.core.spaces import ActionKind
from robo_eval.embodiments import get_embodiment, so101
from robo_eval.policies import PolicyRunner, make_policy

SO101 = get_embodiment("so101")
HOME = np.array(so101.HOME_RAD)


def _obs(q=HOME):
    from robo_eval.core import Observation

    imgs = {c.name: np.full((8, 10, 3), i, np.uint8) for i, c in enumerate(SO101.cameras)}
    return Observation(joint_pos=q, images=imgs)


class FakeClient:
    def __init__(self, T=16):
        self.T, self.requests, self.resets = T, [], 0

    def ping(self):
        return True

    def reset(self, options=None):
        self.resets += 1
        return {}

    def get_action(self, obs, options=None):
        self.requests.append(obs)
        arm = np.tile(np.arange(5, dtype=np.float32), (1, self.T, 1))
        grip = np.full((1, self.T, 1), 50.0, np.float32)
        return {"single_arm": arm, "gripper": grip}, {}


def test_request_layout_matches_workshop():
    client = FakeClient()
    pol = make_policy("gr00t", SO101, client=client, camera_map={"ego": "wrist", "external_D455": "front"})
    pol.reset("pour it")
    req = pol.build_request(_obs())
    assert set(req) == {"video", "state", "language"}
    assert req["video"]["wrist"].shape == (1, 1, 8, 10, 3) and req["video"]["wrist"].dtype == np.uint8
    assert req["video"]["front"][0, 0, 0, 0, 0] == 1
    assert req["state"]["single_arm"].shape == (1, 1, 5) and req["state"]["gripper"].shape == (1, 1, 1)
    assert req["state"]["single_arm"].dtype == np.float32
    np.testing.assert_allclose(req["state"]["single_arm"][0, 0], so101.to_native(HOME)[:5], rtol=1e-6)
    assert req["language"] == {"annotation.human.task_description": [["pour it"]]}


def test_response_to_chunk_and_runner():
    client = FakeClient(T=16)
    pol = make_policy("gr00t", SO101, client=client)
    runner = PolicyRunner(pol, action_horizon=8)
    runner.reset("x")
    assert client.resets == 1
    chunk = pol.parse_response(client.get_action(None)[0])
    assert chunk.actions.shape == (16, 6) and chunk.space.units == Units.NATIVE
    assert chunk.space.kind == ActionKind.JOINT_POS
    np.testing.assert_allclose(chunk.actions[0], [0, 1, 2, 3, 4, 50])
    for _ in range(9):
        target = runner.step(_obs())
    assert runner.num_queries == 2
    np.testing.assert_allclose(target, so101.from_native(np.array([0, 1, 2, 3, 4, 50.0])))


def test_bad_responses():
    pol = make_policy("gr00t", SO101, client=FakeClient())
    with pytest.raises(KeyError, match="gripper"):
        pol.parse_response({"single_arm": np.zeros((1, 4, 5))})
    with pytest.raises(ValueError, match="horizons"):
        pol.parse_response({"single_arm": np.zeros((1, 4, 5)), "gripper": np.zeros((1, 3, 1))})
    with pytest.raises(KeyError, match="cameras"):
        make_policy("gr00t", SO101, client=FakeClient(), camera_map={"nope": "x"}).build_request(_obs())


def _free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def test_wire_roundtrip_with_workshop_server():
    """Real ZMQ + msgpack round trip through the workshop's PolicyServer/PolicyClient."""
    pytest.importorskip("zmq")
    pytest.importorskip("msgpack")
    from sim_to_real_so101.gr00t_client.server_client import PolicyServer

    class EchoPolicy:
        def __init__(self):
            self.seen = None

        def get_action(self, observation, options=None):
            self.seen = observation
            return FakeClient(T=4).get_action(observation)

        def reset(self, options=None):
            return {}

    port = _free_port()
    echo = EchoPolicy()
    server = PolicyServer(echo, host="127.0.0.1", port=port)
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    pol = make_policy("gr00t", SO101, host="127.0.0.1", port=port, timeout_ms=5000)
    try:
        pol.connect()
        pol.reset("stack")
        chunk = pol.infer(_obs())
        assert chunk.actions.shape == (4, 6)
        assert echo.seen["video"]["ego"].shape == (1, 1, 8, 10, 3)
        assert echo.seen["language"]["annotation.human.task_description"] == [["stack"]]
    finally:
        pol._client.kill_server()
        pol.close()
        thread.join(timeout=5)
        server.socket.close(linger=0)
    assert not thread.is_alive()


def test_timeout_raises_instead_of_hanging():
    pytest.importorskip("zmq")
    pol = make_policy("gr00t", SO101, host="127.0.0.1", port=_free_port(), timeout_ms=300)
    with pytest.raises(ConnectionError):
        pol.connect()  # nothing listening: ping times out
    with pytest.raises(TimeoutError):
        pol.reset("x")  # the socket was recreated and times out again instead of hanging
    pol.close()
