import numpy as np
import pytest

from robo_eval.core import (
    ActionChunk,
    ActionKind,
    ActionSpace,
    CameraSpec,
    DeltaAnchor,
    EmbodimentSpec,
    GripperMode,
    Observation,
    Registry,
    Units,
)


def _to_native(q):
    return np.asarray(q) * 10.0 + 5.0


def _from_native(q):
    return (np.asarray(q) - 5.0) / 10.0


def _toy(**kw):
    base = dict(
        name="toy",
        joint_names=("a", "b", "g"),
        gripper_joint_names=("g",),
        home_joint_pos=(0.0, 0.0, 0.0),
        native_joint_names=("A", "B", "G"),
        to_native=_to_native,
        from_native=_from_native,
        cameras=(CameraSpec("wrist", "wrist", 4, 4),),
    )
    base.update(kw)
    return EmbodimentSpec(**base)


def test_registry_errors_suggest_names():
    r = Registry("thing")
    r.register("franka", 1)
    with pytest.raises(ValueError):
        r.register("franka", 2)
    r.register("franka", 3, overwrite=True)
    assert r.get("franka") == 3
    with pytest.raises(KeyError, match="did you mean 'franka'"):
        r.get("frank")


def test_embodiment_validation():
    with pytest.raises(ValueError, match="gripper"):
        _toy(gripper_joint_names=("x",))
    with pytest.raises(ValueError, match="home_joint_pos"):
        _toy(home_joint_pos=(0.0,))
    e = _toy()
    assert e.arm_indices == [0, 1] and e.gripper_indices == [2]
    assert e.cameras_with_role("wrist")[0].name == "wrist"
    with pytest.raises(KeyError):
        e.camera("nope")


def test_native_dict_roundtrip():
    e = _toy()
    d = e.native_dict([0.1, 0.2, 0.3])
    assert list(d) == ["A", "B", "G"] and d["B"] == pytest.approx(7.0)
    np.testing.assert_allclose(e.from_native_dict(d), [0.1, 0.2, 0.3])
    with pytest.raises(KeyError):
        e.from_native_dict({"A": 1.0})


@pytest.mark.parametrize(
    "space,actions,expected",
    [
        (ActionSpace(ActionKind.JOINT_POS, Units.SIM), [[1, 2, 3]], [[1, 2, 3]]),
        (ActionSpace(ActionKind.JOINT_POS, Units.NATIVE), [[15, 25, 35]], [[1, 2, 3]]),
        # chunk-start anchored (openpi / GR00T): every row relative to the state at prediction time
        (ActionSpace(ActionKind.JOINT_DELTA, Units.SIM), [[1, 0, 0], [2, 0, 0]], [[1.5, 0.5, 0.5], [2.5, 0.5, 0.5]]),
        (ActionSpace(ActionKind.JOINT_DELTA, Units.NATIVE), [[10, 0, 0], [20, 0, 0]], [[1.5, 0.5, 0.5], [2.5, 0.5, 0.5]]),
        # cumulative: each row relative to the previous one
        (ActionSpace(ActionKind.JOINT_DELTA, Units.SIM, DeltaAnchor.CUMULATIVE), [[1, 0, 0], [1, 0, 0]], [[1.5, 0.5, 0.5], [2.5, 0.5, 0.5]]),
        (ActionSpace(ActionKind.JOINT_DELTA, Units.NATIVE, DeltaAnchor.CUMULATIVE), [[10, 0, 0], [10, 0, 0]], [[1.5, 0.5, 0.5], [2.5, 0.5, 0.5]]),
        # gripper absolute inside a delta chunk (openpi's mask); native 25 -> sim 2.0
        (ActionSpace(ActionKind.JOINT_DELTA, Units.NATIVE, absolute_joints=(2,)), [[10, 0, 25]], [[1.5, 0.5, 2.0]]),
    ],
)
def test_to_sim_joint_targets(space, actions, expected):
    e = _toy()
    out = e.to_sim_joint_targets(ActionChunk(np.array(actions, float), space), [0.5, 0.5, 0.5])
    np.testing.assert_allclose(out, expected)


def test_batched_state_rejected():
    e = _toy()
    with pytest.raises(ValueError, match=r"\(J,\)"):
        e.to_sim_joint_targets(ActionChunk(np.zeros((2, 3)), ActionSpace()), np.zeros((2, 3)))
    with pytest.raises(ValueError):
        e.native_dict(np.zeros((1, 3)))


def test_unsupported_gripper_mode():
    with pytest.raises(NotImplementedError):
        _toy().to_sim_joint_targets(ActionChunk(np.zeros((1, 3)), ActionSpace(gripper=GripperMode.BINARY)), [0, 0, 0])


def test_specs_hashable_and_arms_default():
    e = _toy()
    assert {e: 1}[e] == 1
    assert e.arms == {"arm": (0, 1, 2)}
    with pytest.raises(ValueError, match="outside"):
        _toy(arms={"left": (0, 7)})
    with pytest.raises(ValueError, match="gripper_open"):
        _toy(gripper_open=(0.0, 1.0))


def test_ee_actions_need_ik():
    e = _toy()
    with pytest.raises(NotImplementedError):
        e.to_sim_joint_targets(ActionChunk(np.zeros((1, 3)), ActionSpace(ActionKind.EE_DELTA)), [0, 0, 0])


def test_action_dim_checked():
    with pytest.raises(ValueError, match="action dim"):
        _toy().to_sim_joint_targets(ActionChunk(np.zeros((1, 4)), ActionSpace()), [0, 0, 0])


def test_action_chunk_validation_and_truncate():
    c = ActionChunk(np.arange(6.0), ActionSpace())
    assert c.actions.shape == (1, 6)
    c = ActionChunk(np.zeros((5, 2)), ActionSpace())
    assert len(c.truncate(3)) == 3 and len(c.truncate(0)) == 5 and len(c.truncate(9)) == 5
    with pytest.raises(ValueError):
        ActionChunk(np.array([[np.nan]]), ActionSpace())
    with pytest.raises(ValueError):
        ActionChunk(np.zeros((0, 3)), ActionSpace())


def test_observation_validation():
    obs = Observation(joint_pos=[1, 2], images={"cam": np.zeros((2, 2, 3), np.uint8)})
    assert obs.joint_pos.dtype == np.float64
    with pytest.raises(ValueError, match="uint8"):
        Observation(joint_pos=[0], images={"cam": np.zeros((2, 2, 3), np.float32)})
    with pytest.raises(ValueError, match=r"\(H, W, 3\)"):
        Observation(joint_pos=[0], images={"cam": np.zeros((2, 2), np.uint8)})
    with pytest.raises(ValueError, match="ee_pose"):
        Observation(joint_pos=[0], ee_pose=[0, 0, 0])
    assert Observation(joint_pos=[0], ee_pose=np.zeros((2, 7))).ee_pose.shape == (2, 7)  # bimanual
    imgs = {"cam": np.zeros((2, 2, 3), np.uint8).tolist()}
    Observation(joint_pos=[0], images={"cam": np.zeros((2, 2, 3), np.uint8)})
    with pytest.raises(ValueError):
        Observation(joint_pos=[0], images=imgs)  # list -> int64 array, rejected
    assert isinstance(imgs["cam"], list)  # caller's dict untouched
