import numpy as np
import pytest

from robo_eval.core import (
    ActionChunk,
    ActionKind,
    ActionSpace,
    CameraSpec,
    EmbodimentSpec,
    Observation,
    Registry,
    Units,
)


def _toy(**kw):
    base = dict(
        name="toy",
        joint_names=("a", "b", "g"),
        gripper_joint_names=("g",),
        home_joint_pos=(0.0, 0.0, 0.0),
        native_joint_names=("A", "B", "G"),
        to_native=lambda q: np.asarray(q) * 10.0,
        from_native=lambda q: np.asarray(q) / 10.0,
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
    assert list(d) == ["A", "B", "G"] and d["B"] == pytest.approx(2.0)
    np.testing.assert_allclose(e.from_native_dict(d), [0.1, 0.2, 0.3])
    with pytest.raises(KeyError):
        e.from_native_dict({"A": 1.0})


@pytest.mark.parametrize(
    "space,actions,expected",
    [
        (ActionSpace(ActionKind.JOINT_POS, Units.SIM), [[1, 2, 3]], [[1, 2, 3]]),
        (ActionSpace(ActionKind.JOINT_POS, Units.NATIVE), [[10, 20, 30]], [[1, 2, 3]]),
        (ActionSpace(ActionKind.JOINT_DELTA, Units.SIM), [[1, 0, 0], [1, 0, 0]], [[1.5, 0.5, 0.5], [2.5, 0.5, 0.5]]),
        (ActionSpace(ActionKind.JOINT_DELTA, Units.NATIVE), [[10, 0, 0], [10, 0, 0]], [[1.5, 0.5, 0.5], [2.5, 0.5, 0.5]]),
    ],
)
def test_to_sim_joint_targets(space, actions, expected):
    e = _toy()
    out = e.to_sim_joint_targets(ActionChunk(np.array(actions, float), space), [0.5, 0.5, 0.5])
    np.testing.assert_allclose(out, expected)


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
