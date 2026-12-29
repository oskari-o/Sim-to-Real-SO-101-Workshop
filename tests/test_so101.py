"""SO-101 spec: conversions match the workshop's LeRobotSO101Interface, constants stay in sync.

The workshop module imports lerobot and torch at import time, so its constants are read with `ast`
from the source file instead of importing it.
"""
import ast
import math
import pathlib

import numpy as np
import pytest

from robo_eval.embodiments import get_embodiment
from robo_eval.embodiments import so101

WORKSHOP = pathlib.Path(__file__).resolve().parents[1] / "source" / "sim_to_real_so101"


def _class_constant(path, cls, name):
    tree = ast.parse(path.read_text())
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef) and node.name == cls:
            for stmt in node.body:
                if isinstance(stmt, ast.Assign) and any(getattr(t, "id", None) == name for t in stmt.targets):
                    return ast.literal_eval(stmt.value)
    raise AssertionError(f"{cls}.{name} not found in {path}")


def _so101_init_joint_pos():
    tree = ast.parse((WORKSHOP / "assets" / "so101.py").read_text())
    for node in ast.walk(tree):
        if isinstance(node, ast.keyword) and node.arg == "joint_pos":
            return ast.literal_eval(node.value)
    raise AssertionError("joint_pos not found in so101.py")


def _workshop_native_to_rad(raw):
    """Verbatim numpy port of LeRobotSO101Interface.get_mapped_actions_vectorized."""
    mapping = _class_constant(WORKSHOP / "utils" / "lerobot_interface.py", "LeRobotSO101Interface", "SO101_USD_MAPPING")
    order = _class_constant(WORKSHOP / "utils" / "lerobot_interface.py", "LeRobotSO101Interface", "SO101_JOINT_ORDER")
    names = [j.split(".")[0] for j in order]
    mins = np.array([mapping[n]["joint_min"] for n in names], float)
    maxs = np.array([mapping[n]["joint_max"] for n in names], float)
    raw = np.asarray(raw, float)
    norm = np.zeros_like(raw)
    norm[:-1] = (raw[:-1] + 100) / 200.0
    norm[-1] = raw[-1] / 100.0
    return (mins + norm * (maxs - mins)) * math.pi / 180


def test_constants_match_workshop():
    path = WORKSHOP / "utils" / "lerobot_interface.py"
    mapping = _class_constant(path, "LeRobotSO101Interface", "SO101_USD_MAPPING")
    assert {k: (v["joint_min"], v["joint_max"]) for k, v in mapping.items()} == so101.USD_RANGE_DEG
    assert tuple(_class_constant(path, "LeRobotSO101Interface", "SO101_JOINT_ORDER")) == so101.LEROBOT_JOINTS


def test_home_pose_matches_workshop_cfg():
    init = _so101_init_joint_pos()
    assert tuple(init) == so101.SIM_JOINTS
    assert tuple(init.values()) == so101.HOME_RAD


@pytest.mark.parametrize(
    "raw",
    [[0, 0, 0, 0, 0, 0], [-100, 100, -50, 50, 25, 100], [12.5, -33, 77, -91, 3, 42]],
)
def test_from_native_matches_workshop(raw):
    np.testing.assert_allclose(so101.from_native(raw), _workshop_native_to_rad(raw), atol=1e-12)


def test_roundtrip_batched():
    q = np.random.default_rng(0).uniform(-1.5, 1.5, size=(10, 6))
    np.testing.assert_allclose(so101.from_native(so101.to_native(q)), q, atol=1e-12)


def test_registered_spec():
    e = get_embodiment("so101")
    assert e.num_joints == 6 and e.gripper_indices == [5]
    assert [c.name for c in e.cameras] == ["ego", "external_D455"]
    d = e.native_dict(np.array(so101.HOME_RAD))
    assert list(d) == list(so101.LEROBOT_JOINTS)
