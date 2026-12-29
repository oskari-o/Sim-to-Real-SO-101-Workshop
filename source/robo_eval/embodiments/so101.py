"""SO-101 (LeRobot / TheRobotStudio) follower arm, as used by the workshop.

Native units are LeRobot's calibrated SO-101 units: arm joints -100..100, gripper 0..100. The
mapping to the USD joints' radians is the workshop's (LeRobotSO101Interface.SO101_USD_MAPPING and
get_mapped_actions_vectorized / get_raw_actions_from_radians); tests/test_so101.py checks that
these constants stay identical to the workshop's source.
"""
from __future__ import annotations

import numpy as np

from robo_eval.core import CameraSpec, EmbodimentSpec

SIM_JOINTS = ("Rotation", "Pitch", "Elbow", "Wrist_Pitch", "Wrist_Roll", "Jaw")
LEROBOT_JOINTS = (
    "shoulder_pan.pos",
    "shoulder_lift.pos",
    "elbow_flex.pos",
    "wrist_flex.pos",
    "wrist_roll.pos",
    "gripper.pos",
)
# Joint range in degrees that LeRobot's normalized range maps onto, per joint (workshop values).
USD_RANGE_DEG = {
    "shoulder_pan": (-110, 110),
    "shoulder_lift": (-100, 100),
    "elbow_flex": (-100, 90),
    "wrist_flex": (-95, 95),
    "wrist_roll": (-160, 160),
    "gripper": (-10, 100),
}
# Start pose from the workshop's SO101_CFG init_state, in SIM_JOINTS order (radians).
HOME_RAD = (-0.2736, -0.6109, -0.0745, 1.5148, -1.6034, -0.1465)

_MIN = np.radians([USD_RANGE_DEG[j.split(".")[0]][0] for j in LEROBOT_JOINTS])
_MAX = np.radians([USD_RANGE_DEG[j.split(".")[0]][1] for j in LEROBOT_JOINTS])
# native = scale * fraction + offset, fraction in 0..1 across the joint's range
_NATIVE_SCALE = np.array([200.0] * 5 + [100.0])
_NATIVE_OFFSET = np.array([-100.0] * 5 + [0.0])


def to_native(q_rad: np.ndarray) -> np.ndarray:
    """Sim radians -> LeRobot units (arm -100..100, gripper 0..100). Works on (..., 6)."""
    frac = (np.asarray(q_rad, dtype=np.float64) - _MIN) / (_MAX - _MIN)
    return frac * _NATIVE_SCALE + _NATIVE_OFFSET


def from_native(q_native: np.ndarray) -> np.ndarray:
    """LeRobot units -> sim radians. Works on (..., 6)."""
    frac = (np.asarray(q_native, dtype=np.float64) - _NATIVE_OFFSET) / _NATIVE_SCALE
    return _MIN + frac * (_MAX - _MIN)


SO101 = EmbodimentSpec(
    name="so101",
    description="SO-101 6-DoF arm with parallel-jaw gripper (LeRobot), workshop USD",
    joint_names=SIM_JOINTS,
    gripper_joint_names=("Jaw",),
    home_joint_pos=HOME_RAD,
    cameras=(
        CameraSpec("ego", role="wrist", height=480, width=640),
        CameraSpec("external_D455", role="third_person", height=480, width=640),
    ),
    native_joint_names=LEROBOT_JOINTS,
    # Jaw range ends; for binary / 0..1 gripper outputs. Closed = range minimum is inferred from
    # the home pose (jaw -0.15 rad, the packed arm, sits next to the -10 deg end); check on the real arm.
    gripper_open=(float(np.radians(USD_RANGE_DEG["gripper"][1])),),
    gripper_closed=(float(np.radians(USD_RANGE_DEG["gripper"][0])),),
    to_native=to_native,
    from_native=from_native,
    aliases={
        "lerobot": {"robot_type": "so101_follower"},
        # GR00T SO-100/101 checkpoints take the arm and the gripper as separate state/action groups
        "gr00t": {"state_groups": {"single_arm": [0, 1, 2, 3, 4], "gripper": [5]}},
    },
    reach_m=0.30,
)
