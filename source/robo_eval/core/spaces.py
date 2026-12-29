"""Action spaces that policies can emit.

Models disagree on what an action is: GR00T and LeRobot policies output absolute joint targets in
the dataset's units, openpi DROID checkpoints output joint velocities or positions, OpenVLA/Octo
output end-effector deltas. An `ActionSpace` names which one a chunk is in, so the embodiment can
turn it into sim joint targets (or hand it to IK) without guessing.
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class ActionKind(str, Enum):
    JOINT_POS = "joint_pos"  # absolute joint targets, one value per embodiment joint
    JOINT_DELTA = "joint_delta"  # joint targets relative to the current joint positions
    EE_POSE = "ee_pose"  # absolute end-effector pose (+ gripper); needs IK on the sim side
    EE_DELTA = "ee_delta"  # end-effector displacement (+ gripper); needs IK on the sim side


class Units(str, Enum):
    SIM = "sim"  # radians / metres, the articulation's own units
    NATIVE = "native"  # the embodiment's dataset units (e.g. SO-101 LeRobot -100..100 / 0..100)


@dataclass(frozen=True)
class ActionSpace:
    kind: ActionKind = ActionKind.JOINT_POS
    units: Units = Units.SIM

    @property
    def is_joint(self) -> bool:
        return self.kind in (ActionKind.JOINT_POS, ActionKind.JOINT_DELTA)

    def __str__(self) -> str:
        return f"{self.kind.value}[{self.units.value}]"


JOINT_POS_SIM = ActionSpace(ActionKind.JOINT_POS, Units.SIM)
JOINT_POS_NATIVE = ActionSpace(ActionKind.JOINT_POS, Units.NATIVE)
