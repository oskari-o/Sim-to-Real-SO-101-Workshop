"""Action spaces that policies can emit.

Models disagree on what an action is: GR00T and LeRobot policies output absolute joint targets in
the dataset's units, openpi checkpoints often output joint deltas relative to the state at the
start of the chunk (gripper absolute), OpenVLA/Octo output end-effector deltas. An `ActionSpace`
names which one a chunk is in, so the embodiment can turn it into sim joint targets (or hand it
to IK) without guessing.
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class ActionKind(str, Enum):
    JOINT_POS = "joint_pos"  # absolute joint targets, one value per embodiment joint
    JOINT_DELTA = "joint_delta"  # joint targets relative to a reference (see DeltaAnchor)
    EE_POSE = "ee_pose"  # absolute end-effector pose (+ gripper); needs IK on the sim side
    EE_DELTA = "ee_delta"  # end-effector displacement (+ gripper); needs IK on the sim side


class Units(str, Enum):
    SIM = "sim"  # radians / metres, the articulation's own units
    NATIVE = "native"  # the embodiment's dataset units (e.g. SO-101 LeRobot -100..100 / 0..100)


class DeltaAnchor(str, Enum):
    CHUNK_START = "chunk_start"  # every row is relative to the state when the chunk was predicted (openpi, GR00T)
    CUMULATIVE = "cumulative"  # each row is relative to the previous row (per-step deltas, e.g. replayed diffs)


class GripperMode(str, Enum):
    JOINT = "joint"  # gripper columns are joint values like the rest of the chunk
    UNIT = "unit"  # one column in 0..1, 0 = open, 1 = closed (mapped via EmbodimentSpec.gripper_open/closed)
    BINARY = "binary"  # one column, < 0.5 = open, >= 0.5 = closed (OpenVLA / Octo style)


@dataclass(frozen=True)
class ActionSpace:
    """
    kind, units: what the numbers are.
    delta_anchor: for JOINT_DELTA, what the deltas are relative to.
    absolute_joints: for JOINT_DELTA, joint indices that are absolute anyway (usually the gripper).
    gripper: how gripper columns are encoded.
    rotation / frame: for EE kinds, rotation format ("axis_angle" | "euler_xyz" | "quat_wxyz" |
        "rot6d") and the frame deltas are expressed in ("base" | "ee").
    """

    kind: ActionKind = ActionKind.JOINT_POS
    units: Units = Units.SIM
    delta_anchor: DeltaAnchor = DeltaAnchor.CHUNK_START
    absolute_joints: tuple[int, ...] = ()
    gripper: GripperMode = GripperMode.JOINT
    rotation: str | None = None
    frame: str = "base"

    @property
    def is_joint(self) -> bool:
        return self.kind in (ActionKind.JOINT_POS, ActionKind.JOINT_DELTA)

    def __str__(self) -> str:
        s = f"{self.kind.value}[{self.units.value}]"
        if self.kind == ActionKind.JOINT_DELTA:
            s += f"@{self.delta_anchor.value}"
        return s


JOINT_POS_SIM = ActionSpace(ActionKind.JOINT_POS, Units.SIM)
JOINT_POS_NATIVE = ActionSpace(ActionKind.JOINT_POS, Units.NATIVE)
