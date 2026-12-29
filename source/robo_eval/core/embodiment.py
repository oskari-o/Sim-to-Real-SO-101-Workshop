"""What the harness and the policy adapters need to know about a robot, without the simulator.

The sim-side articulation config (Isaac Lab `ArticulationCfg`) lives next to the spec in
`robo_eval/embodiments/<name>.py` but is only imported inside the sim container; the spec itself
is plain data plus unit conversions.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Mapping

import numpy as np

from .spaces import ActionKind, ActionSpace, DeltaAnchor, GripperMode, Units
from .types import ActionChunk


def _identity(x: np.ndarray) -> np.ndarray:
    return np.asarray(x, dtype=np.float64).copy()


@dataclass(frozen=True)
class CameraSpec:
    name: str  # scene camera name; the sim observation key is f"rgb_{name}"
    role: str  # "wrist" | "third_person" | "other"; adapters map roles to model inputs
    height: int
    width: int


@dataclass(frozen=True)
class EmbodimentSpec:
    """A robot as the eval harness sees it.

    joint_names: articulation joint names in action order (what env.step takes).
    gripper_joint_names: the subset of joint_names that is the gripper (empty if none).
    home_joint_pos: start pose in sim units, same order as joint_names.
    native_joint_names: names of the same joints in the embodiment's main dataset ecosystem
        (e.g. LeRobot's "shoulder_pan.pos"); same order as joint_names.
    to_native / from_native: (..., J) array conversions sim units <-> native units.
    arms: {arm name: joint indices incl. its gripper}; one entry for single-arm robots, two for
        bimanual ones. Default: a single arm "arm" with every joint.
    gripper_open / gripper_closed: gripper joint values (sim units, one per gripper joint) for
        policies that output binary or 0..1 gripper commands.
    aliases: per-ecosystem metadata, e.g. {"lerobot": {"robot_type": ...}, "gr00t": {...}}.
    reach_m: rough horizontal reach of the arm; task layouts scale with it.

    The dict-valued fields are excluded from hashing, so specs can be dict keys / cached on.
    """

    name: str
    joint_names: tuple[str, ...]
    gripper_joint_names: tuple[str, ...]
    home_joint_pos: tuple[float, ...]
    cameras: tuple[CameraSpec, ...] = ()
    native_joint_names: tuple[str, ...] | None = None
    to_native: Callable[[np.ndarray], np.ndarray] = _identity
    from_native: Callable[[np.ndarray], np.ndarray] = _identity
    arms: Mapping[str, tuple[int, ...]] = field(default_factory=dict, hash=False)
    gripper_open: tuple[float, ...] = ()
    gripper_closed: tuple[float, ...] = ()
    aliases: Mapping[str, Any] = field(default_factory=dict, hash=False)
    reach_m: float = 0.0
    description: str = ""

    def __post_init__(self) -> None:
        n = len(self.joint_names)
        if len(set(self.joint_names)) != n:
            raise ValueError(f"{self.name}: duplicate joint names")
        missing = set(self.gripper_joint_names) - set(self.joint_names)
        if missing:
            raise ValueError(f"{self.name}: gripper joints {sorted(missing)} not in joint_names")
        if len(self.home_joint_pos) != n:
            raise ValueError(f"{self.name}: home_joint_pos has {len(self.home_joint_pos)} values, expected {n}")
        if self.native_joint_names is not None and len(self.native_joint_names) != n:
            raise ValueError(f"{self.name}: native_joint_names must match joint_names in length")
        if len({c.name for c in self.cameras}) != len(self.cameras):
            raise ValueError(f"{self.name}: duplicate camera names")
        if not self.arms:
            object.__setattr__(self, "arms", {"arm": tuple(range(n))})
        for arm, idx in self.arms.items():
            if any(not 0 <= i < n for i in idx):
                raise ValueError(f"{self.name}: arm {arm!r} has joint indices outside 0..{n - 1}")
        g = len(self.gripper_joint_names)
        for label, vals in (("gripper_open", self.gripper_open), ("gripper_closed", self.gripper_closed)):
            if vals and len(vals) != g:
                raise ValueError(f"{self.name}: {label} needs {g} values (one per gripper joint)")

    # -- structure -------------------------------------------------------------------------
    @property
    def num_joints(self) -> int:
        return len(self.joint_names)

    @property
    def gripper_indices(self) -> list[int]:
        return [self.joint_names.index(j) for j in self.gripper_joint_names]

    @property
    def arm_indices(self) -> list[int]:
        grip = set(self.gripper_joint_names)
        return [i for i, j in enumerate(self.joint_names) if j not in grip]

    def camera(self, name: str) -> CameraSpec:
        for cam in self.cameras:
            if cam.name == name:
                return cam
        raise KeyError(f"{self.name} has no camera {name!r} (has: {[c.name for c in self.cameras]})")

    def cameras_with_role(self, role: str) -> list[CameraSpec]:
        return [c for c in self.cameras if c.role == role]

    # -- native units ----------------------------------------------------------------------
    def native_dict(self, q_sim: np.ndarray) -> dict[str, float]:
        """Sim joint positions -> {native joint name: native value}."""
        if self.native_joint_names is None:
            raise ValueError(f"{self.name} has no native joint names")
        q = self._check(q_sim)
        if q.ndim != 1:
            raise ValueError(f"{self.name}: native_dict takes one (J,) joint vector, got {q.shape}")
        q = self.to_native(q)
        return {k: float(v) for k, v in zip(self.native_joint_names, q)}

    def from_native_dict(self, values: Mapping[str, float]) -> np.ndarray:
        """{native joint name: native value} -> sim joint positions."""
        if self.native_joint_names is None:
            raise ValueError(f"{self.name} has no native joint names")
        missing = [k for k in self.native_joint_names if k not in values]
        if missing:
            raise KeyError(f"{self.name}: missing native joints {missing}")
        return self.from_native(np.array([values[k] for k in self.native_joint_names], dtype=np.float64))

    # -- actions ---------------------------------------------------------------------------
    def to_sim_joint_targets(self, chunk: ActionChunk, current_q_sim: np.ndarray) -> np.ndarray:
        """Turn a joint-space chunk into (T, J) absolute joint targets in sim units.

        current_q_sim: (J,) joint positions when the chunk was predicted (one env, not a batch).
        JOINT_DELTA rows are relative to current_q_sim (DeltaAnchor.CHUNK_START) or to the
        previous row (CUMULATIVE), computed in the chunk's units and converted once at the end;
        joints in `absolute_joints` are taken as is. Gripper modes UNIT / BINARY are not handled
        here yet (they need a single gripper column). End-effector chunks need IK, which lives
        on the sim side.
        """
        a = chunk.actions
        space: ActionSpace = chunk.space
        if not space.is_joint:
            raise NotImplementedError(f"{space} needs IK; convert it on the sim side")
        if space.gripper != GripperMode.JOINT:
            raise NotImplementedError(f"gripper mode {space.gripper.value} is not supported for joint chunks yet")
        if a.shape[1] != self.num_joints:
            raise ValueError(f"{self.name}: action dim {a.shape[1]} != {self.num_joints} joints ({space})")
        q0 = self._check(current_q_sim)
        if q0.ndim != 1:
            raise ValueError(f"{self.name}: current_q_sim must be (J,), got {q0.shape}")
        native = space.units == Units.NATIVE
        if space.kind == ActionKind.JOINT_POS:
            return self.from_native(a) if native else a.copy()
        ref = self.to_native(q0) if native else q0
        deltas = np.cumsum(a, axis=0) if space.delta_anchor == DeltaAnchor.CUMULATIVE else a
        out = ref[None, :] + deltas
        if space.absolute_joints:
            idx = list(space.absolute_joints)
            out[:, idx] = a[:, idx]
        return self.from_native(out) if native else out

    def _check(self, q: np.ndarray) -> np.ndarray:
        q = np.asarray(q, dtype=np.float64)
        if q.ndim == 0 or q.shape[-1] != self.num_joints:
            raise ValueError(f"{self.name}: expected {self.num_joints} joint values, got shape {q.shape}")
        return q
