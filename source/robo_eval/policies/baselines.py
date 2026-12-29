"""Model-free baselines. They validate the harness end to end and give a floor for every task."""
from __future__ import annotations

import numpy as np

from robo_eval.core import ActionChunk, ActionKind, ActionSpace, DeltaAnchor, EmbodimentSpec, Observation, Units
from robo_eval.core.spaces import JOINT_POS_SIM

from .base import Policy


def _as_str(value) -> str:
    v = np.asarray(value).item()
    return v.decode() if isinstance(v, bytes) else str(v)


class HoldPolicy(Policy):
    """Keeps the arm where it is. Success rate is the task's 'nothing happens' floor."""

    name = "hold"

    def infer(self, obs: Observation) -> ActionChunk:
        return ActionChunk(obs.joint_pos.copy(), JOINT_POS_SIM)


class HomePolicy(Policy):
    """Drives to the embodiment's home pose and stays there."""

    name = "home"

    def infer(self, obs: Observation) -> ActionChunk:
        return ActionChunk(np.array(self.embodiment.home_joint_pos), JOINT_POS_SIM)


class ReplayPolicy(Policy):
    """Plays back a fixed action sequence, e.g. a recorded demo, open loop.

    path: .npz with `actions` (T, J) and optionally `units` ("sim" | "native") and `kind`
        ("joint_pos" | "joint_delta"). Defaults: joint_pos in native units, which is what LeRobot
        datasets store. Per-step deltas are integrated from the joint state at the first query
        of the episode, so the replay follows its own commanded path and doesn't drift with
        tracking error. One row is returned per query, i.e. per env step: the file must be at the
        env's control rate (the workshop's SO-101 envs step at 60 Hz, LeRobot datasets record at
        30 Hz, so resample first). After the last row the final target is held.
    """

    name = "replay"

    def __init__(self, embodiment: EmbodimentSpec, path: str | None = None, actions=None,
                 units: str = "native", kind: str = "joint_pos"):
        super().__init__(embodiment)
        if path is not None:
            with np.load(path) as data:
                actions = data["actions"]
                units = _as_str(data["units"]) if "units" in data else units
                kind = _as_str(data["kind"]) if "kind" in data else kind
        if actions is None:
            raise ValueError("replay needs path= or actions=")
        self.kind, self.units = ActionKind(kind), Units(units)
        if self.kind not in (ActionKind.JOINT_POS, ActionKind.JOINT_DELTA):
            raise ValueError(f"replay supports joint_pos and joint_delta, not {kind}")
        self.actions = np.asarray(actions, dtype=np.float64)
        if self.actions.ndim != 2 or self.actions.shape[1] != embodiment.num_joints or len(self.actions) == 0:
            raise ValueError(f"replay actions must be (T, {embodiment.num_joints}), got {self.actions.shape}")
        self.path = path
        self._targets: np.ndarray | None = None
        self._t = 0

    def reset(self, instruction: str) -> None:
        super().reset(instruction)
        self._targets, self._t = None, 0

    def infer(self, obs: Observation) -> ActionChunk:
        if self._targets is None:
            space = ActionSpace(self.kind, self.units, delta_anchor=DeltaAnchor.CUMULATIVE)
            self._targets = self.embodiment.to_sim_joint_targets(ActionChunk(self.actions, space), obs.joint_pos)
        row = self._targets[min(self._t, len(self._targets) - 1)]
        self._t += 1
        return ActionChunk(row, JOINT_POS_SIM)

    def describe(self) -> dict:
        return {"policy": self.name, "path": self.path, "steps": len(self.actions),
                "space": f"{self.kind.value}[{self.units.value}]"}
