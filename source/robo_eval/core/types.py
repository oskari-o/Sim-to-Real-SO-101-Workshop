"""Observation and action-chunk containers exchanged between the sim harness and policies."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .spaces import ActionSpace


@dataclass
class Observation:
    """One timestep, embodiment-ordered, in sim units, as plain numpy (no torch, no Isaac).

    joint_pos: (J,) joint positions in sim units (rad / m), in `EmbodimentSpec.joint_names` order.
    images: camera name (as in `EmbodimentSpec.cameras`) -> (H, W, 3) uint8 RGB.
    instruction: the language instruction for this episode.
    ee_pose: optional end-effector pose(s) in the robot base frame, xyz (m) + quaternion wxyz:
        (7,) for one arm, (A, 7) for A arms in `EmbodimentSpec.arms` order.
    """

    joint_pos: np.ndarray
    images: dict[str, np.ndarray] = field(default_factory=dict)
    instruction: str = ""
    ee_pose: np.ndarray | None = None
    step: int = 0
    extras: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.joint_pos = np.asarray(self.joint_pos, dtype=np.float64).reshape(-1)
        self.images = dict(self.images)  # don't write into the caller's dict
        for name, img in self.images.items():
            img = np.asarray(img)
            if img.ndim != 3 or img.shape[-1] != 3:
                raise ValueError(f"image {name!r} must be (H, W, 3), got {img.shape}")
            if img.dtype != np.uint8:
                raise ValueError(f"image {name!r} must be uint8 RGB, got {img.dtype}")
            self.images[name] = img
        if self.ee_pose is not None:
            self.ee_pose = np.asarray(self.ee_pose, dtype=np.float64)
            if self.ee_pose.ndim not in (1, 2) or self.ee_pose.shape[-1] != 7:
                raise ValueError(f"ee_pose must be (7,) or (A, 7) xyz + quat wxyz, got {self.ee_pose.shape}")


@dataclass
class ActionChunk:
    """A (T, D) block of actions in one `ActionSpace`, executed first row first."""

    actions: np.ndarray
    space: ActionSpace

    def __post_init__(self) -> None:
        a = np.asarray(self.actions, dtype=np.float64)
        if a.ndim == 1:
            a = a[None, :]
        if a.ndim != 2 or a.shape[0] == 0:
            raise ValueError(f"actions must be (T, D) with T >= 1, got {a.shape}")
        if not np.all(np.isfinite(a)):
            raise ValueError("actions contain NaN or inf")
        self.actions = a

    def __len__(self) -> int:
        return self.actions.shape[0]

    def truncate(self, horizon: int) -> "ActionChunk":
        """The first `horizon` rows (all of them if horizon <= 0 or larger than the chunk)."""
        if horizon <= 0 or horizon >= len(self):
            return self
        return ActionChunk(self.actions[:horizon], self.space)
