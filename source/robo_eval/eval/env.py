"""The environment interface the episode loop needs, and the Isaac Lab implementation of it.

`EvalEnv` is a tiny protocol: reset -> Observation, step(joint targets) -> StepResult. The episode
loop, results and report only see this, so they are tested against a fake env in CI. The Isaac
Lab implementation below imports torch lazily and only runs inside the sim container.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np

from robo_eval.core import EmbodimentSpec, Observation


@dataclass
class StepResult:
    obs: Observation
    success: bool  # the task's success term fired on this step
    terminated: bool  # any termination (success or failure) ended the episode
    truncated: bool  # time limit


class EvalEnv(Protocol):
    embodiment: EmbodimentSpec
    max_steps: int

    def reset(self) -> Observation: ...

    def step(self, joint_targets: np.ndarray) -> StepResult: ...

    def close(self) -> None: ...


def to_uint8_rgb(img) -> np.ndarray:
    """Camera output (H, W, 3|4), uint8 or float in 0..1 / 0..255 -> (H, W, 3) uint8."""
    a = np.asarray(img)
    if a.ndim != 3 or a.shape[-1] not in (3, 4):
        raise ValueError(f"expected an (H, W, 3|4) image, got {a.shape}")
    a = a[..., :3]
    if a.dtype == np.uint8:
        return np.ascontiguousarray(a)
    a = a.astype(np.float32)
    if a.size and a.max() <= 1.0 + 1e-6:
        a = a * 255.0
    return np.clip(np.rint(a), 0, 255).astype(np.uint8)


class IsaacLabEvalEnv:
    """Wraps a single-env Isaac Lab ManagerBasedRLEnv (as created with gym.make).

    Reads joint positions from obs["policy"][joint_pos_key] and RGB images from
    obs["visual"]["rgb_<camera>"] for the embodiment's cameras. Success is read from the
    termination term `success_term` (TerminationManager.get_term), so a failure termination is
    never counted as success. With success_term=None it falls back to "terminated and not
    truncated" (the workshop lerobot_eval.py rule); a declared term the env lacks is an error.
    """

    def __init__(self, env, embodiment: EmbodimentSpec, instruction: str, success_term: str | None = "success",
                 joint_pos_key: str = "joint_pos_obs"):
        import torch

        self._torch = torch
        self.env = env
        self.embodiment = embodiment
        self.instruction = instruction
        self.success_term = success_term
        self.joint_pos_key = joint_pos_key
        self.unwrapped = env.unwrapped
        if self.unwrapped.num_envs != 1:
            raise ValueError("IsaacLabEvalEnv runs one env at a time (num_envs=1)")
        self.max_steps = int(self.unwrapped.max_episode_length)
        self.device = self.unwrapped.device
        self._step = 0
        tm = getattr(self.unwrapped, "termination_manager", None)
        self._has_success_term = bool(tm is not None and success_term and success_term in tm.active_terms)
        if success_term and not self._has_success_term:
            have = list(tm.active_terms) if tm is not None else []
            raise ValueError(f"env has no termination term {success_term!r} (has {have}); "
                             "pick the task's eval gym id or pass success_term=None")

    def _observation(self, obs: dict) -> Observation:
        q = obs["policy"][self.joint_pos_key][0].detach().cpu().numpy()
        visual = obs.get("visual", {})
        images = {}
        for cam in self.embodiment.cameras:
            key = f"rgb_{cam.name}"
            if key in visual:
                images[cam.name] = to_uint8_rgb(visual[key][0].detach().cpu().numpy())
        return Observation(joint_pos=q, images=images, instruction=self.instruction, step=self._step)

    def reset(self) -> Observation:
        obs, _ = self.env.reset()
        self._step = 0
        return self._observation(obs)

    def step(self, joint_targets: np.ndarray) -> StepResult:
        action = self._torch.as_tensor(np.asarray(joint_targets, dtype=np.float32), device=self.device)[None, :]
        obs, _rew, terminated, truncated, _info = self.env.step(action)
        self._step += 1
        terminated, truncated = bool(terminated[0]), bool(truncated[0])
        if self._has_success_term:
            # term values are computed before the env auto-resets inside step(), and kept until the next step
            success = bool(self.unwrapped.termination_manager.get_term(self.success_term)[0])
        else:
            success = terminated and not truncated
        return StepResult(self._observation(obs), success=success, terminated=terminated, truncated=truncated)

    def close(self) -> None:
        self.env.close()
