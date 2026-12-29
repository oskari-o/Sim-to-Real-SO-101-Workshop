"""The one interface every model adapter implements, and the runner that executes chunks.

A `Policy` maps an `Observation` to an `ActionChunk`. The `PolicyRunner` sits between the env
loop and the policy: it queries the policy when its queue is empty, converts the chunk to sim
joint targets via the embodiment, and hands out one target per env step. It also records
inference latency, which the eval harness reports.
"""
from __future__ import annotations

import time
from abc import ABC, abstractmethod
from collections import deque
from typing import Callable

import numpy as np

from robo_eval.core import ActionChunk, EmbodimentSpec, Observation


class Policy(ABC):
    """Adapter base class. Subclasses run on the sim side and are thin clients for remote models."""

    name: str = "policy"
    # rows of each chunk to execute before re-querying when the caller doesn't say (0 = all)
    default_action_horizon: int = 0

    def __init__(self, embodiment: EmbodimentSpec):
        self.embodiment = embodiment
        self.instruction = ""

    def connect(self) -> None:
        """Open connections / load weights. Called once before the first episode."""

    def reset(self, instruction: str) -> None:
        """Start a new episode with this instruction. Clear any internal history."""
        self.instruction = instruction

    @abstractmethod
    def infer(self, obs: Observation) -> ActionChunk:
        """Return the next chunk of actions (at least one row)."""

    def close(self) -> None:
        """Release connections. Safe to call more than once."""

    def describe(self) -> dict:
        """Metadata written to the results file (model, checkpoint, server ...)."""
        return {"policy": self.name}


ChunkConverter = Callable[[ActionChunk, Observation], np.ndarray]


class PolicyRunner:
    """Executes a policy's chunks one step at a time.

    action_horizon: rows of each chunk to execute before re-querying (0 = all of them, None = the
        policy's default_action_horizon).
    convert: (chunk, obs at query time) -> (T, J) sim joint targets. Default: the embodiment's
        joint-space conversion. End-effector policies pass a sim-side IK converter here.
    steps_per_action: env steps each action row is held for. Match the policy's control rate to
        the env's: the workshop SO-101 envs step at 60 Hz and its recorder stores one row per env
        step, so sim-trained checkpoints use 1; a model trained on real 30 Hz data needs 2.

    Latencies are cleared on reset(); read them before resetting for the next episode.
    """

    def __init__(self, policy: Policy, action_horizon: int | None = None, convert: ChunkConverter | None = None,
                 steps_per_action: int = 1):
        if steps_per_action < 1:
            raise ValueError("steps_per_action must be >= 1")
        self.steps_per_action = steps_per_action
        self.policy = policy
        self.embodiment = policy.embodiment
        self.action_horizon = policy.default_action_horizon if action_horizon is None else action_horizon
        self.convert = convert or (lambda chunk, obs: self.embodiment.to_sim_joint_targets(chunk, obs.joint_pos))
        self._queue: deque[np.ndarray] = deque()
        self.latencies_s: list[float] = []

    def reset(self, instruction: str) -> None:
        self._queue.clear()
        self.latencies_s = []
        self.policy.reset(instruction)

    def step(self, obs: Observation) -> np.ndarray:
        """(J,) absolute joint targets in sim units for this env step."""
        if not self._queue:
            t0 = time.perf_counter()
            chunk = self.policy.infer(obs)
            self.latencies_s.append(time.perf_counter() - t0)
            chunk = chunk.truncate(self.action_horizon)
            targets = self.convert(chunk, obs)
            for row in targets:
                self._queue.extend([row] * self.steps_per_action)
        return self._queue.popleft()

    @property
    def num_queries(self) -> int:
        return len(self.latencies_s)
