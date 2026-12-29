"""Run one episode: warm-up, then policy steps until success, termination or the time limit."""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from robo_eval.policies import PolicyRunner

from .env import EvalEnv


@dataclass
class EpisodeResult:
    success: bool
    steps: int
    outcome: str  # "success" | "terminated" (failure term) | "timeout" | "error"
    wall_s: float
    num_queries: int
    latency_s: list[float] = field(default_factory=list)
    error: str | None = None


def run_episode(env: EvalEnv, runner: PolicyRunner, instruction: str, warmup_steps: int = 10,
                warmup_target: np.ndarray | None = None) -> EpisodeResult:
    """
    warmup_steps: env steps that command `warmup_target` (default: the embodiment's home pose)
        before the policy is queried, to let the scene settle (the workshop eval uses 10). They
        count toward the episode's time limit, as in the workshop.
    A policy exception ends the episode as outcome "error" (not success) and is recorded, so one
    bad query doesn't lose a whole eval run; connection errors are re-raised.
    """
    t0 = time.perf_counter()
    target = np.asarray(warmup_target if warmup_target is not None else env.embodiment.home_joint_pos, dtype=np.float64)
    runner.reset(instruction)
    obs = env.reset()
    steps = 0

    def done(res, outcome, error=None):
        return EpisodeResult(success=outcome == "success", steps=steps, outcome=outcome,
                             wall_s=time.perf_counter() - t0, num_queries=runner.num_queries,
                             latency_s=list(runner.latencies_s), error=error)

    while True:
        if steps < warmup_steps:
            action = target
        else:
            try:
                action = runner.step(obs)
            except (ConnectionError, TimeoutError):
                raise
            except Exception as e:  # noqa: BLE001 - recorded in the results
                return done(None, "error", f"{type(e).__name__}: {e}")
        res = env.step(action)
        steps += 1
        obs = res.obs
        if res.success:
            return done(res, "success")
        if res.terminated:
            return done(res, "terminated")
        if res.truncated or steps >= env.max_steps:
            return done(res, "timeout")
