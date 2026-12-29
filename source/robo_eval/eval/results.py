"""Results: one JSON line per episode, plus aggregation with confidence intervals.

Every row carries the full run key (task, variant, embodiment, policy + its description, seed),
so results from many runs, machines and days can be concatenated and grouped afterwards.
"""
from __future__ import annotations

import json
import math
import os
import platform
import subprocess
import time
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from typing import Any, Iterable

import numpy as np

from .episode import EpisodeResult

SCHEMA_VERSION = 1


@dataclass
class RunInfo:
    task: str
    variant: str
    embodiment: str
    policy: str
    policy_info: dict[str, Any]
    gym_id: str
    instruction: str
    seed: int
    action_horizon: int
    warmup_steps: int = 10
    steps_per_action: int = 1
    run_id: str = field(default_factory=lambda: time.strftime("%Y%m%d-%H%M%S"))
    git_commit: str = field(default_factory=lambda: _git_commit())
    host: str = field(default_factory=platform.node)
    label: str = ""  # free text, e.g. a checkpoint name, to tell runs of one policy apart


def _git_commit() -> str:
    try:
        here = os.path.dirname(os.path.abspath(__file__))
        return subprocess.run(["git", "-C", here, "rev-parse", "--short", "HEAD"], capture_output=True,
                              text=True, timeout=5).stdout.strip()
    except Exception:  # noqa: BLE001
        return ""


def _jsonable(obj):
    """json.dumps fallback: numpy scalars/arrays to Python values, anything else to str."""
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    return str(obj)


def _dumps(obj) -> str:
    # round-trip through the fallback, then forbid NaN/inf so every line is strict JSON (jq etc.)
    return json.dumps(json.loads(json.dumps(obj, default=_jsonable), parse_constant=lambda c: None), allow_nan=False)


class ResultsWriter:
    """Appends one JSON line per episode and flushes, so a crashed run keeps what it finished."""

    def __init__(self, path: str, run: RunInfo):
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        self.path, self.run = path, run
        _dumps(asdict(run))  # fail before the first episode, not after it
        self._f = open(path, "a", encoding="utf-8")

    def write(self, episode: int, result: EpisodeResult) -> dict:
        lat = np.asarray(result.latency_s, dtype=float)
        row = {
            "schema": SCHEMA_VERSION,
            **asdict(self.run),
            "episode": episode,
            "success": result.success,
            "outcome": result.outcome,
            "steps": result.steps,
            "wall_s": round(result.wall_s, 3),
            "num_queries": result.num_queries,
            "latency_mean_s": round(float(lat.mean()), 4) if lat.size else None,
            "latency_max_s": round(float(lat.max()), 4) if lat.size else None,
            "error": result.error,
        }
        self._f.write(_dumps(row) + "\n")
        self._f.flush()
        return row

    def close(self) -> None:
        self._f.close()


def read_results(paths: Iterable[str]) -> list[dict]:
    rows = []
    for path in paths:
        with open(path, encoding="utf-8") as f:
            rows.extend(json.loads(line) for line in f if line.strip())
    return rows


def wilson_interval(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson score interval for a success rate; sensible at 0/n and n/n, unlike the normal one."""
    if n == 0:
        return (0.0, 1.0)
    p = successes / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


GROUP_KEYS = ("task", "variant", "embodiment", "policy", "label")
# Rows that differ in these are never pooled: they'd be different experiments under one name.
SETTING_KEYS = ("gym_id", "instruction", "action_horizon", "steps_per_action", "warmup_steps")


def summarize(rows: list[dict], group_keys: tuple[str, ...] = GROUP_KEYS) -> list[dict]:
    """One summary per group. `duplicates` counts episodes whose (seed, episode) already appeared
    in the group: re-running a seed repeats nearly the same resets, so those episodes are not
    independent and the confidence interval is too narrow. Use another --seed or --label."""
    keys = tuple(group_keys) + tuple(k for k in SETTING_KEYS if k not in group_keys)
    groups: dict[tuple, list[dict]] = defaultdict(list)
    for r in rows:
        groups[tuple("" if r.get(k) is None else str(r.get(k)) for k in keys)].append(r)
    out = []
    for key, rs in sorted(groups.items()):
        n = len(rs)
        seen, duplicates = set(), 0
        for r in rs:
            ident = (r.get("seed"), r.get("episode"))
            duplicates += ident in seen
            seen.add(ident)
        k = sum(bool(r["success"]) for r in rs)
        lo, hi = wilson_interval(k, n)
        lat = [r["latency_mean_s"] for r in rs if r.get("latency_mean_s") is not None]
        succ_steps = [r["steps"] for r in rs if r["success"]]
        out.append({
            **dict(zip(keys, key)),
            "episodes": n,
            "duplicates": duplicates,
            "successes": k,
            "success_rate": k / n,
            "ci_low": lo,
            "ci_high": hi,
            "errors": sum(r["outcome"] == "error" for r in rs),
            "mean_steps_to_success": float(np.mean(succ_steps)) if succ_steps else None,
            "mean_latency_s": float(np.mean(lat)) if lat else None,
        })
    return out


def markdown_table(summary: list[dict]) -> str:
    head = "| task | variant | embodiment | policy | label | success | 95% CI | n | errors | steps to success | latency |"
    lines = [head, "|" + " --- |" * 11]
    for s in summary:
        steps = f"{s['mean_steps_to_success']:.0f}" if s["mean_steps_to_success"] is not None else "-"
        lat = f"{s['mean_latency_s'] * 1e3:.0f} ms" if s["mean_latency_s"] is not None else "-"
        warn = f" ⚠ {s['duplicates']} repeated seed/episode" if s.get("duplicates") else ""
        lines.append(
            f"| {s['task']} | {s['variant']} | {s['embodiment']} | {s['policy']} | {s['label'] or '-'}{warn} "
            f"| {s['success_rate']:.0%} ({s['successes']}/{s['episodes']}) "
            f"| {s['ci_low']:.0%}–{s['ci_high']:.0%} | {s['episodes']} | {s['errors']} | {steps} | {lat} |"
        )
    names = [(s["task"], s["variant"], s["embodiment"], s["policy"], s["label"]) for s in summary]
    if len(set(names)) < len(names):
        lines.append("")
        lines.append("Some rows share a name but differ in gym id, instruction, horizon, steps per action or "
                     "warm-up; they are listed separately (use --json to see which).")
    lines.append("")
    lines.append("Success rates count error episodes as failures; 95% Wilson intervals.")
    return "\n".join(lines)
