import json

import numpy as np
import pytest

from robo_eval.core import ActionChunk, ActionSpace, Observation
from robo_eval.embodiments import get_embodiment, so101
from robo_eval.eval import ResultsWriter, RunInfo, StepResult, read_results, run_episode, summarize, to_uint8_rgb, wilson_interval
from robo_eval.eval.report import main as report_main
from robo_eval.eval.results import markdown_table
from robo_eval.policies import PolicyRunner, make_policy
from robo_eval.policies.base import Policy

SO101 = get_embodiment("so101")
HOME = np.array(so101.HOME_RAD)


class ReachEnv:
    """Joint 0 must reach `goal`; first-order tracking of the commanded target."""

    def __init__(self, goal=0.5, max_steps=50, fail_below=None):
        self.embodiment, self.max_steps, self.goal, self.fail_below = SO101, max_steps, goal, fail_below
        self.commands = []

    def reset(self):
        self.q, self.t = HOME.copy(), 0
        return Observation(joint_pos=self.q)

    def step(self, target):
        self.commands.append(np.array(target))
        self.q = self.q + 0.5 * (np.asarray(target) - self.q)
        self.t += 1
        success = self.q[0] >= self.goal
        failed = self.fail_below is not None and self.q[0] < self.fail_below
        return StepResult(Observation(joint_pos=self.q, step=self.t), success=success,
                          terminated=success or failed, truncated=self.t >= self.max_steps)

    def close(self):
        pass


class GoTo(Policy):
    name = "goto"

    def __init__(self, embodiment, value=1.0):
        super().__init__(embodiment)
        self.value = value

    def infer(self, obs):
        q = obs.joint_pos.copy()
        q[0] = self.value
        return ActionChunk(np.repeat(q[None], 4, 0), ActionSpace())


class Boom(Policy):
    name = "boom"

    def infer(self, obs):
        raise ValueError("bad output")


def test_success_after_warmup():
    env = ReachEnv()
    res = run_episode(env, PolicyRunner(GoTo(SO101)), "reach", warmup_steps=3)
    assert res.success and res.outcome == "success"
    assert all(np.allclose(c, HOME) for c in env.commands[:3])  # warm-up holds home
    assert res.steps > 3 and res.num_queries >= 1 and len(res.latency_s) == res.num_queries


def test_timeout_and_failure_and_error():
    res = run_episode(ReachEnv(max_steps=20), PolicyRunner(make_policy("hold", SO101)), "x", warmup_steps=0)
    assert not res.success and res.outcome == "timeout" and res.steps == 20
    res = run_episode(ReachEnv(fail_below=-0.4), PolicyRunner(GoTo(SO101, value=-2.0)), "x", warmup_steps=0)
    assert res.outcome == "terminated" and not res.success
    res = run_episode(ReachEnv(), PolicyRunner(Boom(SO101)), "x", warmup_steps=2)
    assert res.outcome == "error" and "bad output" in res.error and res.steps == 2


def test_connection_errors_propagate():
    class Down(Policy):
        def infer(self, obs):
            raise TimeoutError("server gone")

    with pytest.raises(TimeoutError):
        run_episode(ReachEnv(), PolicyRunner(Down(SO101)), "x", warmup_steps=0)


def test_wilson_interval():
    assert wilson_interval(0, 0) == (0.0, 1.0)
    lo, hi = wilson_interval(0, 10)
    assert lo == 0.0 and hi == pytest.approx(0.2775, abs=1e-3)
    lo, hi = wilson_interval(10, 10)
    assert hi == 1.0 and lo == pytest.approx(0.7225, abs=1e-3)
    lo, hi = wilson_interval(5, 10)
    assert lo == pytest.approx(0.2366, abs=1e-3) and hi == pytest.approx(0.7634, abs=1e-3)


def _run(policy="goto", label=""):
    return RunInfo(task="reach", variant="default", embodiment="so101", policy=policy, policy_info={"policy": policy},
                   gym_id="Fake", instruction="reach", seed=1, action_horizon=0, label=label)


def test_results_roundtrip_summary_and_report(tmp_path, capsys):
    path = tmp_path / "eval" / "reach.jsonl"
    w = ResultsWriter(str(path), _run())
    for ep in range(4):
        w.write(ep, run_episode(ReachEnv(max_steps=30), PolicyRunner(GoTo(SO101)), "reach", warmup_steps=0))
    w.close()
    w = ResultsWriter(str(path), _run("hold"))  # appends
    w.write(0, run_episode(ReachEnv(max_steps=5), PolicyRunner(make_policy("hold", SO101)), "reach", warmup_steps=0))
    w.close()

    rows = read_results([str(path)])
    assert len(rows) == 5 and rows[0]["schema"] == 1 and rows[0]["policy_info"] == {"policy": "goto"}
    json.dumps(rows)
    summary = {s["policy"]: s for s in summarize(rows)}
    assert summary["goto"]["successes"] == 4 and summary["goto"]["success_rate"] == 1.0
    assert summary["hold"]["successes"] == 0 and summary["hold"]["mean_steps_to_success"] is None
    table = markdown_table(list(summary.values()))
    assert "100% (4/4)" in table and "0% (0/1)" in table

    report_main([str(tmp_path / "eval" / "*.jsonl")])
    assert "| reach | default | so101 | goto |" in capsys.readouterr().out


def test_to_uint8_rgb():
    assert to_uint8_rgb(np.zeros((2, 2, 4), np.uint8)).shape == (2, 2, 3)
    assert to_uint8_rgb(np.ones((2, 2, 3), np.float32))[0, 0, 0] == 255
    assert to_uint8_rgb(np.full((2, 2, 3), 128.0))[0, 0, 0] == 128
    with pytest.raises(ValueError):
        to_uint8_rgb(np.zeros((2, 2)))


def test_writer_handles_numpy_and_nan_and_fails_early(tmp_path):
    run = _run()
    run.policy_info = {"temperature": np.float32(0.5), "bad": float("nan"), "arr": np.arange(2)}
    w = ResultsWriter(str(tmp_path / "r.jsonl"), run)
    w.write(0, run_episode(ReachEnv(max_steps=3), PolicyRunner(make_policy("hold", SO101)), "x", warmup_steps=0))
    w.close()
    line = (tmp_path / "r.jsonl").read_text()
    assert "NaN" not in line
    row = json.loads(line)
    assert row["policy_info"] == {"temperature": 0.5, "bad": None, "arr": [0, 1]}


def test_summary_flags_repeated_seeds_and_splits_settings(tmp_path):
    path = tmp_path / "r.jsonl"
    for horizon in (0, 0, 8):  # same seed twice, then a different horizon
        run = _run()
        run.action_horizon = horizon
        w = ResultsWriter(str(path), run)
        for ep in range(2):
            w.write(ep, run_episode(ReachEnv(max_steps=30), PolicyRunner(GoTo(SO101)), "x", warmup_steps=0))
        w.close()
    summary = summarize(read_results([str(path)]))
    assert len(summary) == 2  # horizons kept apart
    by_h = {s["action_horizon"]: s for s in summary}
    assert by_h["0"]["episodes"] == 4 and by_h["0"]["duplicates"] == 2
    assert by_h["8"]["duplicates"] == 0
    table = markdown_table(summary)
    assert "repeated seed/episode" in table and "listed separately" in table


def test_report_missing_files(tmp_path):
    with pytest.raises(SystemExit, match="no results files"):
        report_main([str(tmp_path / "nothing*.jsonl")])
