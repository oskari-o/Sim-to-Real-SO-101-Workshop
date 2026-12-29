"""Evaluate a policy on a task x embodiment in Isaac Lab and append the results to a JSONL file.

Run inside the teleop container, from the repo root, e.g.:

    /workspace/isaaclab/_isaac_sim/python.sh source/robo_eval/scripts/run_eval.py \\
        --task vials_to_rack --embodiment so101 --variant dr \\
        --policy gr00t --policy_kwargs '{"host": "localhost", "port": 5555, "camera_map": {"ego": "wrist", "external_D455": "front"}}' \\
        --episodes 20 --headless

    # harness smoke test, no model needed:
    ... run_eval.py --task vials_to_rack --policy hold --episodes 2 --headless

Then: /workspace/isaaclab/_isaac_sim/python.sh -m robo_eval.eval.report outputs/eval/*.jsonl
"""
import argparse
import json
import os
import random

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="robo_eval: evaluate a policy in Isaac Lab.")
parser.add_argument("--task", required=True, help="task id from robo_eval.tasks.specs (e.g. vials_to_rack)")
parser.add_argument("--embodiment", default="so101")
parser.add_argument("--variant", default="default", help="task variant, e.g. default | dr")
parser.add_argument("--gym_id", default=None, help="override the gym id the task spec gives")
parser.add_argument("--policy", required=True, help="adapter name (hold, home, replay, gr00t, ...) or module:Class")
parser.add_argument("--policy_kwargs", default="{}", help="JSON dict passed to the adapter")
parser.add_argument("--label", default="", help="free text stored with each row, e.g. the checkpoint name")
parser.add_argument("--instruction", default=None, help="override the task's default instruction")
parser.add_argument("--episodes", type=int, default=10)
parser.add_argument("--seed", type=int, default=1984, help="same default as the workshop's lerobot_eval.py")
parser.add_argument("--action_horizon", type=int, default=None,
                    help="rows of each chunk to execute before re-querying; 0 = all; default: the policy's own")
parser.add_argument("--steps_per_action", type=int, default=1,
                    help="env steps per action row: 1 for sim-recorded data (one row per 60 Hz env step), 2 for 30 Hz real data")
parser.add_argument("--warmup_steps", type=int, default=10)
parser.add_argument("--out", default=None, help="results file (default outputs/eval/<task>.jsonl)")
parser.add_argument("--disable_fabric", action="store_true", default=False)
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
args_cli.enable_cameras = True

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402

import sim_to_real_so101.tasks  # noqa: E402,F401  registers workshop + robo_eval gym ids
from robo_eval.catalog import get_embodiment, get_task  # noqa: E402
from robo_eval.eval import IsaacLabEvalEnv, ResultsWriter, RunInfo, run_episode  # noqa: E402
from robo_eval.policies import PolicyRunner, make_policy  # noqa: E402


def main() -> None:
    task = get_task(args_cli.task)
    embodiment = get_embodiment(args_cli.embodiment)
    if not task.scorable:
        raise SystemExit(f"task {task.id!r} has no success term yet; it can't be scored")
    gym_id = args_cli.gym_id or task.gym_id(embodiment.name, args_cli.variant)
    instruction = args_cli.instruction or task.instruction

    random.seed(args_cli.seed)
    np.random.seed(args_cli.seed)
    torch.manual_seed(args_cli.seed)

    env_cfg = parse_env_cfg(gym_id, device=args_cli.device, num_envs=1, use_fabric=not args_cli.disable_fabric)
    env_cfg.seed = args_cli.seed
    env = IsaacLabEvalEnv(gym.make(gym_id, cfg=env_cfg), embodiment, instruction, success_term=task.success_term)

    policy = make_policy(args_cli.policy, embodiment, **json.loads(args_cli.policy_kwargs))
    runner = PolicyRunner(policy, action_horizon=args_cli.action_horizon, steps_per_action=args_cli.steps_per_action)

    out = args_cli.out or os.path.join("outputs", "eval", f"{task.id}.jsonl")
    run = RunInfo(task=task.id, variant=args_cli.variant, embodiment=embodiment.name, policy=policy.name,
                  policy_info=policy.describe(), gym_id=gym_id, instruction=instruction, seed=args_cli.seed,
                  action_horizon=runner.action_horizon, steps_per_action=runner.steps_per_action,
                  warmup_steps=args_cli.warmup_steps, label=args_cli.label)
    writer = ResultsWriter(out, run)
    print(f"[robo_eval] {task.id}/{args_cli.variant} on {embodiment.name} ({gym_id}) with {policy.name}; "
          f"{args_cli.episodes} episodes -> {out}")
    successes = done = 0
    try:
        policy.connect()
        with torch.inference_mode():
            for ep in range(args_cli.episodes):
                if not simulation_app.is_running():
                    break
                result = run_episode(env, runner, instruction, warmup_steps=args_cli.warmup_steps)
                writer.write(ep, result)
                successes += result.success
                done += 1
                print(f"[robo_eval] episode {ep + 1}/{args_cli.episodes}: {result.outcome} after {result.steps} steps "
                      f"({successes}/{ep + 1} successes)")
    finally:
        writer.close()
        policy.close()
        env.close()
    print(f"[robo_eval] done: {successes}/{done} episodes succeeded. Report (in the container):\n"
          f"  /workspace/isaaclab/_isaac_sim/python.sh -m robo_eval.eval.report {out}")


if __name__ == "__main__":
    try:
        main()
    finally:
        simulation_app.close()
