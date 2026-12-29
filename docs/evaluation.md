# Running evaluations

`source/robo_eval/scripts/run_eval.py` runs a policy on a task × embodiment in Isaac Lab and
appends one JSON line per episode to a results file. `robo_eval.eval.report` turns any number of
results files into a success-rate table with 95% Wilson intervals. The plan is in [ROADMAP.md](ROADMAP.md).

## In the teleop container

```bash
# 1. harness smoke test, no model: the arm holds still, so success should be 0
/workspace/isaaclab/_isaac_sim/python.sh source/robo_eval/scripts/run_eval.py \
    --task vials_to_rack --variant default --policy hold --episodes 2 --headless

# 2. a GR00T checkpoint served by the real-robot container (Isaac-GR00T PolicyServer on :5555)
/workspace/isaaclab/_isaac_sim/python.sh source/robo_eval/scripts/run_eval.py \
    --task vials_to_rack --variant dr --policy gr00t \
    --policy_kwargs '{"host": "localhost", "port": 5555, "camera_map": {"ego": "wrist", "external_D455": "front"}}' \
    --label my-checkpoint --episodes 20 --headless

# 3. report
/workspace/isaaclab/_isaac_sim/python.sh -m robo_eval.eval.report outputs/eval/*.jsonl
```

The report is plain Python + numpy, so it also runs on the Mac on copied results:
`PYTHONPATH=source python -m robo_eval.eval.report outputs/eval/*.jsonl`.

`camera_map` must use the video keys the checkpoint was fine-tuned with (the workshop's
`--rename_map` for `lerobot_eval.py`). Over the remote setup, add `--livestream 2 --kit_args "$KIT"`
instead of `--headless` to watch (see [remote_host_setup.md](remote_host_setup.md)).

## Options worth knowing

| Option | Meaning |
| --- | --- |
| `--task`, `--embodiment`, `--variant` | Look up the gym id in `robo_eval/tasks/specs.py` (`--gym_id` overrides). |
| `--policy` | `hold`, `home`, `replay`, `gr00t`, or any `module:Class` implementing `robo_eval.policies.Policy`. |
| `--policy_kwargs` | JSON passed to the adapter, e.g. `{"path": "demo.npz"}` for `replay`. |
| `--action_horizon` | Rows of each chunk executed before re-querying; default is the policy's own (GR00T 16). |
| `--warmup_steps` | Steps holding the home pose before the first query (default 10, as the workshop). |
| `--label` | Free text stored with every row, to tell checkpoints apart in the report. |
| `--seed` | Default 1984 like the workshop eval; same seed gives the same sequence of resets. |

## What counts as success

An episode succeeds when the task's success termination term fires (`TaskSpec.success_term`,
read via Isaac Lab's `TerminationManager.get_term`). A different termination is a failure
(`outcome: terminated`), the time limit is `timeout`, and an exception inside the policy is
`error` (recorded and counted as a failure; the run continues). If the policy server is unreachable or times out, the
run stops, so a dead server isn't silently scored as zeros.

If success and the time limit land on the same step, the episode counts as a success (the
workshop's `lerobot_eval.py` counts it as a failure; it's rare). The task's eval gym id must have
the success term: a missing term is an error rather than a silent fallback.

Results are appended, so a file can hold many runs. The report keeps runs apart when they differ
in gym id, instruction, horizon, steps per action or warm-up, and flags groups where a
(seed, episode) pair repeats: re-running a seed replays nearly the same resets, so those episodes
are not independent. Use a different `--seed` (or `--label`) for more episodes.

Each row has the task, variant, embodiment, policy and its description, label, seed, git commit,
host, steps, wall time and inference latency, so files from different runs and machines can be
concatenated.
