# Roadmap: cross-embodiment, cross-model evaluation

Goal: one harness in which we can run **the same tasks** on **several robot embodiments** in Isaac
Lab and evaluate **every promising robot foundation model** (open weights or behind an API) on
them, with comparable, reproducible numbers.

This fork started from NVIDIA's SO-101 Sim-to-Real workshop. The workshop code stays in
`source/sim_to_real_so101` and is kept close to upstream; everything we add lives in
`source/robo_eval`.

## Layout

```
source/sim_to_real_so101/     NVIDIA workshop (SO-101, vials-to-rack, GR00T client, LeRobot teleop/record)
source/robo_eval/
  assets/                     our generated props (bottle, spout bottle, tumbler)
  tasks/glassware/            our custom SO-101 task family (bottle, tumbler, fill)
  teleop/                     virtual leader + viewport setup (used by the workshop's lerobot_agent.py)
  core/          (PR 2)       pure-Python contracts, no Isaac imports: Observation, ActionChunk,
                              ActionSpace, EmbodimentSpec, TaskSpec, registries
  embodiments/   (PR 2, 6+)   one module per robot: spec (joints, units, cameras, home pose) + sim cfg
  policies/      (PR 3, 5)    adapters: one per model family, all behind one Policy interface
  eval/          (PR 4)       episode runner, success detection, results files, matrix runs, report
asset_gen/                    procedural prop generators (usd-core only)
remote/                       Mac <-> GPU-server tooling (teleop, streaming)
tests/                        pure-Python tests, run in CI without Isaac Sim
```

The rule that keeps this testable: **everything in `core/`, `policies/` (client side) and the
eval bookkeeping imports no Isaac Sim modules**, so it runs in CI on a laptop. Only the env
configs and the thin script that steps the simulator need the container.

## Core contracts (PR 2)

- `EmbodimentSpec`: name, arm joint names (sim order), gripper, units and conversions between
  sim radians and the "native" units each data ecosystem uses (e.g. SO-101 LeRobot -100..100),
  home pose, camera names and roles (wrist / third-person), and per-ecosystem aliases
  (LeRobot `robot_type`, GR00T embodiment tag and state keys, OXE/DROID conventions).
- `Observation`: images by role, proprio (joint positions, optional EE pose), instruction,
  timestamp. `ActionChunk`: `(T, D)` array plus its `ActionSpace` (absolute joint, delta joint,
  absolute EE, delta EE; gripper convention). The embodiment adapter turns a chunk into
  `env.step` actions; policies never see Isaac tensors.
- `TaskSpec`: id, instruction templates, success term name, episode length, which embodiments it
  is defined for, layout scale relative to the embodiment's reach.

## Policy adapters (PR 3, 5)

Every model runs in **its own server process / container** (conflicting deps, Python versions,
JAX vs PyTorch). The sim side holds only a thin client. Planned adapters:

| Adapter | Models | Transport | Action space |
| --- | --- | --- | --- |
| `gr00t` | GR00T N1.5 / N1.6 / N1.7 | ZMQ (existing workshop client) | absolute joints, chunked |
| `openpi` | π0, π0-FAST, π0.5 (DROID, ALOHA, LIBERO checkpoints, our fine-tunes) | websocket + msgpack (`openpi-client`) | joints or joint deltas, chunked |
| `lerobot` | ACT, Diffusion Policy, SmolVLA, LeRobot ports of π0/π0.5 | in-process or LeRobot async gRPC server | absolute joints, chunked |
| `openvla` | OpenVLA, OpenVLA-OFT, MolmoAct-style REST servers | HTTP JSON | delta EE (7-DoF) |
| `gemini_er` | Gemini Robotics ER 2 (API) | Gemini API | no low-level actions: points, boxes and plans; drives our scripted IK skills |
| baselines | zero / hold, replay a dataset episode, scripted expert | in-process | any |

Baselines come first: they validate the harness end to end before any large model is involved.

## Embodiments (PR 6+), in priority order

1. **SO-101**: have it. LeRobot community data; SmolVLA and GR00T SO-100/101 checkpoints.
2. **Franka Panda**: ships with Isaac Lab. DROID-trained models (π0.5-DROID, OpenVLA-OFT, GR00T)
   are the best shot at meaningful zero-shot numbers.
3. **WidowX 250**: Bridge-trained models (OpenVLA, Octo, many others); SimplerEnv-style setup.
4. **SO-100 / Koch**: cheap LeRobot arms, more community checkpoints.
5. **UR5e**: common in pretraining mixes.
6. **ALOHA (bimanual)**: π0-ALOHA, ACT; needs bimanual action handling.
7. **Humanoid upper body (GR-1 / G1)**: GR00T's home turf; later.

Assets must have a license that allows redistribution (Isaac Lab assets, mujoco_menagerie,
vendor URDFs). Each embodiment needs: sim cfg, joint and unit spec, wrist and third-person
camera mounts that resemble the setups models were trained on, a scripted expert (IK) for demo
generation, and a reach-scaled workspace.

## Tasks

Cross-embodiment tasks are defined once and laid out relative to the embodiment's reach, with a
success term in every eval variant:

| Task | Why | Success |
| --- | --- | --- |
| pick-and-place cube into bowl | in every model's pretraining | cube inside bowl bounds, released |
| stack two cubes | precision | top cube on bottom cube, stable for N steps |
| push to target | non-prehensile | object within radius of target |
| open drawer | articulated | joint above threshold |
| vials-to-rack (workshop) | SO-101 reference task, has real-robot twin | existing term |
| pour (glassware) | our task: long horizon, transparent objects | beads or particles in tumbler |

Each task gets variants: clean, DR (lighting / HDRI / colours, from the workshop), distractors,
and unseen instructions. That makes the matrix measure robustness, not just success.

## Evaluation protocols

Zero-shot numbers on a new sim scene will be near zero for most models, so there are three tracks:

1. **Zero-shot, matched embodiment**: e.g. π0.5-DROID on Franka with DROID-like cameras.
2. **Few-shot fine-tune**: N sim demos per task x embodiment (scripted expert or teleop), the
   same data for every model, then evaluate. The headline comparison.
3. **Sim-to-real**: for SO-101, the same policy on the real arm (the workshop's real-robot
   container), to check that sim rankings carry over.

Results: one JSONL row per episode (task, variant, embodiment, policy, checkpoint, seed, success,
steps, wall time, inference latency), plus optional videos; a report script aggregates
success rates with Wilson confidence intervals.

## PR sequence

1. **Separate our code from the workshop** (this PR): `robo_eval` package, glassware task and
   assets moved, docs in `docs/`.
2. **Core contracts + SO-101 spec + tests/CI**: pure Python; SO-101 unit conversions pulled out
   of `LeRobotSO101Interface`, with tests pinning them to the workshop's formulas.
3. **Policy interface, baselines, GR00T adapter**: GR00T client ported from `GR00TRemotePolicy`
   onto the generic interface.
4. **Eval harness**: generic episode loop (tested against a fake env), results JSONL, report,
   `run_eval.py` for Isaac Lab tasks.
5. **openpi + LeRobot adapters**.
6. **Franka embodiment + pick-and-place task**: first cross-embodiment task, scripted expert.
7. WidowX, more tasks, OpenVLA and Gemini ER adapters, the demo-generation pipeline and the
   fine-tuning recipes per model.

Each PR is reviewed by a separate review agent before it's opened for merging. Anything that
needs Isaac Sim is marked in the PR as needing a smoke test on the GPU server.
