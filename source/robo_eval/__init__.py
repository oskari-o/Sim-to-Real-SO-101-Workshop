"""robo_eval: our additions on top of the NVIDIA SO-101 Sim-to-Real workshop.

The workshop package (source/sim_to_real_so101) is kept close to upstream. Everything this fork
adds lives here: our own tasks (glassware), teleop extras, and the cross-embodiment evaluation
framework (embodiments, tasks, policy adapters, eval harness). See docs/ROADMAP.md.

Both packages are installed by the same `pip install -e source/sim_to_real_so101` (its setup.py
finds every package under source/), so the container needs no extra install step.
"""
