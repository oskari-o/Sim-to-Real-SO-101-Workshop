import ast
import pathlib

import gymnasium as gym
import pytest

from robo_eval.catalog import EMBODIMENTS, TASKS, get_task
import robo_eval.tasks  # noqa: F401  registers our gym ids

REPO = pathlib.Path(__file__).resolve().parents[1]


def _workshop_gym_ids():
    tree = ast.parse((REPO / "source/sim_to_real_so101/tasks/__init__.py").read_text())
    ids = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and getattr(node.func, "attr", None) == "register":
            for kw in node.keywords:
                if kw.arg == "id":
                    ids.add(ast.literal_eval(kw.value))
    return ids


def test_every_task_gym_id_is_registered():
    known = _workshop_gym_ids() | set(gym.registry)
    for name in TASKS:
        spec = get_task(name)
        for table in (spec.envs, spec.teleop_envs):
            for emb, variants in table.items():
                assert emb in EMBODIMENTS, f"{name}: unknown embodiment {emb}"
                for variant, gym_id in variants.items():
                    assert gym_id in known, f"{name}/{emb}/{variant}: {gym_id} not registered"


def test_task_lookup():
    t = get_task("vials_to_rack")
    assert t.scorable and t.source == "workshop"
    assert t.gym_id("so101", "dr") == "Lerobot-So101-Teleop-Vials-To-Rack-DR-Eval"
    assert t.gym_id("so101", "dr", teleop=True) == "Lerobot-So101-Teleop-Vials-To-Rack-DR"
    with pytest.raises(KeyError, match="variant"):
        t.gym_id("so101", "nope")
    with pytest.raises(KeyError, match="embodiment"):
        t.gym_id("franka")
    assert not get_task("glassware_pour").scorable
