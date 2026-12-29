"""Policy adapters, looked up by name. Adapters are imported lazily so that each one's client
dependencies (pyzmq, websockets, google-genai, ...) are only needed when it's used."""
from __future__ import annotations

import importlib

from robo_eval.core import EmbodimentSpec

from .base import Policy, PolicyRunner

# name -> "module:Class". Add new adapters here.
ADAPTERS = {
    "hold": "robo_eval.policies.baselines:HoldPolicy",
    "home": "robo_eval.policies.baselines:HomePolicy",
    "replay": "robo_eval.policies.baselines:ReplayPolicy",
    "gr00t": "robo_eval.policies.gr00t:Gr00tPolicy",
    "openpi": "robo_eval.policies.openpi:OpenPiPolicy",
}


def policy_class(name: str) -> type[Policy]:
    """An adapter name from ADAPTERS, or any "package.module:Class" path."""
    target = ADAPTERS.get(name, name)
    if ":" not in target:
        raise KeyError(f"unknown policy {name!r}; known: {sorted(ADAPTERS)} (or pass 'module:Class')")
    module, cls = target.split(":", 1)
    return getattr(importlib.import_module(module), cls)


def make_policy(name: str, embodiment: EmbodimentSpec, **kwargs) -> Policy:
    return policy_class(name)(embodiment, **kwargs)


__all__ = ["ADAPTERS", "Policy", "PolicyRunner", "make_policy", "policy_class"]
