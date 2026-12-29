"""Embodiment registry. Each module defines an `EmbodimentSpec` (pure Python); sim configs are
imported separately inside the container."""
from robo_eval.core import EmbodimentSpec, Registry

from .so101 import SO101

EMBODIMENTS: Registry[EmbodimentSpec] = Registry("embodiment")
EMBODIMENTS.register(SO101.name, SO101)


def get_embodiment(name: str) -> EmbodimentSpec:
    return EMBODIMENTS.get(name)
