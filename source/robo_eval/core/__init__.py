"""Embodiment-, task- and model-agnostic contracts. Pure Python + numpy: no Isaac Sim imports.

Everything the eval harness and the policy adapters exchange goes through these types, so they can
be tested in CI without a GPU and reused by policy clients that run outside the sim container.
"""
from .embodiment import CameraSpec, EmbodimentSpec
from .registry import Registry
from .spaces import ActionKind, ActionSpace, DeltaAnchor, GripperMode, Units
from .task import TaskSpec
from .types import ActionChunk, Observation

__all__ = [
    "ActionChunk",
    "ActionKind",
    "ActionSpace",
    "CameraSpec",
    "DeltaAnchor",
    "EmbodimentSpec",
    "GripperMode",
    "Observation",
    "Registry",
    "TaskSpec",
    "Units",
]
