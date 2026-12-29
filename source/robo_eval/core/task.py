"""Embodiment-independent description of an evaluation task."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping


@dataclass(frozen=True)
class TaskSpec:
    """A task and where to find it for each embodiment.

    envs: {embodiment name: {variant: gym id}}. Variants are e.g. "default" (fixed look) and "dr"
        (domain randomization). Eval gym ids must have a termination term named `success_term`.
    teleop_envs: same shape, ids for teleop/recording (no terminations), if they differ.
    success_term: termination term that marks success; None if the task has no success check
        yet (it can be teleoperated and recorded but not scored).
    instructions: language instructions; the first one is the default.
    source: "workshop" (NVIDIA course) or "robo_eval" (ours).
    """

    id: str
    description: str
    instructions: tuple[str, ...]
    envs: Mapping[str, Mapping[str, str]] = field(hash=False)
    teleop_envs: Mapping[str, Mapping[str, str]] = field(default_factory=dict, hash=False)
    success_term: str | None = "success"
    source: str = "robo_eval"

    def __post_init__(self) -> None:
        if not self.instructions:
            raise ValueError(f"task {self.id!r} needs at least one instruction")

    @property
    def instruction(self) -> str:
        return self.instructions[0]

    @property
    def scorable(self) -> bool:
        return self.success_term is not None

    @property
    def embodiments(self) -> list[str]:
        return sorted(self.envs)

    def variants(self, embodiment: str) -> list[str]:
        return sorted(self._for(embodiment, self.envs))

    def gym_id(self, embodiment: str, variant: str = "default", *, teleop: bool = False) -> str:
        table = self.teleop_envs if teleop and embodiment in self.teleop_envs else self.envs
        by_variant = self._for(embodiment, table)
        if variant not in by_variant:
            raise KeyError(f"task {self.id!r} on {embodiment!r} has no variant {variant!r} (has: {sorted(by_variant)})")
        return by_variant[variant]

    def _for(self, embodiment: str, table: Mapping[str, Mapping[str, str]]) -> Mapping[str, str]:
        if embodiment not in table:
            raise KeyError(f"task {self.id!r} is not defined for embodiment {embodiment!r} (has: {sorted(table)})")
        return table[embodiment]
