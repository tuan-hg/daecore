"""Daecore's own files about agent memory: how a problem with one is reported."""
from __future__ import annotations


class AgentMemoryFileError(RuntimeError):
    """One of these files cannot be used. ``repair`` is the command that helps, where one does."""

    def __init__(self, problem: str, *, repair: str | None = None) -> None:
        self.problem, self.repair = problem, repair
        super().__init__(problem if repair is None else f'{problem}; run `{repair}`')


__all__ = ['AgentMemoryFileError']
