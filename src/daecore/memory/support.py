"""Compose support facts for an admitted memory without changing its text."""
from __future__ import annotations

from typing import TypedDict

from daecore.memory.citation_upkeep import CitationRepair, CitationUnchecked, citation_support
from daecore.memory.code_references.support import NamesCount, names_count


class CitationRepairSupport(CitationRepair, total=False):
    code_references: NamesCount


class CitationUncheckedSupport(CitationUnchecked, total=False):
    code_references: NamesCount


class NamesOnlySupport(TypedDict):
    code_references: NamesCount


MemorySupport = CitationRepairSupport | CitationUncheckedSupport | NamesOnlySupport


def memory_support(observation, judgments, *, missing_names=()) -> MemorySupport | None:
    """Compose independent citation and code reference evidence without changing ranking.

    ``judgments`` are the memory's citations as ``citation_judgments`` read them.
    """
    support = citation_support(observation, judgments)
    names = names_count(missing_names)
    return {**(support or {}), 'code_references': names} if names is not None else support


__all__ = ['MemorySupport', 'memory_support']
