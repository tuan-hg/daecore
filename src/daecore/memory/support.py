"""Compose support facts for an admitted memory without changing its text."""
from __future__ import annotations

from typing import TypedDict

from daecore.memory.citation_upkeep import CitationRepair, CitationUnchecked, citation_support
from daecore.memory.name_support import NamesSupport, names_preview


class CitationRepairSupport(CitationRepair, total=False):
    names: NamesSupport


class CitationUncheckedSupport(CitationUnchecked, total=False):
    names: NamesSupport


class NamesOnlySupport(TypedDict):
    names: NamesSupport


MemorySupport = CitationRepairSupport | CitationUncheckedSupport | NamesOnlySupport


def memory_support(observation, citations, record_for, admit, *, missing_names=()) -> MemorySupport | None:
    """Compose independent citation and name evidence without changing ranking."""
    support = citation_support(observation, citations, record_for, admit)
    names = names_preview(missing_names, observation.record.id)
    return {**(support or {}), 'names': names} if names is not None else support


__all__ = ['MemorySupport', 'memory_support']
