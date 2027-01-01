"""Preserve and recompute the dates carried through corrections."""
from __future__ import annotations

from collections.abc import Callable, Collection
from dataclasses import dataclass
from datetime import datetime

from daecore.memory.records.correction_history.errors import CorrectionDependencyError
from daecore.memory.records.correction_history.operations import DateBasis
from daecore.memory.records.schema import (
    MemoryRecord,
    parse_time,
)


@dataclass(frozen=True)
class DateHistory:
    """A date contribution's surviving evidence, or the last established date once its evidence was lost."""

    bases: tuple[DateBasis, ...] = ()
    canceled: bool = False
    frozen_date: str | None = None


def date_evaluator(lookup: Callable[[str], DateHistory | None], *, canceled: Collection[str] = ()):
    """Compute contributions through the earlier decisions each target observed, caching shared dependencies.

    A frozen contribution keeps its last established date. Where none survives, a dated capture is still evidence.
    An undo in progress takes effect immediately.
    """
    cache_dates = {}

    def evaluate(correction_id: str, fallback: str | None) -> datetime | None:
        root = (correction_id, fallback)
        dependencies = {}
        pending, visiting = [(root, False)], set()
        while pending:
            key, expanded = pending.pop()
            if key in cache_dates:
                continue
            identity, opaque = key
            if identity in canceled:
                cache_dates[key] = None
                continue
            if expanded:
                base, children = dependencies[key]
                values = [base, *(cache_dates[child] for child in children if cache_dates[child] is not None)]
                cache_dates[key] = min(values)
                visiting.remove(key)
                continue
            if key in visiting:
                raise CorrectionDependencyError('The carried-date history contains a cycle; inspect its correction history.')
            history = lookup(identity)
            if history is None:
                cache_dates[key] = parse_time(opaque) if opaque is not None else None
                continue
            if history.canceled:
                cache_dates[key] = None
                continue
            if history.frozen_date is not None:
                cache_dates[key] = parse_time(history.frozen_date)
                continue
            bases = history.bases
            children = [(parent, instant) for basis in bases for parent, instant in basis.carried.items()]
            dependencies[key] = min(parse_time(basis.created_at) for basis in bases), children
            visiting.add(key)
            pending.append((key, True))
            pending.extend((child, False) for child in reversed(children))
        return cache_dates[root]

    return evaluate


def first_recorded_at(record: MemoryRecord) -> datetime:
    """When ``record``'s claim was first recorded: the earliest creation among the
    memories corrections replaced with it, else its own. The date outlives those
    memories being forgotten, and a revert takes back what its correction carried."""
    earliest = record.created_at
    for carried in record.correction_dates.values():
        earliest = min(earliest, parse_time(carried))
    return earliest
