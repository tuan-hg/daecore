"""Preserve and recompute the dates carried through correction occurrences."""
from __future__ import annotations

from collections.abc import Callable, Collection
from dataclasses import dataclass
from datetime import datetime
from typing import Any

from daecore.memory.correction_errors import CorrectionDependencyError
from daecore.memory.records.contracts import (
    SAC_FIRST_RECORDED_KEY,
)
from daecore.memory.records.correction_history.operations import DateBasis
from daecore.memory.records.schema import (
    MemoryRecord,
    format_time,
    parse_time,
)


def _first_recorded_dates(metadata) -> dict[str, Any]:
    """The first-recorded dates corrections carried onto a winner, by correction id."""
    dates = (metadata or {}).get(SAC_FIRST_RECORDED_KEY)
    return dict(dates) if isinstance(dates, dict) else {}



def _take_back_first_recorded(winner: MemoryRecord, correction_id: str) -> bool:
    """Remove the date a reverted correction carried onto ``winner``; True when one was there."""
    dates = _first_recorded_dates(winner.metadata)
    if dates.pop(correction_id, None) is None:
        return False
    meta = dict(winner.metadata or {})
    if dates:
        meta[SAC_FIRST_RECORDED_KEY] = dates
    else:
        meta.pop(SAC_FIRST_RECORDED_KEY, None)
    winner.metadata = meta
    return True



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


def _refresh_carried_dates(store: Any, get_record, *, canceled: set[str]) -> list[MemoryRecord]:
    """Recompute the dates held on surviving replacements after undo."""
    records_with_dates = store.database.carried_correction_dates()
    established = {}
    for _identity, contributions in records_with_dates:
        for correction, instant in contributions.items():
            established.setdefault(correction, []).append(instant)

    def lookup(identity):
        history = store.database.correction_history(identity)
        assessment = history.assessment() if history else None
        if assessment is not None and assessment.canceled:
            return DateHistory(canceled=True)
        if assessment is None or not assessment.complete:
            dates = established.get(identity, ())
            instant = dates[0] if dates else None
            if any(other != instant for other in dates[1:]):
                raise CorrectionDependencyError('Multiple memories disagree on the date carried by one correction.')
            return DateHistory(frozen_date=instant) if instant is not None else None
        return DateHistory(tuple(part.date_basis() for part in assessment.operation.targets))

    evaluate = date_evaluator(lookup, canceled=canceled)
    changed = []
    for identity, stored_dates in records_with_dates:
        computed = {correction: format_time(value) for correction, prior in stored_dates.items()
                    if (value := evaluate(correction, prior)) is not None}
        if computed == stored_dates:
            continue
        record = get_record(identity)
        if record is None:
            raise CorrectionDependencyError('A carried-date participant is unavailable; repair it before undo.')
        if computed:
            record.metadata[SAC_FIRST_RECORDED_KEY] = computed
        else:
            record.metadata.pop(SAC_FIRST_RECORDED_KEY, None)
        changed.append(record)
    return changed



def first_recorded_at(record: MemoryRecord) -> datetime:
    """When ``record``'s claim was first recorded: the earliest creation among the
    memories corrections replaced with it, else its own. The date outlives those
    memories being forgotten, and a revert takes back what its correction carried."""
    earliest = record.created_at
    for carried in _first_recorded_dates(record.metadata).values():
        try:
            earliest = min(earliest, parse_time(carried))
        except (TypeError, ValueError):
            continue
    return earliest
