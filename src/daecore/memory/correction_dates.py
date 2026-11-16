"""Preserve and recompute the dates carried through correction occurrences."""
from __future__ import annotations

from datetime import datetime
from typing import Any

from daecore.memory.correction_errors import CorrectionDependencyError
from daecore.memory.records.contracts import (
    SAC_FIRST_RECORDED_KEY,
)
from daecore.memory.records.correction_history.occurrences import (
    read_occurrence,
)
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



def _refresh_carried_dates(store: Any, get_record, *, canceled: set[str]) -> list[MemoryRecord]:
    """Recompute copied dates by occurrence dependencies, including repeated IDs.

    Each occurrence captures the earlier date contributions it actually read.
    Those edges form an operation DAG even when memory identities recur. A
    deliberately incomplete historical group retains its opaque date, as dates
    already outlive forgotten targets; no missing history is fabricated.
    """
    cache_dates = {}
    dependencies = {}

    def evaluate(correction_id, fallback):
        root = (correction_id, fallback)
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
            history = store.database.correction_events(identity)
            occurrence = read_occurrence(history) if history else None
            if occurrence is None or not occurrence.complete or occurrence.legacy:
                cache_dates[key] = parse_time(opaque)
                continue
            if occurrence.canceled:
                cache_dates[key] = None
                continue
            bases = [event.metadata['snapshot']['first_recorded'] for event in occurrence.targets]
            children = [(parent, instant) for basis in bases for parent, instant in basis['carried'].items()]
            dependencies[key] = min(parse_time(basis['created_at']) for basis in bases), children
            visiting.add(key)
            pending.append((key, True))
            pending.extend((child, False) for child in reversed(children))
        return cache_dates[root]

    changed = []
    for identity, stored_dates in store.database.carried_correction_dates():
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
