"""Apply one citation delta and construct the event committed with its record."""
from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from daecore.memory.records.authorship import MemoryAuthor
from daecore.memory.records.citation_history import (
    citations_revision_for,
    next_citations_revision,
    same_assertion,
)
from daecore.memory.records.citations import CITATIONS_PER_RECORD_MAX, CitationError
from daecore.memory.records.contracts import MemoryEventType
from daecore.memory.records.schema import MemoryEvent


def without_renewed(removed: Sequence[str], added: Sequence[dict[str, Any]]) -> list[str]:
    """The removals left once citations the same change adds again renew instead."""
    readded = {entry['edge_id'] for entry in added}
    return [edge for edge in removed if edge not in readded]


def apply_citation_delta(
    record: Any,
    *,
    operation: str,
    added: list[dict[str, Any]],
    removed: Sequence[str] = (),
    reasserted: Sequence[str] = (),
    author: MemoryAuthor,
    now: Any,
    correction_id: str | None = None,
) -> Any:
    """Apply one change to a record's citation set and mint its event.

    The record must already be the fresh authoritative copy read under the
    writer lock. Returns the ``citations_changed`` event the caller commits in
    the same transaction as the record.
    """

    current = {entry['edge_id']: entry for entry in record.citations}
    removed = list(dict.fromkeys(removed))
    for edge_id in removed:
        if edge_id not in current:
            raise CitationError(
                'citation_edge_unknown',
                f'{edge_id} is not an active citation of {record.id}',
            )
    added = [dict(entry) for entry in added]
    # Removing a citation and adding it again in one change renews it.
    removed = without_renewed(removed, added)
    remaining = {edge: entry for edge, entry in current.items() if edge not in removed}
    changed_entries: list[dict[str, Any]] = []
    for entry in added:
        prior = remaining.get(entry['edge_id'])
        if prior is not None and same_assertion(prior, entry):
            continue
        # The event carries new or refreshed entries. Existing edge identities
        # also appear in reasserted, preserving their ownership and public counts.
        remaining[entry['edge_id']] = entry
        changed_entries.append(entry)
    reasserted = list(dict.fromkeys(
        [*reasserted, *(entry['edge_id'] for entry in added if entry['edge_id'] in current and entry['edge_id'] not in removed)]
    ))
    if len(remaining) > CITATIONS_PER_RECORD_MAX:
        raise CitationError(
            'citation_limit',
            f'{record.id} would exceed {CITATIONS_PER_RECORD_MAX} active citations',
        )
    previous = citations_revision_for(record)
    delta = {
        'operation': operation,
        'added': [dict(entry) for entry in changed_entries],
        'removed': list(removed),
        'reasserted': list(reasserted),
        **author.attribution,
        'correction_id': correction_id,
    }
    revision = next_citations_revision(previous, delta)
    record.citations = list(remaining.values())
    record.citations_revision = revision
    return MemoryEvent(
        record_id=record.id,
        event_type=MemoryEventType.CITATIONS_CHANGED,
        created_at=now,
        reason=f'citations {operation}',
        metadata={**delta, 'previous_revision': previous, 'revision': revision},
    )


__all__ = ["apply_citation_delta"]
