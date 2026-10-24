"""Authorship and provenance carried by a memory's deliberate assertions."""
from __future__ import annotations

from collections.abc import Mapping
from datetime import datetime
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from daecore.memory.records.schema import MemoryRecord

# Authorship chain lives in metadata: no current reader filters on it.
# — revert keys off `correction_id`, authority is trivial — so a first-class
# column would be blast-radius with no consumer. Promote to a column if a future
# reader needs to query by author.
AUTHORS_KEY = 'authors'

# Repeated assertions keep bounded producer history and a bounded sample of
# distinct workspace origins. Neither supplies truth or ranking authority.
_PRODUCER_HISTORY_CAP = 32
_CORROBORATION_ORIGINS_CAP = 64


def reaffirm_provenance(
    target: MemoryRecord,
    *,
    evidence: dict[str, Any] | None,
    origin: str,
    origin_subtype: str | None,
    created_at: datetime,
    workspace_id: str | None,
) -> None:
    """Prepare one assertion's evidence and attribution without persisting it.

    The writer owns the fresh record, transaction and lifecycle event. Keeping
    this preparation separate lets another operation capture its prior state
    before applying the same provenance rules. ``workspace_id`` is the writing
    request's resolved origin; None stays unattributed rather than borrowing
    another request's or process's workspace.
    """
    if evidence:
        target.evidence.update(evidence)
    # Origin records where an exact assertion was independently written. It
    # neither limits global memory membership nor boosts its relevance.
    incoming_origin = workspace_id
    if incoming_origin is not None:
        seen_origins = list(target.metadata.get('corroboration_origins') or [])
        if not seen_origins:
            # Older records may only carry their first-write origin.
            first_origin = target.workspace_id
            if first_origin is not None:
                seen_origins.append(first_origin)
        if incoming_origin not in seen_origins:
            seen_origins.append(incoming_origin)
            if len(seen_origins) > _CORROBORATION_ORIGINS_CAP:
                seen_origins = seen_origins[-_CORROBORATION_ORIGINS_CAP:]
            target.metadata['corroboration_origins'] = seen_origins
    history = list(target.metadata.get('producer_history', []))
    history.append({
        'origin': origin,
        'origin_subtype': origin_subtype,
        'ts': created_at.isoformat(),
    })
    if len(history) > _PRODUCER_HISTORY_CAP:
        history = history[-_PRODUCER_HISTORY_CAP:]
    target.metadata['producer_history'] = history


def author_chain(record: MemoryRecord) -> list[dict[str, Any]]:
    return list((record.metadata or {}).get(AUTHORS_KEY) or [])


def standing_correction_id(metadata: Mapping[str, Any]) -> str | None:
    """The last correction still retiring a record; a later revert clears it."""
    for entry in reversed(metadata.get(AUTHORS_KEY) or ()):
        if entry.get('action') in ('superseded', 'reverted'):
            return entry.get('correction_id') if entry['action'] == 'superseded' else None
    return None


__all__ = ['AUTHORS_KEY', 'author_chain', 'reaffirm_provenance', 'standing_correction_id']
