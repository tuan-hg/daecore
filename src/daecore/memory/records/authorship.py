"""Authorship and provenance carried by a memory's deliberate assertions."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from daecore.memory.records.schema import MemoryRecord

# The bounded display history is separate from effective retirement ownership
# and the complete correction occurrences used to prove an inverse.
AUTHORS_KEY = 'authors'
AUTHORS_CAP = 32
# The fields every event of a change records about its writer.
ATTRIBUTION_FIELDS = ('client', 'model', 'session')

# Repeated assertions keep bounded producer history and a bounded sample of
# distinct workspace origins. Neither supplies truth or ranking authority.
_PRODUCER_HISTORY_CAP = 32
_CORROBORATION_ORIGINS_CAP = 64


@dataclass(frozen=True)
class MemoryAuthor:
    """Who makes a memory change, as its record and events store it.

    ``client`` is what the host declared, ``model`` what the caller declared
    and ``session`` the connection episode. ``producer_id`` picks the authored
    origin, and ``workspace_id`` is the workspace the request resolved to.
    Absent evidence stays null; nothing here is inferred from another field.
    """

    producer_id: str = 'agent'
    client: str | None = None
    model: str | None = None
    session: str | None = None
    workspace_id: str | None = None

    @property
    def attribution(self) -> dict[str, str | None]:
        """What every event of this change records about its writer."""
        return {field: getattr(self, field) for field in ATTRIBUTION_FIELDS}

    @property
    def assertion(self) -> dict[str, Any]:
        """The provenance inputs of an assertion this author makes."""
        from daecore.memory.records.origin_rights import authored_origin

        origin, origin_subtype = authored_origin(self.producer_id)
        return assertion_provenance(origin=origin, origin_subtype=origin_subtype, workspace_id=self.workspace_id)


UNATTRIBUTED = MemoryAuthor()


def assertion_provenance(*, origin: str, origin_subtype: str | None, workspace_id: str | None) -> dict[str, Any]:
    """The assertion inputs needed to replay bounded provenance without its body."""
    from daecore.memory.records.coordinates import normalize_origin_subtype

    if origin != 'authored' or normalize_origin_subtype(origin, origin_subtype, allow_reserved=True) != origin_subtype:
        raise ValueError('an owned assertion requires its canonical authored origin and subtype')
    if workspace_id is not None and (not isinstance(workspace_id, str) or not workspace_id.strip()):
        raise ValueError('an assertion workspace must be non-empty text or null')
    return {'origin': origin, 'origin_subtype': origin_subtype, 'workspace_id': workspace_id}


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


def creation_attribution(events) -> dict[str, Any] | None:
    """Who created a memory: the client and model of its earliest retained creation event.

    ``events`` are the memory's own events in the order they were saved. An
    unknown client or model stays null, and a memory with no creation event
    has no answer. Page reads apply this same rule in SQL (``read_creators``).
    """
    from daecore.memory.records.contracts import MemoryEventType

    for event in events:
        if event.event_type is MemoryEventType.CREATED:
            metadata = event.metadata or {}
            return {'client': metadata.get('client'), 'model': metadata.get('model')}
    return None


__all__ = [
    'ATTRIBUTION_FIELDS',
    'AUTHORS_CAP',
    'AUTHORS_KEY',
    'UNATTRIBUTED',
    'MemoryAuthor',
    'assertion_provenance',
    'author_chain',
    'creation_attribution',
    'reaffirm_provenance',
]


def build_author_entry(
    author: MemoryAuthor,
    *,
    action: str,
    now: datetime,
    correction_id: str | None = None,
) -> dict[str, Any]:
    """One authorship-chain entry. `action` is one of authored/superseded/reverted."""
    from daecore.time_utils import format_time

    entry: dict[str, Any] = {**author.attribution, 'action': action, 'at': format_time(now)}
    if correction_id:
        entry['correction_id'] = correction_id
    return entry


def append_author(record: MemoryRecord, entry: dict[str, Any]) -> None:
    """Append `entry` to the record's authorship chain (FIFO-capped)."""
    chain = author_chain(record)
    chain.append(entry)
    if len(chain) > AUTHORS_CAP:
        chain = chain[-AUTHORS_CAP:]
    meta = dict(record.metadata or {})
    meta[AUTHORS_KEY] = chain
    record.metadata = meta
