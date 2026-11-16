"""One correction as its retained history states it, read in a single snapshot.

The view shows only what the store keeps, and only through memories the read
can open: a correction none of whose memories opens is not found, a memory
that does not open is counted and never named, and the reason and author are
read from the memory that keeps them. A correction that was undone keeps its
id, its dates and the memories it restored; its reason and a replacement the
undo removed are gone and never reappear here.
"""
from __future__ import annotations

from typing import Any

from daecore.evidence_identity import EvidenceKind, UnknownEvidenceReference, require_kind
from daecore.memory.correction_blockers import UndoBlocker, dependent_blockers, read_undo_check
from daecore.memory.correction_errors import CorrectionDependencyError, CorrectionError
from daecore.memory.records.annotations import notes_left
from daecore.memory.records.contracts import MemoryEventType
from daecore.memory.records.correction_history.occurrences import (
    CORRECTION_HISTORY_TYPES,
    WinnerDisposition,
    read_occurrence,
)
from daecore.memory.reference import resolve_correction_reference
from daecore.time_utils import format_time

# How many blockers the view names; the rest are counted.
UNDO_BLOCKERS_SHOWN = 5
_DISPOSITIONS = {WinnerDisposition.CREATED: 'created', WinnerDisposition.REUSED_CURRENT: 'reused',
                 WinnerDisposition.REOPENED_RETIRED: 'reopened'}
_OPERATION = 'correction inspection'


def _state(record) -> str:
    """A retained memory's state now, in the words a memory's own view uses."""
    return 'current' if record.is_current else 'pending' if record.pending_winner_for else 'retired'


def _author(event) -> dict[str, Any]:
    return {key: value for key in ('client', 'model') if (value := (event.metadata or {}).get(key))}


def _added_citations(reader, occurrence) -> list[str]:
    """The sources the correction's own event put on its replacement. The store does not keep
    whether each was carried over from a retired memory or named in the request."""
    owned = set(occurrence.owned_event_ids)
    added: dict[str, None] = {}
    for event in reader.subject_events_for_record(occurrence.winner_id):
        if event.event_id in owned and event.event_type is MemoryEventType.CITATIONS_CHANGED:
            added.update(dict.fromkeys(entry['target_id'] for entry in event.metadata.get('added') or ()))
    return list(added)


def _read_once(get_record):
    """Open each memory once for the whole view and its undo check."""
    opened: dict[str, Any] = {}

    def read(identity):
        if identity not in opened:
            opened[identity] = get_record(identity)
        return opened[identity]

    return read


FROZEN_NOTE = ('Reads are frozen for an update, so what relies on the replacement is not checked now; '
               'ask again once the update finishes.')


def shown_blockers(blockers) -> dict[str, Any]:
    """The first blockers, each with its id when it names one, and how many there are."""
    return {'blockers': [{'kind': blocker.kind, 'message': blocker.message, **({'id': blocker.id} if blocker.id else {})}
                         for blocker in blockers[:UNDO_BLOCKERS_SHOWN]],
            'blockers_total': len(blockers)}


def _undo(store, correction_id, check) -> dict[str, Any]:
    """Whether the undo is possible now; with a replacement to close, the undo's own proof decides last."""
    from daecore import read_posture
    from daecore.memory.canonical.erasure_ledger import ErasureAuthorityError
    from daecore.memory.canonical.errors import MemoryStoreIntegrityError, MemoryWriteTimeError
    from daecore.memory.correction import undo_dependents
    from daecore.memory.correction_dependencies import CorrectionIsolationError
    from daecore.memory.records.citations import CitationError

    blockers = list(check.blockers)
    if not blockers and check.references_unread:
        if read_posture.current() is not None:
            return {'state': 'unchecked', 'note': FROZEN_NOTE}
        try:
            blockers = dependent_blockers(undo_dependents(store, correction_id))
        except (CorrectionIsolationError, MemoryStoreIntegrityError, MemoryWriteTimeError, CitationError,
                ErasureAuthorityError) as exc:
            # The undo would stop here too, before deciding: say why, and that the check is still open.
            return {'state': 'unchecked', 'note': str(exc)}
        except CorrectionError as exc:
            blockers = [UndoBlocker('later_work', getattr(exc, 'code', CorrectionDependencyError.code), str(exc))]
    return {'state': 'blocked', **shown_blockers(blockers)} if blockers else {'state': 'possible'}


def inspect_correction(store, reference: str) -> dict[str, Any]:
    """The correction ``reference`` names, or the identity error saying why it names none."""
    if store is None:
        # Nothing is saved yet, so no well-formed id names a correction.
        require_kind(reference, EvidenceKind.CORRECTION, operation=_OPERATION)
        raise UnknownEvidenceReference(f'no correction {reference!r} was found')
    correction_id = resolve_correction_reference(store, reference, operation=_OPERATION)
    with store.database.query_snapshot() as reader:
        history = reader.correction_events(correction_id)
        get_record = _read_once(reader.get_record)
        # A whole id is found as an abbreviated one is: through a memory that keeps its history and opens.
        if not any(get_record(event.record_id) is not None for event in history):
            raise UnknownEvidenceReference(f'no correction {correction_id!r} was found')
        occurrence = read_occurrence(history)
        # After an erasure an undone correction can keep its undo alone, with no target and no date of its own.
        applied = [event for event in history if event.event_type in CORRECTION_HISTORY_TYPES]
        shown: dict[str, Any] = {'correction_id': correction_id, 'operation': occurrence.mode}
        if applied:
            shown['at'] = format_time(min(event.created_at for event in applied))
        targets = {event.record_id: get_record(event.record_id) for event in applied}
        # A memory this read cannot open is counted, never named.
        shown['retired'] = [{'id': identity, 'state': _state(record)}
                            for identity, record in targets.items() if record is not None]
        if len(shown['retired']) < len(targets):
            shown['retired_unavailable'] = len(targets) - len(shown['retired'])
        winner = get_record(occurrence.winner_id) if occurrence.winner_id else None
        if winner is not None and occurrence.winner_disposition in _DISPOSITIONS:
            shown['replacement'] = {'id': winner.id, 'disposition': _DISPOSITIONS[occurrence.winner_disposition],
                                    'state': _state(winner)}
        if notes := notes_left(record for record in targets.values() if record is not None):
            shown['notes_left'] = notes
        if occurrence.canceled:
            undone = [event.created_at for event in history if event.event_type is MemoryEventType.CORRECTION_REVERTED]
            shown.update(undone=True, undone_at=format_time(max(undone)))
        else:
            header = occurrence.header
            # The reason and author are one retired memory's history, shown when that memory opens.
            if header is not None and targets.get(header.record_id) is not None:
                if header.reason:
                    shown['reason'] = header.reason
                if author := _author(header):
                    shown['created_by'] = author
            if winner is not None:
                shown['citations_added'] = _added_citations(reader, occurrence)
            check = read_undo_check(reader, correction_id, get_record=get_record)
    if 'undone' not in shown:
        # Outside the read snapshot: the proof reads every indexed file and the store as the undo would.
        shown['undo'] = _undo(store, correction_id, check)
    return {'kind': 'correction_inspection', 'lane': 'correction', 'correction': shown}


def dependents_shown(dependents) -> dict[str, Any]:
    """The blockers a refused undo names for the saved work relying on its replacement, given as ``(kind, id)``."""
    return shown_blockers(dependent_blockers(dependents))


__all__ = ['FROZEN_NOTE', 'UNDO_BLOCKERS_SHOWN', 'dependents_shown', 'inspect_correction', 'shown_blockers']
