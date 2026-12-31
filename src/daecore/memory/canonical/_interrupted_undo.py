"""Finish the receipt of an undo that was interrupted after its intent was sealed."""
from __future__ import annotations

from daecore.memory.canonical import _retry_receipts as receipts
from daecore.memory.canonical.retry_outcome_schema import TOOL_OPERATIONS


def recover_cancellation_outcome(database, connection, decision, *, events=()):
    """Complete each interrupted retry receipt of ``decision``; ``events`` are those its recovered write added."""
    for audit in decision.audits:
        digest = audit.retry_digest
        if digest is not None and receipts.is_open(connection, digest, TOOL_OPERATIONS['revert_correction']):
            _complete(database, connection, decision, digest, events)


def _complete(database, connection, decision, digest, events):
    named = receipts.NamedRecords(database)
    packet = _reverted(connection, decision, _read_back(database, decision, named))
    # Read from the undo's own citation event, as an uninterrupted undo reports them.
    if removed := [edge for event in events for edge in _removed_citations(event, decision.correction_id)]:
        packet['citations_removed'] = removed
    connection.execute('UPDATE mutation_invocations SET outcome=?,result_json=? WHERE request_digest=?',
                       ('reverted', named.result(packet), digest))
    named.save(connection, digest)


def _read_back(database, decision, named):
    """The role and id of each memory that the undo kept, up to the first that may no longer be shown."""
    from daecore.memory.records.correction_history.contracts import WinnerDisposition

    references, kept = decision.reference_map, []
    for part in decision.participants:
        if part.role == 'winner' and decision.winner_disposition is WinnerDisposition.CREATED:
            continue
        reference = references[part.commitment]
        record = database.get_record(reference.record_id) if reference.record_id is not None else None
        if not receipts.may_show(record, reference.incarnation_id):
            named.available = False
            break
        named.add(record)
        kept.append((part.role, record.id))
    return kept


def _reverted(connection, decision, kept):
    """The reply that the finished undo would have saved."""
    from daecore.memory.canonical._revisions import receipt_revisions
    from daecore.memory.records.correction_history.contracts import WinnerDisposition

    packet = {'tool': 'revert_correction', 'ok': True, 'outcome': 'reverted', 'duration_ms': 0.0,
              'correction_id': decision.correction_id,
              'restored': [identity for role, identity in kept if role == 'target'],
              'removed_count': int(decision.winner_disposition is WinnerDisposition.CREATED),
              'memory_revisions': receipt_revisions(connection, tuple(identity for _role, identity in kept)),
              '_authoring_notices': []}
    retired = [identity for role, identity in kept if role != 'target']
    if retired and decision.winner_disposition is WinnerDisposition.REOPENED_RETIRED:
        packet['retired'] = retired
    return packet


def _removed_citations(event, correction_id):
    from daecore.memory.records.contracts import MemoryEventType

    facts = event.metadata or {}
    if event.event_type is not MemoryEventType.CITATIONS_CHANGED or facts.get('operation') != 'revert':
        return ()
    return facts.get('removed', ()) if facts.get('correction_id') == correction_id else ()
