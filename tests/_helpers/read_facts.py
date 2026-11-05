"""Capture real read facts; isolated presentation fixtures carry no history."""
from daecore.memory.read_facts import MemoryRead
from tests._helpers.evidence_ids import corr_ref
from tests._helpers.inspection import CurrentInspectionStore


def observed_facts(store, identity):
    with store.database.query_snapshot() as reader:
        observed = reader.observe_record(identity)
        assert observed is not None
        return MemoryRead(reader, admit=lambda _record: True).facts(observed)


def uncorrected_facts(record):
    if not record.is_current:
        # These fixtures test pre-presentation exclusion, never a served cue.
        return {'current': False}
    reader = CurrentInspectionStore(record)
    return MemoryRead(reader, admit=lambda _record: True).facts(reader.observe_record(record.id))


def correction_facts(reference, predecessors, reason, *, at='2026-09-12T00:00:00Z'):
    """A detached, complete correction cue for pure rendering tests."""
    return {
        'scope': 'direct', 'resolution': 'current',
        'events': [{'correction_id': corr_ref(reference), 'operation': 'merge' if len(predecessors) > 1 else 'replace',
                    'at': at, 'reason': reason, 'replaces': predecessors, 'replacement': reference}],
        'events_total': 1, 'relationships_shown': len(predecessors), 'relationships_total': len(predecessors),
        'complete': True, 'history': {'tool': 'inspect', 'id': reference, 'include': ['lineage', 'bodies']},
    }
