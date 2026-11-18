"""Authorship is preserved evidence, not a collection of memory links."""
from copy import deepcopy

import pytest

from daecore.memory.canonical.reference_cleanup import (
    durable_event_references,
    map_record_metadata_references,
    scrub_event_fields,
    scrub_owned_references,
)
from daecore.memory.records.authoring import validate_host_report
from daecore.memory.records.contracts import (
    MemoryEventType,
    memory_id,
)
from daecore.memory.records.schema import MemoryEvent
from daecore.transfer.members import rewrite_event_references, rewrite_references


def test_transfer_and_erasure_preserve_model_labels_resembling_evidence_ids():
    model = 'mem_' + 'a' * 64
    event = MemoryEvent(record_id=memory_id('An independent fact'), event_type=MemoryEventType.CREATED,
                        metadata={'client': model, 'model': model, 'session': model,
                                  'model_attribution': {'source': 'caller_declared', 'declared_model': model}})
    payload = event.to_dict()
    transferred = rewrite_event_references(deepcopy(payload), {model: 'imp_' + 'b' * 64})
    assert MemoryEvent.from_dict(transferred).to_dict() == payload
    assert model not in durable_event_references(payload)
    assert not scrub_event_fields(event, {model})
    assert MemoryEvent.from_dict(event.to_dict()).to_dict() == payload


def test_authors_and_annotation_projections_keep_the_same_model_through_reference_changes():
    model = 'mem_' + 'c' * 64
    metadata = {'authors': [{'client': model, 'model': model, 'session': model, 'action': 'authored'}],
                'annotations': [{'content': 'A note.', 'client': model, 'model': model}]}
    rewritten = map_record_metadata_references(metadata, lambda value: rewrite_references(value, {model: 'imp_' + 'd' * 64}))
    scrubbed = map_record_metadata_references(metadata, lambda value: scrub_owned_references(value, {model})[0])
    assert rewritten == scrubbed == metadata


@pytest.mark.parametrize('invalid', [None, {}, {'source': 'unknown', 'declared_model': 'known'},
                                   {'source': 'caller_declared', 'declared_model': 'other'}])
def test_event_rehydration_rejects_invalid_or_conflicting_attribution(invalid):
    with pytest.raises(ValueError):
        MemoryEvent(record_id=memory_id('Bad evidence'), event_type=MemoryEventType.CREATED,
                    metadata={'model': 'known', 'model_attribution': invalid})


def test_malformed_host_values_are_validation_errors():
    report = {'host': [], 'basis': 'execution_step', 'model': 'known', 'session_id': 's',
              'turn_id': 't', 'agent_id': None, 'tool_call_id': 'c'}
    with pytest.raises(ValueError):
        validate_host_report(report)


@pytest.mark.parametrize('host,model,basis', [
    ('claude', 'gpt-6-astra', 'assistant_message'),
    ('codex', 'another-provider-model', 'execution_step'),
    ('third-party-agent', 'gpt-6-astra', 'execution_step'),
])
def test_harness_identity_and_model_family_are_independent(host, model, basis):
    report = {'host': host, 'basis': basis, 'model': model, 'session_id': 'session',
              'turn_id': 'turn', 'agent_id': None, 'tool_call_id': 'call'}
    assert validate_host_report(report) == report


def test_revision_five_reference_index_rebuilds_without_touching_author_history(tmp_path, canonical_store_authority):
    from daecore.memory.canonical.database import CanonicalDatabase
    from daecore.memory.canonical.reference_index import DURABLE_REFERENCE_INDEX_REVISION
    from tests._helpers.records import make_record

    model = 'mem_' + 'e' * 64
    linked = 'mem_' + 'f' * 64
    record = make_record('Model names are not evidence links')
    record.metadata = {'authors': [{'model': model, 'client': 'host', 'session': 's'}]}
    record.evidence = {'related': [linked]}
    event = MemoryEvent(record_id=record.id, event_type=MemoryEventType.CREATED,
                        metadata={'model': model, 'client': 'host', 'session': 's'})
    root = tmp_path / 'memory'
    root.mkdir()
    database = CanonicalDatabase(root, b'a' * 32)
    try:
        database.commit_record_events([record], [event])
        conn = database._connection()
        conn.executemany('INSERT INTO durable_reference_index(owner_kind,owner_id,owner,target_id) VALUES (?,?,?,?)',
                         [('record', record.id, 'structure', model), ('event', event.event_id, 'structure', model)])
        conn.execute("UPDATE runtime_state SET value='5' WHERE key='durable_reference_index_revision'")
        conn.commit()
    finally:
        database.close()
    reopened = CanonicalDatabase(root, b'a' * 32)
    try:
        conn = reopened._connection()
        assert not conn.execute('SELECT 1 FROM durable_reference_index WHERE target_id=?', (model,)).fetchall()
        assert conn.execute('SELECT 1 FROM durable_reference_index WHERE target_id=?', (linked,)).fetchall()
        assert conn.execute("SELECT value FROM runtime_state WHERE key='durable_reference_index_revision'").fetchone()[0] == str(DURABLE_REFERENCE_INDEX_REVISION)
        assert reopened.get_record(record.id).metadata == record.metadata
        assert reopened.list_events()[0].to_dict() == event.to_dict()
    finally:
        reopened.close()
