"""Current event payloads cannot carry an unparseable lifecycle mode."""
from __future__ import annotations

import pytest

from daecore.memory.records.contracts import MemoryEventType
from daecore.memory.records.schema import MemoryEvent
from tests._helpers.evidence_ids import mem_ref


@pytest.mark.parametrize('metadata', [{}, {'tier_mode': 'garbage'}, {'tier_mode': 'pinned_long'}])
def test_tier_change_requires_a_current_mode(metadata) -> None:
    with pytest.raises(ValueError):
        MemoryEvent(
            record_id=mem_ref('x'),
            event_type=MemoryEventType.TIER_MODE_CHANGED,
            metadata=metadata,
        )


@pytest.mark.parametrize('retired', ['pinned_forever', 'pinned_long'])
def test_created_event_allows_no_mode_but_refuses_an_unknown_one(retired) -> None:
    MemoryEvent(record_id=mem_ref('x'), event_type=MemoryEventType.CREATED)

    with pytest.raises(ValueError):
        MemoryEvent(
            record_id=mem_ref('x'),
            event_type=MemoryEventType.CREATED,
            metadata={'tier_mode': retired},
        )


@pytest.mark.parametrize('event_type,value', [
    (MemoryEventType.CREATED, 1), (MemoryEventType.CREATED, None),
    (MemoryEventType.CREATED, 'true'), (MemoryEventType.REAFFIRMED, True),
])
def test_unpublished_creation_is_a_typed_birth_fact(event_type, value) -> None:
    with pytest.raises(ValueError, match='created_pending_correction'):
        MemoryEvent(record_id=mem_ref('x'), event_type=event_type,
                    metadata={'created_pending_correction': value})


def test_unknown_event_type_is_refused() -> None:
    with pytest.raises(ValueError):
        MemoryEvent(record_id=mem_ref("x"), event_type="unknown_event")


@pytest.mark.parametrize('citations', [[], [{'target_id': mem_ref('evidence')}]])
def test_a_correction_event_refuses_reason_citations_even_none(citations) -> None:
    """A correction's reason is prose: an event still carrying the field, even empty, is refused."""
    with pytest.raises(ValueError, match='a correction reason carries no citations'):
        MemoryEvent(record_id=mem_ref('target'), event_type=MemoryEventType.SUPERSEDED,
                    metadata={'reason_citations': citations})


@pytest.mark.parametrize('change', [
    {'current': None}, {'current': False}, {'tier_mode': None}, {'notes': []},
    {'carried_notes': None}, {'carried_notes': ['not a revision']},
    {'carried_notes': ['b' * 32, 'a' * 32]}, {'carried_notes': ['a' * 32, 'a' * 32]},
])
def test_arrival_requires_an_unambiguous_received_snapshot(change) -> None:
    received = {'lifecycle_credit': True, 'current': True, 'tier_mode': 'auto', 'carried_notes': ['a' * 32]}
    MemoryEvent(record_id=mem_ref('received'), event_type=MemoryEventType.ARRIVED, metadata=received)
    with pytest.raises(ValueError):
        MemoryEvent(record_id=mem_ref('received'), event_type=MemoryEventType.ARRIVED,
                    metadata={**received, **change})


@pytest.mark.parametrize('value', [None, '', False])
def test_persisted_event_time_cannot_default_to_the_read_time(value):
    event = MemoryEvent(record_id=mem_ref('x'), event_type=MemoryEventType.CREATED)
    payload = event.to_dict()
    payload['created_at'] = value
    with pytest.raises(ValueError, match='created_at'):
        MemoryEvent.from_dict(payload)


@pytest.mark.parametrize('event_type', [MemoryEventType.REAFFIRMED, MemoryEventType.REINFORCED])
@pytest.mark.parametrize('credit', [None, 0, 1, 'false'])
def test_assertion_credit_is_a_boolean_at_read_and_commit(event_type, credit, store, canonical_store_authority):
    record = store.remember('The saved procedure.').record
    event = MemoryEvent(record_id=record.id, event_type=event_type)
    payload = event.to_dict()
    payload['metadata']['lifecycle_credit'] = credit
    with pytest.raises(ValueError, match='lifecycle_credit'):
        MemoryEvent.from_dict(payload)
    event.metadata['lifecycle_credit'] = credit
    before = store.observe(record.id).memory_revision
    with pytest.raises(ValueError, match='lifecycle_credit'):
        store.database.commit_record_events([record], [event])
    assert store.observe(record.id).memory_revision == before
    assert [item.event_type for item in store.list_events()] == [MemoryEventType.CREATED]
