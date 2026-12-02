"""Current event payloads keep their exact, typed shapes."""
from __future__ import annotations

import pytest

from daecore.memory.records.contracts import MemoryEventType
from daecore.memory.records.schema import MemoryEvent
from tests._helpers.evidence_ids import mem_ref


@pytest.mark.parametrize('event_type,value', [
    (MemoryEventType.CREATED, 1), (MemoryEventType.CREATED, None),
    (MemoryEventType.CREATED, 'true'), (MemoryEventType.REAFFIRMED, True),
])
def test_unpublished_creation_is_a_typed_birth_fact(event_type, value) -> None:
    with pytest.raises(ValueError, match='created_pending_correction'):
        MemoryEvent(record_id=mem_ref('x'), event_type=event_type,
                    metadata={'created_pending_correction': value})


@pytest.mark.parametrize('event_type', ['unknown_event', 'returned', 'tier_mode_changed'])
def test_unknown_event_type_is_refused(event_type) -> None:
    with pytest.raises(ValueError):
        MemoryEvent(record_id=mem_ref("x"), event_type=event_type)


@pytest.mark.parametrize('citations', [[], [{'target_id': mem_ref('evidence')}]])
def test_a_correction_event_refuses_reason_citations_even_none(citations) -> None:
    """A correction's reason is prose: an event still carrying the field, even empty, is refused."""
    with pytest.raises(ValueError, match='carries no reason or metadata'):
        MemoryEvent(record_id=mem_ref('target'), event_type=MemoryEventType.SUPERSEDED,
                    metadata={'reason_citations': citations})


@pytest.mark.parametrize('change', [
    {'current': None}, {'current': 1}, {'tier_mode': 'auto'}, {'lifecycle_credit': False}, {'notes': []},
    {'carried_notes': None}, {'carried_notes': ['not a revision']},
    {'carried_notes': ['b' * 32, 'a' * 32]}, {'carried_notes': ['a' * 32, 'a' * 32]},
])
def test_arrival_requires_an_unambiguous_received_snapshot(change) -> None:
    received = {'current': True, 'carried_notes': ['a' * 32]}
    MemoryEvent(record_id=mem_ref('received'), event_type=MemoryEventType.ARRIVED, metadata=received)
    MemoryEvent(record_id=mem_ref('received'), event_type=MemoryEventType.ARRIVED,
                metadata={**received, 'current': False})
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
