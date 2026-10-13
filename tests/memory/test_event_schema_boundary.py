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


@pytest.mark.parametrize('citations', [None, {}, [{'target_id': mem_ref('evidence')}]])
def test_correction_reason_citations_use_the_durable_citation_validator(citations) -> None:
    with pytest.raises(ValueError, match='citation'):
        MemoryEvent(record_id=mem_ref('target'), event_type=MemoryEventType.SUPERSEDED,
                    metadata={'reason_citations': citations})


@pytest.mark.parametrize('change', [
    {'current': None}, {'current': False}, {'active_annotation_ids': [mem_ref('not-a-note')]},
    {'active_annotation_ids': ['evt_' + 'a' * 64] * 2}, {'tier_mode': None},
])
def test_arrival_requires_an_unambiguous_received_snapshot(change) -> None:
    with pytest.raises(ValueError):
        MemoryEvent(record_id=mem_ref('received'), event_type=MemoryEventType.ARRIVED,
                    metadata={'lifecycle_credit': True, 'current': True, 'tier_mode': 'auto',
                              'active_annotation_ids': [], **change})


@pytest.mark.parametrize('value', [None, '', False])
def test_persisted_event_time_cannot_default_to_the_read_time(value):
    event = MemoryEvent(record_id=mem_ref('x'), event_type=MemoryEventType.CREATED)
    payload = event.to_dict()
    payload['created_at'] = value
    with pytest.raises(ValueError, match='created_at'):
        MemoryEvent.from_dict(payload)
