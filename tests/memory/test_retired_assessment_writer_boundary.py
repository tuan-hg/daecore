from __future__ import annotations

import pytest

from daecore.memory.schema import MemoryEvent, MemoryEventType
from daecore.memory.store import MemoryStore

pytestmark = pytest.mark.usefixtures('canonical_store_authority')


@pytest.mark.parametrize(
    'event_type',
    [
        MemoryEventType.USED,
        MemoryEventType.VALIDATED,
        MemoryEventType.CONTRADICTED,
    ],
)
def test_ordinary_mutation_cannot_emit_a_retired_assessment(
    tmp_path,
    event_type,
) -> None:
    store = MemoryStore(tmp_path)
    record = store.remember('assessment writer boundary')
    before = len(store.list_events())

    with pytest.raises(ValueError, match='retired assessment'):
        store.backend.commit_record_events(
            [record],
            [MemoryEvent(record_id=record.id, event_type=event_type)],
        )

    assert len(store.list_events()) == before
    store.close()


def test_remember_transaction_uses_the_same_retired_event_boundary(tmp_path) -> None:
    store = MemoryStore(tmp_path)
    record = store.remember('remember transaction boundary')
    before = [event.to_dict() for event in store.list_events()]

    with pytest.raises(ValueError, match='retired assessment'):
        store.backend.commit_remember(
            record,
            MemoryEvent(record.id, MemoryEventType.VALIDATED),
        )

    assert [event.to_dict() for event in store.list_events()] == before
    store.close()
