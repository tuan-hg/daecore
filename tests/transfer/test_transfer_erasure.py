"""The destination's permanent erasure authority outranks transferred history."""
from __future__ import annotations

import pytest

from tests.transfer._harness import DESTINATION_USER


@pytest.mark.usefixtures('canonical_store_authority')
def test_records_the_destination_erased_are_withheld_and_their_references_scrubbed(homes) -> None:
    from contextlib import closing

    from daecore.config import load_config
    from daecore.memory.records.contracts import MemoryEventType
    from daecore.memory.records.schema import MemoryEvent
    from daecore.memory.store import MemoryStore

    seeded = homes.seed_source()
    homes.prepare_destination()
    erased = seeded['records'][1]
    survivor = seeded['records'][0]
    homes.annotate_source_record(survivor.id, 'Evidence from a related record.', cites=[erased.id])
    # A retained state event exercises structural free-text and metadata
    # redaction; source-local usage events deliberately do not travel.
    with homes.as_source(), closing(MemoryStore(load_config())) as store:
        event = MemoryEvent(
            record_id=survivor.id, event_type=MemoryEventType.SOURCE_WITHDRAWN,
            reason=f'The retained decision referred to {erased.id}.',
            metadata={'decision_reference': erased.id},
        )
        store.backend.commit_record_events([store.get(survivor.id)], [event])
    generation = homes.seal_destination_erasure(erased.id, erased.incarnation_id)
    assert generation >= 1

    outcome, sent = homes.receive()

    assert outcome.ok is True, outcome.to_dict()
    assert outcome.erasure_withheld == 1
    assert sent['erasure_withheld'] == 1
    assert sent['offered_counts']['records'] == len(seeded['record_ids'])
    assert sent['counts']['records'] == len(seeded['record_ids']) - 1
    assert outcome.counts['records'] == len(seeded['record_ids']) - 1

    destination = homes.read_store(homes.destination, DESTINATION_USER)
    assert erased.id not in destination['records']
    assert survivor.id in destination['records']
    # Creations, reinforcement, note and state event, minus erased creation, plus arrivals.
    assert destination['events'] == len(seeded['record_ids']) + 2 + len(destination['records'])
    annotations = [
        event for event in destination['event_list']
        if event.record_id == survivor.id and event.event_type.value == 'annotated'
    ]
    assert len(annotations) == 1
    assert annotations[0].metadata['citations'] == []
    assert destination['records'][survivor.id].metadata['annotations'][0]['citations'] == []
    decision = next(row for row in destination['event_list'] if row.event_id == event.event_id)
    assert erased.id not in decision.reason and erased.id not in str(decision.metadata)
    assert '[erased-memory-reference]' in decision.reason
    assert 'decision_reference' not in decision.metadata
    (assertion,) = [row for row in destination['event_list'] if row.event_type.value == 'reinforced']
    assert assertion.metadata['lifecycle_credit'] is False
    assert erased.id not in assertion.reason and 'peer' not in assertion.metadata
    assert '[erased-memory-reference]' in assertion.reason
    assert not any(event.record_id == erased.id for event in destination['event_list'])
    assert erased.id not in homes.index_memory_ids(homes.destination, DESTINATION_USER)
