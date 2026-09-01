"""The destination's permanent erasure authority outranks transferred history."""
from __future__ import annotations

import pytest

from tests.transfer._harness import DESTINATION_USER, TransferHomes


@pytest.fixture
def homes(tmp_path) -> TransferHomes:
    return TransferHomes(tmp_path)


def test_records_the_destination_erased_are_withheld_and_their_references_scrubbed(homes) -> None:
    seeded = homes.seed_source()
    homes.prepare_destination()
    erased = seeded['records'][1]
    survivor = seeded['records'][0]
    generation = homes.seal_destination_erasure(erased.id, erased.incarnation_id)
    assert generation >= 1

    outcome, sent = homes.receive()

    assert outcome.ok is True, outcome.to_dict()
    assert outcome.erasure_withheld == 1
    assert sent['erasure_withheld'] == 1
    assert sent['offered_counts']['records'] == len(seeded['record_ids'])
    assert sent['counts']['records'] == len(seeded['record_ids']) - 1
    assert outcome.counts['records'] == len(seeded['record_ids']) - 1
    assert outcome.counts['edges'] == 0

    destination = homes.read_store(homes.destination, DESTINATION_USER)
    assert erased.id not in destination['records']
    assert survivor.id in destination['records']
    assert destination['edges'] == 0
    assert destination['events'] == seeded['events'] - 1
    reinforced = [
        event for event in destination['event_list']
        if event.record_id == survivor.id and event.event_type.value == 'reinforced'
    ]
    assert len(reinforced) == 1
    assert erased.id not in (reinforced[0].reason or '')
    assert erased.id not in str(reinforced[0].metadata)
    assert not any(event.record_id == erased.id for event in destination['event_list'])
    assert erased.id not in homes.index_memory_ids(homes.destination, DESTINATION_USER)
