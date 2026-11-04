"""Successor resolution distinguishes a known endpoint from an interrupted walk."""
from __future__ import annotations

from datetime import UTC, datetime
from itertools import pairwise
from types import SimpleNamespace

import pytest

from daecore.memory.correction_request import CorrectionRequest
from daecore.memory.correction_state import current_memory_state, resolve_successor
from daecore.memory.records.coordinates import Origin
from daecore.memory.records.succession import TERMINAL_SUCCESSION, SuccessionEndpoint
from tests._helpers.memory_revisions import ABSENT_REVISION, observation_fixture
from tests._helpers.records import make_record

_AT = datetime(2026, 1, 2, tzinfo=UTC)


def _chain(length):
    records = [make_record(f'revision {i}', created_at=_AT, updated_at=_AT) for i in range(length)]
    for prior, successor in pairwise(records):
        prior.invalid_at = _AT
        prior.superseded_by = successor.id
        prior.succession = SuccessionEndpoint('successor', successor.id, successor.incarnation_id)
    return records


@pytest.mark.parametrize('state', ['current', 'retired', 'pending'])
def test_an_exact_terminal_needs_no_successor_read(state):
    target = make_record('correction target')
    record = make_record('terminal', invalid_at=_AT if state == 'retired' else None,
                         pending_winner_for=target.id if state == 'pending' else None)

    def unexpected_read(_id):
        pytest.fail('a terminal record has no successor to read')

    resolution = resolve_successor(record, unexpected_read, max_hops=0)

    assert resolution.state == state
    assert resolution.last_available is record
    assert current_memory_state(SimpleNamespace(get_record=unexpected_read), observation_fixture(record), include_correction=False) == {
        'id': record.id, 'state': state,
        'memory_revision': ABSENT_REVISION,
    }


@pytest.mark.parametrize('ending', ['current', 'retired', 'pending', 'unavailable', 'cycle'])
def test_successor_resolution_does_not_invent_a_current_endpoint(ending):
    first, middle, last = _chain(3)
    records = {record.id: record for record in (first, middle, last)}
    if ending == 'retired':
        last.invalid_at = _AT
        last.succession = TERMINAL_SUCCESSION
    elif ending == 'pending':
        last.pending_winner_for = first.id
    elif ending == 'unavailable':
        del records[last.id]
    elif ending == 'cycle':
        last.invalid_at = _AT
        last.superseded_by = middle.id
        last.succession = SuccessionEndpoint('successor', middle.id, middle.incarnation_id)
    before = {key: record.to_dict() for key, record in records.items()}

    resolution = resolve_successor(first, records.get)
    state = current_memory_state(SimpleNamespace(get_record=records.get), observation_fixture(first), include_correction=False)

    assert resolution.state == ending
    assert resolution.last_available is (middle if ending == 'unavailable' else last)
    assert state == {'id': first.id, 'state': 'retired',
                     'memory_revision': ABSENT_REVISION,
                     **({'replaced_by': last.id} if ending == 'current' else {})}
    assert {key: record.to_dict() for key, record in records.items()} == before


@pytest.mark.parametrize('length,expected', [(257, 'current'), (258, 'limit_reached')])
def test_bounded_walk_knows_whether_its_last_permitted_read_reached_the_end(length, expected):
    chain = _chain(length)
    records = {record.id: record for record in chain}
    reads = []

    def read(record_id):
        reads.append(record_id)
        return records.get(record_id)

    resolution = resolve_successor(chain[0], read, max_hops=256)

    assert resolution.state == expected
    assert resolution.last_available is chain[256]
    assert reads == [record.id for record in chain[1:257]]
    # The retry adapter has no inspection page cap and still finds the end.
    assert current_memory_state(SimpleNamespace(get_record=records.get), observation_fixture(chain[0]), include_correction=False) == {
        'id': chain[0].id, 'state': 'retired', 'replaced_by': chain[-1].id,
        'memory_revision': ABSENT_REVISION,
    }


def test_retry_state_does_not_disclose_a_successor_without_import_consent():
    successor = make_record('source-owned replacement', origin=Origin.IMPORTED, origin_subtype='codex')
    original = make_record('retired wording', superseded_by=successor.id, invalid_at=_AT)
    database = SimpleNamespace(get_record={successor.id: successor}.get)

    assert current_memory_state(database, observation_fixture(original), include_correction=False) == {
        'id': original.id, 'state': 'retired',
        'memory_revision': ABSENT_REVISION,
    }


def test_successor_read_failure_is_not_reported_as_missing_history():
    original, _successor = _chain(2)

    def unreadable(_id):
        raise OSError('canonical store unavailable')

    with pytest.raises(OSError, match='canonical store unavailable'):
        resolve_successor(original, unreadable)


@pytest.mark.usefixtures('canonical_store_authority')
def test_the_state_of_a_retired_memory_names_the_correction_that_retired_it(store):
    """A changed retry or a retired re-save reads this: the author entry is what ties the two."""
    from daecore.memory.correction import supersede_record
    from tests._helpers.memory_revisions import reviewed_revisions

    record = store.remember('A claim that later changed.').record
    correction = supersede_record(store, record.id, CorrectionRequest(reason='The evidence moved.', expected_revisions=reviewed_revisions(store, record.id)))
    state = current_memory_state(store.database, store.observe(record.id))
    assert (state['correction_id'], state['reason'], state['correction_action']) == (
        correction['correction_id'], 'The evidence moved.', 'applied',
    )
