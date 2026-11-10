"""Presence cursors bind each workspace's partial and completed publication."""
from __future__ import annotations

import json
from datetime import UTC, datetime

import pytest

from daecore.memory import name_state
from daecore.memory.canonical.errors import MemoryStoreIntegrityError
from daecore.memory.name_state import FinishedNameScan, NameObservation, NameObservationMarker
from daecore.storage.database import DB_ERRORS

pytestmark = pytest.mark.usefixtures('canonical_store_authority')
NOW = datetime(2026, 11, 1, tzinfo=UTC)


def _markers(store):
    return store.database.name_observation_markers(('selected', 'unselected'))


def test_completed_empty_scan_is_available_without_inventing_observations(store):
    capture = store.capture_name_targets()
    finished = FinishedNameScan('selected', 'empty-scan', NOW.timestamp())
    assert store.commit_name_observations(capture, {}, completed=(finished,)) == 0
    markers = _markers(store)
    assert markers['selected'] == NameObservationMarker(1, finished.scan_id, finished.finished_at)
    assert markers['unselected'] == NameObservationMarker()
    assert store.database.name_targets() == ()
    # Closing the same empty scan again does not invalidate an unchanged page.
    assert store.commit_name_observations(store.capture_name_targets(), {}, completed=(finished,)) == 0
    assert _markers(store) == markers


@pytest.mark.parametrize('cancel', [False, True])
def test_each_batch_changes_only_its_workspace_and_keeps_last_finished_scan(store, monkeypatch, cancel):
    monkeypatch.setattr(name_state, 'ROUND_BATCH_ROWS', 17)
    monkeypatch.setattr(name_state, 'ROUND_BATCH_PAUSE_SECONDS', 0)
    prior = FinishedNameScan('selected', 'previous', NOW.timestamp())
    store.commit_name_observations(store.capture_name_targets(), {}, completed=(prior,))
    for filename in ('first.py', 'second.py'):
        store.remember(f'Read `{filename}`.', now=NOW)
    capture = store.capture_name_targets()
    at = NOW.timestamp() + 10
    observation = NameObservation('selected', 'new-scan', 'new-boot', at, at + 1, 'a' * 64, True)
    observed = []

    def between():
        observed.append(_markers(store))
        return cancel and len(observed) == 2

    def publish():
        return store.commit_name_observations(
            capture, {target: (observation,) for target in capture.targets}, cancelled=between,
            completed=(FinishedNameScan('selected', 'new-scan', at + 1),),
        )

    if cancel:
        with pytest.raises(InterruptedError, match='publication cancelled'):
            publish()
    else:
        assert publish() == 2
    assert len(observed) == 2
    assert observed[0]['selected'] == NameObservationMarker(1, 'previous', prior.finished_at)
    assert observed[1]['selected'] == NameObservationMarker(2, 'previous', prior.finished_at)
    assert _markers(store)['unselected'] == NameObservationMarker()
    marker = _markers(store)['selected']
    assert marker == (NameObservationMarker(2, 'previous', prior.finished_at) if cancel
                      else NameObservationMarker(4, 'new-scan', at + 1))


def test_invalidation_advances_the_marker_without_erasing_the_last_finished_round(store):
    store.remember('Read `file.py`.', now=NOW)
    capture = store.capture_name_targets()
    at = NOW.timestamp() + 10
    observation = NameObservation('selected', 'scan', 'boot', at, at + 1, 'a' * 64, True)
    store.commit_name_observations(capture, {target: (observation,) for target in capture.targets},
                                  completed=(FinishedNameScan('selected', 'scan', at + 1),))
    before = _markers(store)
    assert store.invalidate_name_observations(store.capture_name_targets()) == 1
    after = _markers(store)
    assert after['selected'] == NameObservationMarker(before['selected'].revision + 1, 'scan', at + 1)
    assert after['unselected'] == before['unselected']


def test_failed_batch_does_not_publish_a_paging_marker(store):
    store.remember('Read `file.py`.', now=NOW)
    capture = store.capture_name_targets()
    at = NOW.timestamp() + 10
    observation = NameObservation('selected', 'scan', 'boot', at, at + 1, 'a' * 64, True)
    connection = store.database._connection()
    connection.execute("CREATE TEMP TRIGGER refuse_name BEFORE INSERT ON name_observations "
                       "BEGIN SELECT RAISE(ABORT, 'refused observation'); END")
    try:
        with pytest.raises(DB_ERRORS, match='refused observation'):
            store.commit_name_observations(capture, {target: (observation,) for target in capture.targets},
                                          completed=(FinishedNameScan('selected', 'scan', at + 1),))
        assert _markers(store)['selected'] == NameObservationMarker()
    finally:
        connection.execute('DROP TRIGGER refuse_name')


@pytest.mark.parametrize('changes', [
    {'revision': False}, {'revision': None}, {'finished_at': 'yesterday'}, {'scan_id': None}, {'unexpected': 1},
])
def test_malformed_marker_refuses_instead_of_reporting_an_unchecked_workspace(store, changes):
    finished = FinishedNameScan('selected', 'scan', NOW.timestamp())
    store.commit_name_observations(store.capture_name_targets(), {}, completed=(finished,))
    connection = store.database._connection()
    value = {'revision': 1, 'scan_id': 'scan', 'finished_at': finished.finished_at, **changes}
    connection.execute("UPDATE runtime_state SET value=? WHERE json_valid(value) "
                       "AND json_extract(value,'$.scan_id')='scan'", (json.dumps(value),))
    with pytest.raises(MemoryStoreIntegrityError, match='malformed'):
        _markers(store)
