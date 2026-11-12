"""Presence cursors bind each workspace's partial and completed publication."""
from __future__ import annotations

from datetime import UTC, datetime

import pytest

from daecore.memory import name_state
from daecore.memory.name_state import FinishedNameScan, NameObservation, NameObservationMarker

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
