"""Every possible physical file stays bound to its completed observation."""
from __future__ import annotations

from dataclasses import replace
from datetime import UTC, datetime

import pytest

from daecore.memory.name_state import FinishedNameScan, NameObservation
from daecore.storage.database import DB_ERRORS

pytestmark = pytest.mark.usefixtures('canonical_store_authority')
NOW = datetime(2026, 11, 1, tzinfo=UTC)


def _paths(*paths):
    return tuple('/workspace/' + path for path in paths)


def _publish(store, paths, *, offset=10):
    capture = store.capture_name_targets()
    at = NOW.timestamp() + offset
    observation = NameObservation('workspace', f'scan-{offset}', 'boot', at, at + 1, 'a' * 64, True,
                                  witness_path=paths[0] if len(paths) == 1 else None, file_paths=_paths(*paths))
    changed = store.commit_name_observations(capture, {target: (observation,) for target in capture.targets},
                                            completed=(FinishedNameScan('workspace', observation.scan_id, at + 1),))
    return capture, observation, changed


def test_files_replace_together_with_their_observation_and_current_marker(store):
    record = store.remember('Read `config.py`.', now=NOW).record
    _, _, changed = _publish(store, ('server/config.py', 'website/config.py'))
    assert changed == 1
    before = store.database.name_file_matches((record.id,))
    assert list(before.values()) == [_paths('server/config.py', 'website/config.py')]
    marker = store.database.name_observation_markers(('workspace',))['workspace']
    assert store.database.name_file_counts((record.id,)) == dict.fromkeys(before, 2)
    _publish(store, ('server/config.py',), offset=20)
    assert list(store.database.name_file_matches((record.id,)).values()) == [_paths('server/config.py')]
    assert store.database.name_observation_markers(('workspace',))['workspace'].revision > marker.revision


def test_repeating_the_same_finished_evidence_does_not_change_the_marker(store):
    record = store.remember('Read `config.py`.', now=NOW).record
    _publish(store, ('a/config.py', 'b/config.py'))
    before = store.database.name_observation_markers(('workspace',))
    _, _, changed = _publish(store, ('b/config.py', 'a/config.py', 'b/config.py'))
    assert changed == 0
    assert store.database.name_observation_markers(('workspace',)) == before
    assert list(store.database.name_file_matches((record.id,)).values()) == [_paths('a/config.py', 'b/config.py')]


def test_a_failed_file_write_preserves_the_previous_complete_set(store):
    record = store.remember('Read `config.py`.', now=NOW).record
    _publish(store, ('old/config.py',))
    before = (store.name_histories((record.id,)), store.database.name_file_matches((record.id,)),
              store.database.name_observation_markers(('workspace',)))
    connection = store.database._connection()
    connection.execute("CREATE TEMP TRIGGER refuse_file BEFORE INSERT ON name_file_matches "
                       "WHEN NEW.path='/workspace/z/config.py' BEGIN SELECT RAISE(ABORT, 'refused file'); END")
    try:
        with pytest.raises(DB_ERRORS, match='refused file'):
            _publish(store, ('a/config.py', 'z/config.py'), offset=20)
    finally:
        connection.execute('DROP TRIGGER refuse_file')
    assert (store.name_histories((record.id,)), store.database.name_file_matches((record.id,)),
            store.database.name_observation_markers(('workspace',))) == before


def test_absence_removes_current_file_matches_but_keeps_the_last_unique_witness(store):
    record = store.remember('Read `config.py`.', now=NOW).record
    _, observation, _ = _publish(store, ('old/config.py',))
    capture = store.capture_name_targets()
    absent = replace(observation, scan_id='gone', started_at=NOW.timestamp() + 20,
                     finished_at=NOW.timestamp() + 21, present=False, witness_path=None, file_paths=())
    assert store.commit_name_observations(capture, {target: (absent,) for target in capture.targets}) == 1
    assert store.database.name_file_matches((record.id,)) == {}
    assert next(iter(store.name_histories((record.id,)).values()))['workspace'].witness_path == 'old/config.py'


def test_erasure_removes_all_candidates_and_refuses_the_old_capture(store):
    record = store.remember('Read `config.py`.', now=NOW).record
    _publish(store, ('a/config.py', 'b/config.py'))
    capture = store.capture_name_targets()
    store.database.commit_erasure({record.id: record.incarnation_id})
    assert store.database.name_file_matches((record.id,)) == {}
    at = NOW.timestamp() + 20
    observation = NameObservation('workspace', 'later', 'boot', at, at + 1, 'a' * 64, True,
                                  file_paths=_paths('a/config.py', 'b/config.py'))
    assert store.commit_name_observations(capture, {target: (observation,) for target in capture.targets}) is None
    assert store.database.name_file_matches((record.id,)) == {}
