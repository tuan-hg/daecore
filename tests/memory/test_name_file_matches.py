"""Every possible physical file stays bound to the published check that matched it."""
from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime

import pytest

from daecore.storage.database import DB_ERRORS
from tests._helpers.name_rounds import publish_round

pytestmark = pytest.mark.usefixtures('canonical_store_authority')
NOW = datetime(2026, 11, 1, tzinfo=UTC)


def _paths(*paths):
    return tuple('/workspace/' + path for path in paths)


def _publish(store, paths, *, offset=10, present=True):
    return publish_round(store, NOW.timestamp() + offset, present, files=lambda _target, _workspace: _paths(*paths),
                         witness=lambda _target, _workspace: paths[0] if len(paths) == 1 else None)


def _files(store, record_id):
    """Each name's matched files in the published round, for the memory's rows."""
    found = store.database.name_round_rows(store.database.name_published_round(), (record_id,), files=True)
    return [row.files for rows in found.values() for row in rows.values()]


def _stored_sets(store):
    return store.database._connection().execute('SELECT COUNT(*) FROM name_match_sets').fetchone()[0]


@pytest.mark.parametrize('count', [0, 256, 257])
def test_a_published_listing_holds_exactly_the_captured_files(store, count):
    pairs = [(f'café/{n}.py', f'/workspace/"é"/{n}.py') for n in reversed(range(count))]
    expected = hashlib.sha256(json.dumps(sorted(pairs), separators=(',', ':')).encode()).hexdigest()
    assert publish_round(store, NOW.timestamp(), aliases={'workspace': pairs}).published
    project = store.database.name_round_projects(store.database.name_published_round())['workspace']
    assert store.database.name_listing_identity(project.alias_map) == expected
    # Another version names a copy by its content, and would take one changed in place for a whole one.
    assert project.alias_map != expected


def test_files_change_together_with_the_published_check(store):
    record = store.remember('Read `config.py`.', now=NOW).record
    assert _publish(store, ('server/config.py', 'website/config.py')).published
    assert _files(store, record.id) == [_paths('server/config.py', 'website/config.py')]
    before = store.database.name_published_round()
    _publish(store, ('server/config.py',), offset=20)
    assert _files(store, record.id) == [_paths('server/config.py')]
    assert store.database.name_published_round() > before


def test_an_unchanged_file_set_is_stored_once_and_shared_by_checks(store):
    record = store.remember('Read `config.py`.', now=NOW).record
    _publish(store, ('a/config.py', 'b/config.py'))
    _publish(store, ('b/config.py', 'a/config.py', 'b/config.py'), offset=20)
    assert _files(store, record.id) == [_paths('a/config.py', 'b/config.py')]
    assert _stored_sets(store) == 2


def test_a_failed_file_write_leaves_the_published_check_whole(store):
    record = store.remember('Read `config.py`.', now=NOW).record
    _publish(store, ('old/config.py',))
    before = (store.database.name_published_round(), _files(store, record.id))
    connection = store.database._connection()
    connection.execute("CREATE TEMP TRIGGER refuse_file BEFORE INSERT ON name_match_sets "
                       "WHEN NEW.path='/workspace/z/config.py' BEGIN SELECT RAISE(ABORT, 'refused file'); END")
    try:
        with pytest.raises(DB_ERRORS, match='refused file'):
            _publish(store, ('a/config.py', 'z/config.py'), offset=20)
    finally:
        connection.execute('DROP TRIGGER refuse_file')
    assert (store.database.name_published_round(), _files(store, record.id)) == before


def test_absence_removes_the_matched_files_but_keeps_the_last_unique_witness(store):
    record = store.remember('Read `config.py`.', now=NOW).record
    _publish(store, ('old/config.py',))
    assert _publish(store, (), offset=20, present=False).published
    assert _files(store, record.id) == [()]
    found = store.database.name_round_rows(store.database.name_published_round(), (record.id,))
    assert next(iter(found.values()))['workspace'].history.witness_path == 'old/config.py'


def test_erasure_removes_every_file_and_stops_the_check_that_captured_it(store):
    record = store.remember('Read `config.py`.', now=NOW).record
    _publish(store, ('a/config.py', 'b/config.py'))
    capture = store.capture_name_targets()
    store.database.commit_erasure({record.id: record.incarnation_id})
    assert _files(store, record.id) == []
    late = publish_round(store, NOW.timestamp() + 20, True, capture=capture,
                         files=lambda _target, _workspace: _paths('a/config.py', 'b/config.py'))
    assert not late.published and _files(store, record.id) == []
