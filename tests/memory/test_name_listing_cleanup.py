"""Cleanup keeps shared evidence that a new round uses before deletion."""

from contextlib import contextmanager
from datetime import UTC, datetime

import pytest

from tests._helpers.name_rounds import publish_round

pytestmark = pytest.mark.usefixtures('canonical_store_authority')
START = datetime(2026, 10, 20, tzinfo=UTC).timestamp()


def test_cleanup_skips_the_contents_of_a_live_listing(store, monkeypatch):
    listed = tuple((f'link/{i:04}', f'/workspace/{i:04}') for i in range(3000))
    assert publish_round(store, START, aliases={'workspace': listed}).published
    conn = store.database._connection()
    snapshot = store.database.query_snapshot
    steps = 0

    def progress():
        nonlocal steps
        steps += 1
        return 0

    @contextmanager
    def measured(**options):
        with snapshot(**options) as reader:
            read = reader._connection()
            read.set_progress_handler(progress, 1)
            try:
                yield reader
            finally:
                read.set_progress_handler(None, 0)

    monkeypatch.setattr(store.database, 'query_snapshot', measured)
    monkeypatch.setattr(store, '_locked', lambda: pytest.fail('nothing to delete'))
    conn.set_progress_handler(progress, 1)
    try:
        store._retire_name_rounds(None)
        assert store.database.retire_name_rounds(4) == 0
    finally:
        conn.set_progress_handler(None, 0)
    # Even one instruction per file would exceed this.
    assert 0 < steps < len(listed)


def test_cleanup_stays_bounded_across_live_and_abandoned_listings(store):
    listed = (('path.py', '/workspace/path.py'),)
    assert publish_round(store, START, workspaces=('a', 'b'), aliases={'a': listed, 'b': listed}).published
    rid = store.database.name_published_round()
    live = {project.alias_map for project in store.database.name_round_projects(rid).values()}
    # Each project owns its listing, so a change to one never reaches another with the same files.
    assert len(live) == 2

    def kept():
        return {alias_map for alias_map in live if list(map(tuple, store.database.name_alias_pairs(alias_map)))
                == list(listed)}

    conn = store.database._connection()
    with conn:
        conn.executemany('INSERT INTO name_alias_maps VALUES(?,?,?)',
                         ((key, str(i), '/unused') for key in ('0' * 64, 'f' * 64) for i in range(5)))
    removed = []
    while count := store.database.retire_name_rounds(3):
        assert 1 <= count <= 3
        assert kept() == live
        removed.append(count)
    assert sum(removed) == 10
    assert kept() == live
    assert publish_round(store, START + 2, workspaces=('b',), aliases={'b': listed}).published
    remaining = store.database.name_round_projects(store.database.name_published_round())['b'].alias_map
    assert kept() == {remaining}
    assert publish_round(store, START + 4, workspaces=()).published
    assert not kept()


@pytest.mark.parametrize('keep', ['name_rows', 'name_results'])
def test_cleanup_rechecks_every_shared_reference_after_a_new_round_starts(store, keep):
    from tests.memory.test_name_coverage import coverage

    db = store.database
    conn = db._connection()
    scope = coverage()
    store.remember('Use `first.py`.', now=datetime.fromtimestamp(START, UTC))
    path = '/workspace/first.py'
    assert not publish_round(store, START + 1, True, aliases={'workspace': (('first.py', path),)},
                             files=lambda *_: (path,), coverage=scope, coverage_hash=scope.digest,
                             still_valid=lambda: False).published
    tables = ('name_targets', 'name_coverage', 'name_match_sets', 'name_alias_maps')

    def shared():
        return {table: [tuple(row) for row in conn.execute(f'SELECT * FROM {table}')] for table in tables}

    original = shared()
    assert all(original.values())
    # Keep the real staged rows to replay a second writer adopting the same evidence.
    staged = {table: tuple(conn.execute(f'SELECT * FROM {table}').fetchone())[1:]
              for table in ('name_round_projects', keep)}
    new, _ = db.begin_name_round(started_at=START + 3, authorities={})
    while conn.execute("SELECT 1 FROM name_rounds WHERE state='retired'").fetchone():
        assert db.retire_name_rounds(4)
    assert shared() == original

    def reuse():
        with store._locked(), conn:
            for table, values in staged.items():
                slots = ','.join('?' for _ in values)
                conn.execute(f'INSERT INTO {table} VALUES(?,{slots})', (new, *values))
        return store._locked()

    removed = db.retire_name_rounds(4, take_turn=reuse)
    if keep == 'name_results':
        assert removed == 2
        original.update(name_coverage=[], name_match_sets=[])
    else:
        assert removed == 0
    assert shared() == original


def test_cancelled_cleanup_can_resume_after_another_writer_takes_its_page(store):
    db = store.database
    conn = db._connection()
    with conn:
        conn.executemany('INSERT INTO name_match_sets VALUES(?,?)', (('a' * 64, f'/file-{i}') for i in range(3)))
    with pytest.raises(InterruptedError):
        store._retire_name_rounds(lambda: True)
    assert conn.execute('SELECT count(*) FROM name_match_sets').fetchone()[0] == 3
    turns = []

    def compete():
        if not turns:
            assert db.retire_name_rounds(1) == 1
        turns.append(True)
        return store._locked()

    assert db.retire_name_rounds(1, take_turn=compete) == 1
    assert conn.execute('SELECT count(*) FROM name_match_sets').fetchone()[0] == 1
    store._retire_name_rounds(None)
    assert not conn.execute('SELECT 1 FROM name_match_sets').fetchone()


def test_cleanup_after_erasure_rolls_back_a_partial_delete_and_retries(store):
    from daecore.storage.database import DB_ERRORS

    db = store.database
    record = store.remember('Check `first.py`.', now=datetime.fromtimestamp(START, UTC)).record
    paths = ('/one/first.py', '/two/first.py')
    assert publish_round(store, START + 1, True, files=lambda *_: paths).published
    db.commit_erasure({record.id: record.incarnation_id})
    conn = db._connection()
    conn.execute("CREATE TEMP TRIGGER stop_cleanup AFTER DELETE ON name_match_sets "
                 "BEGIN SELECT RAISE(ABORT, 'cleanup refused'); END")
    try:
        with pytest.raises(DB_ERRORS, match='cleanup refused'):
            store._retire_name_rounds(None)
        assert not conn.in_transaction
        assert tuple(row[0] for row in conn.execute('SELECT path FROM name_match_sets ORDER BY path')) == paths
    finally:
        conn.execute('DROP TRIGGER stop_cleanup')
    store._retire_name_rounds(None)
    assert not conn.execute('SELECT 1 FROM name_match_sets').fetchone()
    assert not conn.execute('SELECT 1 FROM name_targets WHERE record_id=?', (record.id,)).fetchone()
