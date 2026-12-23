"""A memory store is rewritten once without its empty space, and gives later empty space back in small steps."""
from __future__ import annotations

import time
from contextlib import closing
from datetime import UTC, datetime, timedelta

import pytest

from daecore import sqlite_space
from daecore.memory.store import MemoryStore
from daecore.storage.database import open_encrypted_db
from daecore.storage.encrypted_snapshot import BackupRestoreError
from tests._helpers.name_rounds import publish_round
from tests._helpers.old_store_layout import pages, use_old_layout

pytestmark = pytest.mark.usefixtures('canonical_store_authority')
NOW = datetime(2026, 12, 1, tzinfo=UTC)


def _remember(store, *texts):
    return [store.remember(text, now=NOW + timedelta(seconds=index)).record.id for index, text in enumerate(texts)]


def _row_numbers(store):
    return [tuple(row) for row in store.database._connection().execute('SELECT rowid,id FROM records ORDER BY rowid')]


def _word_index_faults(store):
    found = store.repair_word_index(rebuild=False)
    return found['entry_faults'], found['text_error']


def test_a_new_store_can_return_its_empty_pages_from_the_start(store):
    _remember(store, 'Deploys need a database backup.')
    assert pages(store).auto_vacuum == 2
    # The store keeps its open connection and the row check it already passed.
    connection, admitted = store.database._connection(), store.database._admission
    assert store.compact(on_start=lambda: pytest.fail('a rewrite began')) is None
    assert store.database._connection() is connection and store.database._admission is admitted


def test_an_older_store_is_rewritten_whole_and_goes_on_working(store):
    saved = _remember(store, 'The parser owns escapes.', 'Deploys need a database backup.', 'The relay restarts itself.')
    assert publish_round(store, NOW.timestamp(), aliases={'workspace': (('src/a.py', '/workspace/src/a.py'),)}).published
    use_old_layout(store)
    with store._locked():
        store.database.commit_erasure({saved[1]: store.get(saved[1]).incarnation_id})
    identity, numbers, before = store.read_identity_snapshot(), _row_numbers(store), pages(store)
    assert before.auto_vacuum == 0 and before.free_pages > 100

    began = []
    old, new = store.compact(on_start=lambda: began.append(True))

    assert began == [True] and new < old
    assert pages(store).auto_vacuum == 2 and pages(store).free_pages == 0
    assert store.read_identity_snapshot() == identity and _row_numbers(store) == numbers
    assert _word_index_faults(store) == (0, None)
    # The store keeps serving this owner and any later one, and is not rewritten again.
    _remember(store, 'Saved after the rewrite.')
    with closing(MemoryStore(store.authority_config, create=False)) as later:
        assert {record.content for record in later.list_records()} == {
            'The parser owns escapes.', 'The relay restarts itself.', 'Saved after the rewrite.'}
        assert later.compact() is None


def test_a_store_whose_rows_no_longer_pass_their_checks_is_not_replaced(store):
    """The copy is proved as any store is when it opens, so a rewrite never hides damage behind a fresh file."""
    _remember(store, 'The parser owns escapes.')
    use_old_layout(store)
    with closing(open_encrypted_db(store.database.store_path, store.database._key, durability='full')) as conn:
        conn.execute('PRAGMA ignore_check_constraints=ON')
        conn.execute("UPDATE records SET origin='summoned'")
        conn.commit()
    before = store.database.store_path.stat().st_ino
    with pytest.raises(BackupRestoreError, match='could not be compacted'):
        store.compact()
    assert store.database.store_path.stat().st_ino == before


def _leave_empty_pages(store, at):
    """A published list of 4,000 files that the next round replaces with none."""
    files = tuple((f'runs/{number:05}/{"x" * 200}.json', f'/workspace/{number:05}') for number in range(4000))
    assert publish_round(store, NOW.timestamp() + at, aliases={'workspace': files}).published


@pytest.fixture
def unhurried(monkeypatch):
    """Give each step half a minute instead of 100 ms, so a busy machine changes no result, and at most 64 pages
    instead of 4,096, so returning a small list takes several."""
    for_owner, reclaim = sqlite_space.reclaim_for_owner, sqlite_space.reclaim_pages
    monkeypatch.setattr(sqlite_space, 'reclaim_for_owner', lambda connection, directory: for_owner(
        connection, directory, deadline=time.monotonic() + 30))
    monkeypatch.setattr(sqlite_space, 'reclaim_pages', lambda connection, **options: reclaim(
        connection, max_pages=64, **options))
    monkeypatch.setattr('daecore.memory.code_references.limits.ROUND_BATCH_PAUSE_SECONDS', 0)


@pytest.fixture
def no_headroom(monkeypatch, unhurried):
    """Return every empty page, where a real store keeps at least 16 MiB of them for its own growth."""
    monkeypatch.setattr(sqlite_space, 'retained_pages', lambda _usage, _available: 0)


def test_the_hourly_check_returns_what_it_deleted_to_the_disk(store, no_headroom):
    conn = store.database._connection()
    settings = [conn.execute(f'PRAGMA {name}').fetchone()[0] for name in ('busy_timeout', 'wal_autocheckpoint')]
    _remember(store, 'The parser owns escapes.')
    _leave_empty_pages(store, 0)
    size = store.database.store_path.stat().st_size

    assert publish_round(store, NOW.timestamp() + 10).published

    assert pages(store).free_pages == 0 and store.database.store_path.stat().st_size < size / 2
    assert [conn.execute(f'PRAGMA {name}').fetchone()[0] for name in ('busy_timeout', 'wal_autocheckpoint')] == settings
    assert [record.content for record in store.list_records()] == ['The parser owns escapes.']
    assert _word_index_faults(store) == (0, None)


def test_a_store_keeps_empty_pages_for_its_own_growth(store, unhurried):
    _leave_empty_pages(store, 0)
    count = pages(store).page_count
    assert publish_round(store, NOW.timestamp() + 10).published
    # What these rows left is less than the 16 MiB that ordinary saves may use again.
    assert pages(store).free_pages > 100 and pages(store).page_count >= count


def test_a_store_in_use_keeps_its_empty_pages_until_a_later_check(store, no_headroom):
    _leave_empty_pages(store, 0)
    with closing(open_encrypted_db(store.database.store_path, store.database._key, mode='recovery-ro')) as reader:
        reader.execute('BEGIN')
        reader.execute('SELECT COUNT(*) FROM name_alias_maps').fetchone()
        assert publish_round(store, NOW.timestamp() + 10).published
        assert pages(store).free_pages > 100
        reader.rollback()
    assert publish_round(store, NOW.timestamp() + 20).published
    assert pages(store).free_pages == 0


def test_a_busy_database_never_fails_a_published_check(store, no_headroom, monkeypatch):
    """Another connection can begin a write after a step has settled the log and before it returns a page."""
    _leave_empty_pages(store, 0)
    with closing(open_encrypted_db(store.database.store_path, store.database._key)) as writer:
        settle, refused = sqlite_space.settle_wal, []

        def then_another_writes(*args, **options):
            result = settle(*args, **options)
            writer.execute('BEGIN IMMEDIATE')
            refused.append(result)
            return result

        monkeypatch.setattr(sqlite_space, 'settle_wal', then_another_writes)
        assert publish_round(store, NOW.timestamp() + 10).published
        assert refused == [None]
        writer.rollback()
    assert pages(store).free_pages > 100


def test_returning_space_stops_when_a_step_frees_nothing(store, monkeypatch):
    from daecore.sqlite_space import PageReclamation

    usage, steps = pages(store), []

    def slow():
        steps.append(True)
        assert len(steps) < 5
        return PageReclamation('pending', 'the disk is too slow for one step', usage, usage)

    monkeypatch.setattr(store.database, 'reclaim_space', slow)
    assert publish_round(store, NOW.timestamp()).published and steps == [True]
