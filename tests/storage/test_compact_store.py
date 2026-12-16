"""The one rewrite that removes a store's empty pages replaces it only with a proven copy."""
from __future__ import annotations

import subprocess
import sys
import time
from contextlib import closing

import pytest

from daecore.sqlite_space import observe_pages
from daecore.storage import encrypted_snapshot
from daecore.storage.database import DB_ERRORS, EncryptedDbUnavailable, open_encrypted_db
from daecore.storage.encrypted_snapshot import BackupRestoreError, compact_encrypted_store

pytestmark = pytest.mark.usefixtures('offline_store_replacement_authority')
KEY = bytes(range(32))


@pytest.fixture
def path(tmp_path):
    """A store in the layout that keeps its empty pages, with gaps in its row numbers."""
    path = tmp_path / 'store.enc'
    with closing(open_encrypted_db(path, KEY, durability='full')) as conn:
        conn.execute('CREATE TABLE notes(body TEXT)')
        conn.execute('CREATE TABLE pairs(name TEXT PRIMARY KEY, value BLOB) WITHOUT ROWID')
        conn.execute('CREATE INDEX notes_body ON notes(body)')
        conn.execute("CREATE VIRTUAL TABLE words USING fts5(body, content='notes', content_rowid='rowid')")
        conn.executemany('INSERT INTO notes(rowid,body) VALUES(?,?)', ((i, f'note {i} ' + 'x' * 2000) for i in range(1, 900)))
        conn.execute('INSERT INTO words(rowid,body) SELECT rowid,body FROM notes')
        conn.executemany('INSERT INTO pairs VALUES(?,?)', ((f'{i:03}', bytes([i])) for i in range(100)))
        conn.execute('DELETE FROM notes WHERE rowid%3')
        conn.commit()
    return path


def _contents(path):
    with closing(open_encrypted_db(path, KEY, mode='recovery-ro')) as conn:
        return (observe_pages(conn), [tuple(row) for row in conn.execute('SELECT rowid,body FROM notes ORDER BY rowid')],
                [tuple(row) for row in conn.execute('SELECT * FROM pairs')],
                conn.execute("SELECT rowid FROM words WHERE words MATCH 'note AND 300'").fetchall()[0][0])


def _compact(path, **options):
    return compact_encrypted_store(path, KEY, owner_home=path.parent, **{'validate': lambda _conn: None} | options)


def _tamper(monkeypatch, sql):
    """Change the copy after it was written and before it is compared."""
    original = open_encrypted_db

    def opened(path, *args, **options):
        conn = original(path, *args, **options)
        if path.name == 'snapshot.enc':
            conn.execute(sql)
            conn.commit()
        return conn

    monkeypatch.setattr('daecore.storage.database.open_encrypted_db', opened)


def test_a_store_is_rewritten_without_its_empty_pages(path):
    before, *rows = _contents(path)
    assert before.auto_vacuum == 0 and before.free_pages > 100
    size = path.stat().st_size
    assert _compact(path) == (size, path.stat().st_size)
    after, *kept = _contents(path)
    assert kept == rows and (after.auto_vacuum, after.free_pages) == (2, 0) and path.stat().st_size < size / 2
    assert path.read_bytes()[:15] != b'SQLite format 3'


@pytest.mark.parametrize('change', [
    "UPDATE notes SET body='other' WHERE rowid=3", 'UPDATE notes SET rowid=100000 WHERE rowid=897',
    'DELETE FROM notes WHERE rowid=897', "INSERT INTO notes(body) VALUES('extra')",
    "UPDATE pairs SET value=x'00' WHERE name='050'", "DELETE FROM pairs WHERE name='099'",
    "INSERT INTO words(words) VALUES('delete-all')", 'DROP INDEX notes_body', 'CREATE TABLE extra(value)'])
def test_a_copy_that_differs_is_never_published(path, monkeypatch, change):
    before, file = _contents(path), path.stat().st_ino
    with monkeypatch.context() as patched:
        _tamper(patched, change)
        with pytest.raises(BackupRestoreError, match='the compact copy holds a different'):
            _compact(path)
    assert path.stat().st_ino == file and _contents(path) == before
    assert _compact(path)


def test_a_copy_its_owner_refuses_is_never_published(path):
    before, file = _contents(path), path.stat().st_ino

    def refuse(_conn):
        raise ValueError('not this schema')

    with pytest.raises(BackupRestoreError, match='could not be compacted: not this schema'):
        _compact(path, validate=refuse)
    assert path.stat().st_ino == file and _contents(path) == before


@pytest.mark.parametrize('spare, fits', [(0, True), (-1, False)])
def test_a_full_disk_leaves_the_store_as_it_was(path, monkeypatch, spare, fits):
    needed = _contents(path)[0].live_bytes + (64 << 20)
    monkeypatch.setattr('daecore.disk_capacity.free_bytes', lambda _path: needed + spare)
    if fits:
        assert _compact(path)
        return
    before = path.read_bytes()
    with pytest.raises(BackupRestoreError, match='no room'):
        _compact(path)
    assert path.read_bytes() == before


@pytest.mark.parametrize('use', ['idle', 'reading', 'writing'])
def test_a_store_another_connection_has_open_is_not_replaced(path, use):
    """Where an open file can be replaced, even an idle reader would go on reading the old one."""
    before, file = _contents(path), path.stat().st_ino
    with closing(open_encrypted_db(path, KEY, mode='active' if use == 'writing' else 'recovery-ro')) as other:
        other.execute('SELECT COUNT(*) FROM notes').fetchone()
        if use != 'idle':
            other.execute('BEGIN IMMEDIATE' if use == 'writing' else 'BEGIN')
            other.execute('SELECT COUNT(*) FROM notes').fetchone()
        with pytest.raises(BackupRestoreError, match='another process has the store open'):
            _compact(path)
        other.rollback()
    assert path.stat().st_ino == file and _contents(path) == before
    assert _compact(path)


def test_nobody_can_open_the_store_while_its_copy_is_made(path):
    refused = []

    def attempt(_copy):
        try:
            with closing(open_encrypted_db(path, KEY, deadline=time.monotonic() + 1)) as other:
                other.execute("INSERT INTO pairs VALUES('lost',x'01')")
                other.commit()
        except (EncryptedDbUnavailable, TimeoutError, *DB_ERRORS) as exc:
            refused.append(exc)

    _compact(path, validate=attempt)
    assert len(refused) == 1


def test_rows_still_in_the_write_log_reach_the_copy(path):
    """An earlier process that died left its last saves in the log; they are merged, never dropped."""
    script = ('import os,sys;from daecore.storage.database import open_encrypted_db;'
              'conn=open_encrypted_db(__import__("pathlib").Path(sys.argv[1]),bytes(range(32)),durability="full");'
              'conn.execute("INSERT INTO pairs VALUES(\'later\',x\'01\')");conn.commit();os._exit(0)')
    subprocess.run([sys.executable, '-c', script, str(path)], check=True)
    assert path.with_name(path.name + '-wal').stat().st_size
    _compact(path)
    assert not path.with_name(path.name + '-wal').exists()
    assert ('later', b'\x01') in _contents(path)[2]


def test_a_replacement_the_system_refuses_leaves_the_store_as_it_was(path, monkeypatch):
    before = _contents(path)

    def refuse(_source, _destination):
        raise PermissionError('in use')

    monkeypatch.setattr(encrypted_snapshot, 'durable_replace', refuse)
    with pytest.raises(BackupRestoreError, match='could not confirm durability'):
        _compact(path)
    assert _contents(path) == before
