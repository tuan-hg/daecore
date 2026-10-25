"""Bounded page reclamation with real SQLite and encrypted SQLCipher files."""
import hashlib
import sqlite3
import time
from contextlib import closing

import pytest

from daecore.sqlite_space import observe_pages, reclaim_pages, retained_pages
from daecore.storage.database import DB_OPERATIONAL_ERRORS, open_encrypted_db

KEY = bytes(range(32))


@pytest.fixture(params=['plain', 'encrypted'])
def database(tmp_path, request):
    path = tmp_path / 'data.db'

    def connect(*, readonly=False):
        if request.param == 'encrypted':
            return open_encrypted_db(path, KEY, mode='recovery-ro' if readonly else 'active')
        return sqlite3.connect(path.as_uri() + ('?mode=ro' if readonly else '?mode=rwc'), uri=True, timeout=0)

    connection = connect()
    connection.execute('PRAGMA auto_vacuum=INCREMENTAL')
    connection.execute('VACUUM')  # Install the pointer map while this fixture is empty.
    connection.execute('CREATE TABLE payloads(id INTEGER PRIMARY KEY, data BLOB NOT NULL)')
    connection.executemany('INSERT INTO payloads VALUES(?,?)', ((i, bytes([i % 256]) * 16384) for i in range(2048)))
    connection.commit()
    connection.execute('PRAGMA wal_checkpoint(TRUNCATE)').fetchone()
    connection.execute('PRAGMA busy_timeout=0')
    try:
        yield path, connection, connect
    finally:
        connection.close()


def _identity(connection):
    digest = hashlib.sha256()
    for identity, body in connection.execute('SELECT id,data FROM payloads ORDER BY id'):
        digest.update(identity.to_bytes(8, 'big'))
        digest.update(body)
    return digest.digest()


def _reclaim(connection, *, pressure=False):
    return reclaim_pages(connection, deadline=time.monotonic() + .2,
                         available_bytes=0 if pressure else 1 << 40)


def test_backlog_progress_preserves_live_bytes_and_reusable_headroom(database):
    path, connection, _connect = database
    original_size = path.stat().st_size
    connection.execute('DELETE FROM payloads WHERE id >= 512')
    connection.commit()
    identity = _identity(connection)
    before = observe_pages(connection)
    assert before.reusable_bytes > 16 << 20
    for _ in range(8):
        result = _reclaim(connection)
        if result.status == 'complete':
            break
    assert result.status == 'complete'
    assert 0 < result.after.free_pages <= retained_pages(result.after, 1 << 40)
    assert result.after.page_count < before.page_count
    assert _identity(connection) == identity
    assert path.stat().st_size < original_size

    # Ordinary four-MiB bursts reuse the retained pages instead of repeatedly
    # shrinking and regrowing the database after every delete.
    kept_pages = result.after.page_count
    for _ in range(3):
        connection.executemany('INSERT INTO payloads VALUES(?,?)', ((i, b'x' * 16384) for i in range(512, 768)))
        connection.commit()
        connection.execute('DELETE FROM payloads WHERE id >= 512')
        connection.commit()
        assert _reclaim(connection).after.page_count <= kept_pages + 2
    for _ in range(8):
        result = _reclaim(connection, pressure=True)
        if result.status == 'complete':
            break
    assert result.status == 'complete' and result.after.reusable_bytes <= 1 << 20
    assert _identity(connection) == identity


def test_held_writer_never_uses_the_old_seconds_long_busy_wait(database):
    _path, connection, connect = database
    connection.execute('DELETE FROM payloads WHERE id >= 512')
    connection.commit()
    with closing(connect()) as writer:
        writer.execute('BEGIN IMMEDIATE')
        # Make the read-only page observation possible in DELETE journal mode;
        # the first attempted mutation must still meet the actual writer lock.
        connection.execute('PRAGMA busy_timeout=0')
        started = time.perf_counter()
        try:
            result = _reclaim(connection, pressure=True)
        except DB_OPERATIONAL_ERRORS:
            pass
        else:
            assert result.status == 'deferred'
        assert time.perf_counter() - started < .5
        writer.rollback()


def test_observation_keeps_an_existing_transaction_and_never_checkpoints(database):
    path, connection, _connect = database
    trace = []
    connection.set_trace_callback(trace.append)
    connection.execute('BEGIN')
    before = path.read_bytes()
    usage = observe_pages(connection)
    assert connection.in_transaction and usage.page_count > 0
    assert path.read_bytes() == before
    assert not any('checkpoint' in sql.lower() or 'vacuum(' in sql.lower() for sql in trace)
    connection.rollback()
    connection.set_trace_callback(None)


def test_old_wal_reader_defers_without_growing_the_log(tmp_path):
    path = tmp_path / 'reader.enc'
    with closing(open_encrypted_db(path, KEY)) as writer:
        writer.execute('PRAGMA auto_vacuum=INCREMENTAL')
        writer.execute('VACUUM')
        writer.execute('CREATE TABLE values_to_keep(id INTEGER PRIMARY KEY, body BLOB)')
        writer.executemany('INSERT INTO values_to_keep VALUES(?,?)', ((i, b'x' * 8192) for i in range(256)))
        writer.commit()
        writer.execute('PRAGMA wal_checkpoint(TRUNCATE)').fetchone()
        with closing(open_encrypted_db(path, KEY, mode='recovery-ro')) as reader:
            reader.execute('BEGIN')
            assert reader.execute('SELECT count(*) FROM values_to_keep').fetchone()[0] == 256
            writer.execute('DELETE FROM values_to_keep WHERE id > 0')
            writer.commit()
            writer.execute('PRAGMA busy_timeout=0')
            before = observe_pages(writer)
            wal = path.with_name(path.name + '-wal')
            size = wal.stat().st_size
            result = _reclaim(writer, pressure=True)
            assert result.status == 'deferred' and 'pins' in result.reason
            assert result.after == before and wal.stat().st_size == size
            assert reader.execute('SELECT count(*) FROM values_to_keep').fetchone()[0] == 256
        for _ in range(4):  # A time-bounded checkpoint may consume a whole pass after the reader leaves.
            result = _reclaim(writer, pressure=True)
            if result.status == 'complete':
                break
        assert result.status == 'complete' and result.after.page_count < before.page_count
        assert writer.execute('SELECT count(*) FROM values_to_keep').fetchone()[0] == 1


def test_checkpoint_deadline_cancels_a_log_that_grows_after_admission(tmp_path):
    import threading

    from daecore.sqlite_space import settle_wal

    path = tmp_path / 'growing.enc'
    with (closing(open_encrypted_db(path, KEY)) as maintenance,
          closing(open_encrypted_db(path, KEY)) as writer):
        maintenance.execute('CREATE TABLE accepted(id INTEGER PRIMARY KEY, body BLOB)')
        maintenance.commit()
        maintenance.execute('PRAGMA wal_checkpoint(TRUNCATE)').fetchone()
        maintenance.execute('PRAGMA busy_timeout=0')
        writer.execute('PRAGMA wal_autocheckpoint=0')
        writer.execute('INSERT INTO accepted VALUES(1, ?)', (b'first',))
        writer.commit()
        admitted, interrupted = [], threading.Event()

        class GrowingLog:
            def execute(self, sql):
                if sql == 'PRAGMA wal_checkpoint(TRUNCATE)':
                    # A real writer can enlarge the log after NOOP. Hold the
                    # caller here until its guard has fired once while idle,
                    # then prove a later native checkpoint is still cancelled.
                    writer.execute('INSERT INTO accepted VALUES(2, zeroblob(?))', (65 << 20,))
                    writer.commit()
                    assert interrupted.wait(1)
                cursor = maintenance.execute(sql)
                if sql == 'PRAGMA wal_checkpoint(NOOP)':
                    value = cursor.fetchone()
                    admitted.append(value)
                    class Result:
                        def fetchone(self):
                            return value
                    return Result()
                return cursor

            def interrupt(self):
                maintenance.interrupt()
                interrupted.set()

        started = time.monotonic()
        reason = settle_wal(GrowingLog(), 4096, deadline=started + .02)
        assert admitted[0][1] - admitted[0][2] < 100
        assert reason and 'budget exhausted' in reason
        assert interrupted.is_set()
        assert not any(thread.name == 'daecore-checkpoint-deadline' for thread in threading.enumerate())
        # Cancellation retains both committed rows, and the owning writer can
        # later finish checkpointing without repairing or reopening the DB.
        assert [tuple(row) for row in maintenance.execute('SELECT id,length(body) FROM accepted ORDER BY id')] == [(1, 5), (2, 65 << 20)]
        assert writer.execute('PRAGMA wal_checkpoint(TRUNCATE)').fetchone()[0] == 0
        assert writer.execute('PRAGMA quick_check').fetchone()[0] == 'ok'
