"""Retry policy for index-version failures in the memory outbox."""
import sqlite3
from contextlib import closing

import pytest

from daecore.storage.database import DB_OPERATIONAL_ERRORS, open_encrypted_db
from daecore.storage.index.errors import SchemaMismatchError
from tests.memory.test_projection_outbox import (  # noqa: F401 -- fixture closes shared helpers
    _close_databases,
    _database,
    _event,
    _record,
)

pytestmark = pytest.mark.ci


@pytest.mark.usefixtures('canonical_store_authority')
@pytest.mark.parametrize('error', [
    sqlite3.OperationalError('table chunks has no column named geometry_version'),
    SchemaMismatchError('index layout is unsupported; rebuild the index'),
])
def test_schema_error_is_saved_without_spending_a_record_retry(
    tmp_path, monkeypatch, error,
) -> None:
    from daecore.memory import projection_outbox as outbox

    database = _database(tmp_path)
    record = _record()
    database.commit_remember(record, _event(record))
    now = [100.0]
    monkeypatch.setattr(outbox.time, 'monotonic', lambda: now[0])
    projections = []

    def project(record):
        projections.append(record.id)
        raise error

    drainer = outbox.OutboxDrainer(
        database,
        project=project,
        remove=lambda _record_id: None,

    )

    assert drainer.drain_once() == 0
    (pending,) = database.pending_projection()
    assert pending.attempts == 0
    assert pending.last_error == str(error)

    # The background poll stays outside an operation scope while throttled.
    monkeypatch.setattr(
        'daecore.daemon.quiescence.background_mutation_unit',
        lambda _name: pytest.fail('throttled poll entered an operation scope'),
    )
    assert drainer._drain_if_pending() == 0

    # A direct drain cannot hammer the same broken index either.
    assert drainer.drain_once() == 0
    assert projections == [pending.record_id]

    now[0] += outbox._DATABASE_RETRY_SECONDS
    assert drainer.drain_once() == 0
    assert projections == [pending.record_id, pending.record_id]
    (retried,) = database.pending_projection()
    assert retried.attempts == 0
    assert retried.last_error == pending.last_error


@pytest.mark.usefixtures('canonical_store_authority')
def test_a_store_lock_fault_keeps_the_record_budget_and_waits(tmp_path, monkeypatch) -> None:
    import errno

    from daecore.memory import projection_outbox as outbox
    from daecore.memory.canonical.errors import MemoryStoreLockError

    database = _database(tmp_path)
    record = _record()
    database.commit_remember(record, _event(record))
    now = [100.0]
    monkeypatch.setattr(outbox.time, 'monotonic', lambda: now[0])
    projections = []

    def project(record):
        projections.append(record.id)
        raise MemoryStoreLockError(errno.EIO, 'the memory store lock failed')

    drainer = outbox.OutboxDrainer(database, project=project, remove=lambda _record_id: None)

    assert drainer.drain_once() == 0
    (pending,) = database.pending_projection()
    assert pending.attempts == 0 and 'the memory store lock failed' in pending.last_error
    assert drainer.drain_once() == 0
    assert projections == [pending.record_id]

    now[0] += outbox._DATABASE_RETRY_SECONDS
    assert drainer.drain_once() == 0
    assert projections == [pending.record_id, pending.record_id]
    assert database.pending_projection()[0].attempts == 0


@pytest.mark.usefixtures('canonical_store_authority')
def test_schema_retry_succeeds_after_the_index_is_rebuilt(
    tmp_path, monkeypatch,
) -> None:
    from daecore.memory import projection_outbox as outbox

    database = _database(tmp_path)
    record = _record()
    database.commit_remember(record, _event(record))
    now = [200.0]
    monkeypatch.setattr(outbox.time, 'monotonic', lambda: now[0])
    stale = [True]

    def project(_record):
        if stale[0]:
            raise sqlite3.OperationalError('no such column: chunks.memory_id')

    drainer = outbox.OutboxDrainer(
        database,
        project=project,
        remove=lambda _record_id: None,

    )

    assert drainer.drain_once() == 0
    stale[0] = False
    assert drainer.drain_once() == 0

    now[0] += outbox._DATABASE_RETRY_SECONDS
    assert drainer.drain_once() == 1
    assert database.pending_projection() == []


@pytest.mark.usefixtures('canonical_store_authority')
def test_record_error_that_quotes_schema_text_still_spends_a_retry(tmp_path) -> None:
    from daecore.memory.canonical.errors import MAX_PROJECTION_ATTEMPTS
    from daecore.memory.projection_outbox import OutboxDrainer

    database = _database(tmp_path)
    record = _record()
    database.commit_remember(record, _event(record))
    drainer = OutboxDrainer(
        database,
        project=lambda _record: (_ for _ in ()).throw(
            RuntimeError(
                "cannot serialize record body: 'no such table: users'"
            )
        ),
        remove=lambda _record_id: None,

    )

    for _ in range(MAX_PROJECTION_ATTEMPTS + 1):
        assert drainer.drain_once() == 0
    (pending,) = database.pending_projection()
    assert pending.attempts == MAX_PROJECTION_ATTEMPTS
    assert 'cannot serialize record body' in str(pending.last_error)


@pytest.mark.usefixtures('canonical_store_authority')
@pytest.mark.parametrize('blocker', ['busy', 'locked'])
def test_native_contention_retries_after_release_without_aging_record(
    tmp_path, monkeypatch, blocker,
):
    from daecore.memory import projection_outbox as outbox
    from daecore.memory.canonical.errors import MAX_PROJECTION_ATTEMPTS

    database = _database(tmp_path)
    record = _record()
    database.commit_remember(record, _event(record))
    now = [100.0]
    monkeypatch.setattr(outbox.time, 'monotonic', lambda: now[0])
    path = tmp_path / 'contended.enc'
    with closing(open_encrypted_db(path, b'p' * 32)) as index:
        index.execute('CREATE TABLE pending(value)')
        index.executemany('INSERT INTO pending VALUES (?)', [(1,), (2,)])
        index.commit()
        index.execute('PRAGMA busy_timeout=0')
        with closing(open_encrypted_db(path, b'p' * 32)) as writer:
            if blocker == 'busy':
                writer.execute('BEGIN IMMEDIATE')
                cursor = None
            else:
                cursor = index.execute('SELECT * FROM pending')

            attempts = []

            def project(_record):
                try:
                    index.execute('DROP TABLE pending')
                    index.commit()
                except DB_OPERATIONAL_ERRORS as error:
                    attempts.append(error.sqlite_errorcode)
                    raise

            drainer = outbox.OutboxDrainer(database, project=project, remove=lambda _id: None)
            for _ in range(MAX_PROJECTION_ATTEMPTS + 1):
                assert drainer.drain_once() == 0
                count = len(attempts)
                assert drainer.drain_once() == 0
                assert len(attempts) == count, 'contention was retried without backoff'
                now[0] += drainer.poll_seconds
            assert attempts == [5 if blocker == 'busy' else 6] * 6
            (pending,) = database.pending_projection()
            assert pending.attempts == 0 and 'locked' in pending.last_error
            if cursor is not None:
                cursor.close()
            writer.rollback()
            assert drainer.drain_once() == 1
            assert not database.pending_projection()
