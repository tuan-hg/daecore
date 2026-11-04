"""A failed worker commit must not keep a lock or acknowledge durable work."""
from contextlib import closing

import pytest

from daecore.memory.canonical.database import CanonicalDatabase
from daecore.storage.database import open_encrypted_db
from tests.memory.test_projection_outbox import _event, _record

pytestmark = [pytest.mark.usefixtures('canonical_store_authority'), pytest.mark.ci]


class _CommitFault:
    def __init__(self, connection, *, rollback_fails):
        self.connection = connection
        self.rollback_fails = rollback_fails
        self.error = OSError('commit interrupted before publication')
        self.closed = False

    def __getattr__(self, name):
        return getattr(self.connection, name)

    def commit(self):
        raise self.error

    def rollback(self):
        if self.rollback_fails:
            raise OSError('rollback unavailable')
        self.connection.rollback()

    def close(self):
        self.closed = True
        self.connection.close()


@pytest.mark.parametrize('operation', ['failure', 'acknowledge'])
@pytest.mark.parametrize('rollback_fails', [False, True])
def test_worker_commit_failure_releases_transaction_and_keeps_work(
    tmp_path, operation, rollback_fails,
):
    with closing(CanonicalDatabase(tmp_path, b'q' * 32)) as database:
        record = _record()
        database.commit_remember(record, _event(record))
        connection = database._connection()
        connection.execute('UPDATE projection_outbox SET attempts=4')
        connection.commit()
        (original,) = database.pending_projection()
        faulty = _CommitFault(connection, rollback_fails=rollback_fails)
        database._conn = faulty
        with pytest.raises(OSError, match='commit interrupted') as raised:
            if operation == 'failure':
                database.record_projection_failure(original.seq, 'failed projection')
            else:
                database.complete_projection(original.seq)
        assert raised.value is faulty.error
        assert faulty.closed if rollback_fails else not connection.in_transaction
        if rollback_fails:
            assert any('rollback unavailable' in note for note in raised.value.__notes__)
        else:
            database._conn = connection  # Stop injecting commit faults.

        with closing(open_encrypted_db(database.store_path, b'q' * 32)) as independent:
            independent.execute('PRAGMA busy_timeout=0')
            independent.execute('BEGIN IMMEDIATE')
            row = independent.execute('SELECT seq, attempts FROM projection_outbox').fetchone()
            assert tuple(row) == (original.seq, 4)
            independent.rollback()
        assert database.pending_projection() == [original]
        database.complete_projection(original.seq)
        assert database.pending_projection() == []


def test_drainer_does_not_go_idle_on_an_uncommitted_fifth_attempt(tmp_path, capsys):
    from daecore.memory.projection_outbox import OutboxDrainer

    with closing(CanonicalDatabase(tmp_path, b'q' * 32)) as foreground:
        record = _record()
        foreground.commit_remember(record, _event(record))
        with closing(foreground.projection_worker_database()) as worker:
            connection = worker._connection()
            connection.execute('UPDATE projection_outbox SET attempts=4')
            connection.commit()
            worker._conn = _CommitFault(connection, rollback_fails=False)

            def failed_projection(_record):
                raise ValueError('record cannot be projected')

            drainer = OutboxDrainer(worker, project=failed_projection, remove=lambda _id: None)
            assert drainer.drain_once() == 0
            assert 'commit interrupted' in capsys.readouterr().err
            assert drainer._has_pending_work()
            assert worker.pending_projection() == foreground.pending_projection()
            assert foreground.pending_projection()[0].attempts == 4
            foreground._connection().execute('BEGIN IMMEDIATE')
            foreground._connection().rollback()
            worker._conn = connection
            drainer.project = lambda _record: None
            assert drainer.drain_once() == 1
            assert not foreground.pending_projection()
