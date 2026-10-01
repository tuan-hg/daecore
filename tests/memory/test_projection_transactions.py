"""A failed worker commit must not keep a lock or acknowledge durable work."""
from contextlib import closing

import pytest

from daecore.memory.canonical.backend import SqlcipherBackend
from daecore.storage.database.encrypted import open_encrypted_db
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


@pytest.mark.parametrize('operation', ['failure', 'acknowledge', 'classification'])
@pytest.mark.parametrize('rollback_fails', [False, True])
def test_worker_commit_failure_releases_transaction_and_keeps_work(
    tmp_path, operation, rollback_fails,
):
    with closing(SqlcipherBackend(tmp_path, b'q' * 32)) as backend:
        record = _record()
        backend.commit_remember(record, _event(record))
        connection = backend._connection()
        if operation == 'classification':
            connection.execute(
                "UPDATE projection_outbox SET op='classify', incarnation_id=?, content_revision=?",
                (record.incarnation_id, record.correction_revision_identity),
            )
        connection.execute('UPDATE projection_outbox SET attempts=4')
        connection.commit()
        (original,) = backend.pending_projection()
        faulty = _CommitFault(connection, rollback_fails=rollback_fails)
        backend._conn = faulty
        with pytest.raises(OSError, match='commit interrupted') as raised:
            if operation == 'failure':
                backend.record_projection_failure(original.seq, 'failed projection')
            elif operation == 'acknowledge':
                backend.complete_projection(original.seq)
            else:
                backend.commit_classification(original.seq, record, [])
        assert raised.value is faulty.error
        assert faulty.closed if rollback_fails else not connection.in_transaction
        if rollback_fails:
            assert any('rollback unavailable' in note for note in raised.value.__notes__)
        else:
            backend._conn = connection  # Stop injecting commit faults.

        with closing(open_encrypted_db(backend.store_path, b'q' * 32)) as independent:
            independent.execute('PRAGMA busy_timeout=0')
            independent.execute('BEGIN IMMEDIATE')
            row = independent.execute('SELECT seq, attempts FROM projection_outbox').fetchone()
            assert tuple(row) == (original.seq, 4)
            independent.rollback()
        assert backend.pending_projection() == [original]
        backend.complete_projection(original.seq)
        assert backend.pending_projection() == []


def test_drainer_does_not_go_idle_on_an_uncommitted_fifth_attempt(tmp_path, capsys):
    from daecore.memory.projection_outbox import OutboxDrainer

    with closing(SqlcipherBackend(tmp_path, b'q' * 32)) as foreground:
        record = _record()
        foreground.commit_remember(record, _event(record))
        with closing(foreground.projection_worker_backend()) as worker:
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
