from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, closing
from threading import Barrier

import pytest

from daecore import sqlite_identity
from daecore.memory.canonical.backend import SqlcipherBackend
from daecore.memory.canonical.store_schema import EncryptedSchemaMismatchError
from daecore.storage.database.encrypted import open_encrypted_db
from daecore.storage.database.read_pool import ReadPool
from tests._helpers.records import make_created_event, make_record

pytestmark = [pytest.mark.usefixtures('canonical_store_authority'), pytest.mark.ci]
KEY = b'a' * 32


@pytest.fixture
def store(tmp_path):
    with closing(SqlcipherBackend(tmp_path, KEY)) as writer:
        record = make_record('admission fixture')
        writer.commit_remember(record, make_created_event(record.id))
    with closing(SqlcipherBackend(tmp_path, KEY, mode='recovery-ro')) as backend:
        yield backend


@pytest.fixture
def integrity_checks(monkeypatch):
    checks = []
    verify = sqlite_identity.require_database_integrity

    def observed(connection):
        checks.append(connection)
        verify(connection)

    monkeypatch.setattr(sqlite_identity, 'require_database_integrity', observed)
    return checks


def test_cold_readers_share_admission_and_close_invalidates_it(store, integrity_checks):
    for _ in range(2):
        with ExitStack() as stack:
            readers = [stack.enter_context(store.query_snapshot()) for _ in range(8)]
            assert all(reader.has_records() for reader in readers)
            assert store.health_counts()['current_memories'] == 1
        assert len(integrity_checks) == 1
    store.close()
    assert store.health_counts()['current_memories'] == 1
    assert len(integrity_checks) == 2


def test_writer_preflight_and_readers_share_one_integrity_admission(store, integrity_checks):
    with closing(SqlcipherBackend(store.memory_dir, KEY)) as writer:
        assert writer.has_records()
        with ExitStack() as stack:
            readers = [stack.enter_context(writer.query_snapshot()) for _ in range(8)]
            assert all(reader.has_records() for reader in readers)
            assert writer.health_counts()['current_memories'] == 1
        assert len(integrity_checks) == 1


def test_schema_change_rechecks_even_a_reused_reader(store, integrity_checks):
    assert store.health_counts()['current_memories'] == 1
    assert len(integrity_checks) == 1
    with closing(open_encrypted_db(store.store_path, KEY)) as writer:
        writer.execute('ANALYZE')
        writer.commit()
    assert store.health_counts()['current_memories'] == 1
    assert len(integrity_checks) == 2
    with store.query_snapshot() as reader:
        assert reader.has_records()
    assert len(integrity_checks) == 2


@pytest.mark.parametrize('stamp', ['encrypted_schema_version', 'memory_schema_version'])
@pytest.mark.parametrize('missing', [False, True])
def test_changed_schema_stamp_cannot_reuse_admission(store, stamp, missing):
    assert store.health_counts()['current_memories'] == 1
    with closing(open_encrypted_db(store.store_path, KEY)) as writer:
        if missing:
            writer.execute('DELETE FROM daecore_meta WHERE key=?', (stamp,))
        else:
            writer.execute("UPDATE daecore_meta SET value='0' WHERE key=?", (stamp,))
        writer.commit()
    with pytest.raises(EncryptedSchemaMismatchError, match='schema version mismatch'):
        store.health_counts()


def test_concurrent_first_readers_do_not_duplicate_verification(store, integrity_checks):
    ready = Barrier(9)

    def read():
        with store.query_snapshot() as reader:
            ready.wait(timeout=5)
            return reader.has_records()

    with ThreadPoolExecutor(max_workers=8) as executor:
        futures = [executor.submit(read) for _ in range(8)]
        ready.wait(timeout=5)
        assert store.health_counts()['current_memories'] == 1
        assert all(future.result(timeout=5) for future in futures)
    assert len(integrity_checks) == 1


@pytest.mark.parametrize('corrupt', [False, True])
def test_replacing_file_cannot_reuse_its_predecessors_proof(store, integrity_checks, tmp_path, corrupt):
    from daecore.sqlite_identity import DatabaseIntegrityError

    with store.query_snapshot() as reader:
        assert reader.has_records()
    # Close physical handles for Windows replacement, but deliberately retain
    # the admission owner: the file identity itself must invalidate the proof.
    store._query_readers.close()
    store._query_readers = ReadPool(store._open_query_reader)
    replacement = tmp_path / 'replacement'
    with closing(SqlcipherBackend(replacement, KEY)) as writer:
        record = make_record('a different canonical population')
        writer.commit_remember(record, make_created_event(record.id))
        if corrupt:
            writer._connection().execute('PRAGMA ignore_check_constraints=ON')
            writer._connection().execute(
                "INSERT INTO projection_outbox(record_id, op, enqueued_at) VALUES ('untyped','upsert','t')",
            )
            writer._connection().commit()
    checks_before = len(integrity_checks)
    (replacement / 'store.enc').replace(store.store_path)
    if corrupt:
        with pytest.raises(DatabaseIntegrityError, match='CHECK constraint failed'):
            with store.query_snapshot():
                pytest.fail('corrupt replacement was admitted')
    else:
        with store.query_snapshot() as reader:
            assert list(reader.read_records()) == [record.id]
    assert len(integrity_checks) == checks_before + 1
