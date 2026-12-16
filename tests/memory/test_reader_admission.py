from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, closing
from threading import Barrier, Event

import pytest

from daecore import sqlite_identity
from daecore.memory.canonical.database import CanonicalDatabase
from daecore.memory.canonical.store_schema import EncryptedSchemaMismatchError
from daecore.storage.database import ReadPool, open_encrypted_db
from tests._helpers.records import make_created_event, make_record

pytestmark = pytest.mark.usefixtures('canonical_store_authority')
KEY = b'a' * 32


@pytest.fixture
def store(tmp_path):
    with closing(CanonicalDatabase(tmp_path, KEY)) as writer:
        record = make_record('admission fixture')
        writer.commit_remember(record, make_created_event(record.id))
    with closing(CanonicalDatabase(tmp_path, KEY, mode='recovery-ro')) as database:
        yield database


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
    with closing(CanonicalDatabase(store.memory_dir, KEY)) as writer:
        assert writer.has_records()
        with ExitStack() as stack:
            readers = [stack.enter_context(writer.query_snapshot()) for _ in range(8)]
            assert all(reader.has_records() for reader in readers)
            assert writer.health_counts()['current_memories'] == 1
        assert len(integrity_checks) == 1


def test_a_worker_shares_its_owners_proof_even_after_the_owner_closes(store, integrity_checks):
    with closing(CanonicalDatabase(store.memory_dir, KEY)) as owner, closing(owner.projection_worker_database()) as worker:
        assert worker.has_records() and len(integrity_checks) == 1
        owner.close()
        worker.close()
        assert owner.has_records() and len(integrity_checks) == 2


def test_a_worker_proves_a_replaced_file_itself(store, integrity_checks, tmp_path):
    from daecore.sqlite_identity import DatabaseIntegrityError

    with closing(CanonicalDatabase(store.memory_dir, KEY)) as owner, closing(owner.projection_worker_database()) as worker:
        proof = worker._admission
        owner.close()
        with closing(CanonicalDatabase(tmp_path / 'replacement', KEY)) as writer:
            connection = writer._connection()
            connection.execute('PRAGMA ignore_check_constraints=ON')
            connection.execute("INSERT INTO projection_outbox(record_id,op,enqueued_at) VALUES ('untyped','upsert','t')")
            connection.commit()
        (tmp_path / 'replacement' / 'store.enc').replace(store.store_path)
        assert worker._admission is proof
        with pytest.raises(DatabaseIntegrityError, match='CHECK constraint failed'):
            worker.has_records()


def test_publication_checks_share_admission_but_read_each_committed_floor(store, integrity_checks):
    from daecore.memory.canonical.erasure_ledger import ERASURE_GENERATION_FLOOR_META_KEY

    assert store.health_counts()['current_memories'] == 1
    assert len(integrity_checks) == 1
    for generation in (0, 1, 2):
        with closing(open_encrypted_db(store.store_path, KEY)) as writer:
            writer.execute('INSERT OR REPLACE INTO daecore_meta(key,value) VALUES (?,?)',
                           (ERASURE_GENERATION_FLOOR_META_KEY, str(generation)))
            writer.commit()
        assert store.publication_generation_floor() == generation
        assert len(integrity_checks) == 1
    store.close()
    assert store.publication_generation_floor() == 2
    assert len(integrity_checks) == 2


@pytest.mark.parametrize('corrupt', [False, True])
def test_publication_rechecks_replaced_file_without_retaining_a_handle(store, integrity_checks, tmp_path, corrupt):
    from daecore.memory.canonical.erasure_ledger import ERASURE_GENERATION_FLOOR_META_KEY
    from daecore.sqlite_identity import DatabaseIntegrityError

    assert store.publication_generation_floor() == 0
    replacement = tmp_path / 'replacement'
    with closing(CanonicalDatabase(replacement, KEY)) as writer:
        record = make_record('replacement population')
        writer.commit_remember(record, make_created_event(record.id))
        connection = writer._connection()
        connection.execute('INSERT OR REPLACE INTO daecore_meta(key,value) VALUES (?,?)',
                           (ERASURE_GENERATION_FLOOR_META_KEY, '1'))
        if corrupt:
            connection.execute('PRAGMA ignore_check_constraints=ON')
            connection.execute("INSERT INTO projection_outbox(record_id,op,enqueued_at) VALUES ('untyped','upsert','t')")
        connection.commit()
    checks_before = len(integrity_checks)
    # Replacement succeeds even on Windows: publication kept no old handle.
    (replacement / 'store.enc').replace(store.store_path)
    if corrupt:
        with pytest.raises(DatabaseIntegrityError, match='CHECK constraint failed'):
            store.publication_generation_floor()
    else:
        assert store.publication_generation_floor() == 1
    assert len(integrity_checks) == checks_before + 1


@pytest.mark.parametrize('stamp', ['encrypted_schema_version', 'memory_schema_version'])
def test_publication_refuses_a_changed_schema_stamp(store, stamp):
    assert store.publication_generation_floor() == 0
    with closing(open_encrypted_db(store.store_path, KEY)) as writer:
        writer.execute("UPDATE daecore_meta SET value='0' WHERE key=?", (stamp,))
        writer.commit()
    with pytest.raises(EncryptedSchemaMismatchError, match='schema version mismatch'):
        store.publication_generation_floor()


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


def test_metadata_deadline_includes_waiting_for_another_integrity_check(store, monkeypatch):
    entered, release = Event(), Event()
    original = sqlite_identity.require_database_integrity

    def slow_first_check(connection):
        if not entered.is_set():
            entered.set()
            assert release.wait(3)
        original(connection)

    monkeypatch.setattr(sqlite_identity, 'require_database_integrity', slow_first_check)

    def count(timeout):
        with store.metadata_snapshot(timeout_seconds=timeout) as connection:
            return connection.execute('SELECT COUNT(*) FROM records').fetchone()[0]

    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(count, 2.0)
        assert entered.wait(3)
        second = pool.submit(count, .05)
        try:
            # Future.result's own timeout has no message and must not count as
            # the database observer honoring its much shorter deadline.
            with pytest.raises(TimeoutError, match='canonical admission deadline'):
                second.result(timeout=.5)
            assert second.done() and not first.done()
        finally:
            release.set()
        assert first.result(timeout=3) == 1
    assert count(.5) == 1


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
    with closing(CanonicalDatabase(replacement, KEY)) as writer:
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
