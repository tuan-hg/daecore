"""A store its last planned stop left checked and unchanged is read at once; every write waits for a new check."""
from __future__ import annotations

import json
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, nullcontext
from datetime import UTC, datetime

import pytest

from daecore import read_posture, sqlite_identity
from daecore.memory.canonical import record_holds
from daecore.memory.canonical.database import CanonicalDatabase
from daecore.memory.canonical.errors import MemoryStoreLockTimeout
from daecore.memory.canonical.store_schema import EncryptedSchemaMismatchError
from daecore.memory.projection_outbox import OutboxDrainer
from daecore.memory.store import MemoryStore
from daecore.request_deadline import REPLY_RESERVE, RequestDeadline, bind_deadline
from daecore.sqlite_identity import DatabaseIntegrityError
from daecore.storage.database import open_encrypted_db
from daecore.storage.index.generations.lease import generation_lease
from tests._helpers.memory_store import store_config

pytestmark = pytest.mark.usefixtures('canonical_store_authority')
RECORD = '.store.stopped.json'


class HeldCheck:
    """The whole-store row check, held where it begins until the test lets it go on."""

    def __init__(self, verify):
        self.began, self.release, self.runs = threading.Event(), threading.Event(), 0
        self._verify = verify

    def __call__(self, connection):
        self.runs += 1
        self.began.set()
        assert self.release.wait(30)
        self._verify(connection)


@pytest.fixture
def check(monkeypatch):
    held = HeldCheck(sqlite_identity.require_database_integrity)
    monkeypatch.setattr(sqlite_identity, 'require_database_integrity', held)
    yield held
    held.release.set()


@pytest.fixture
def stopped(tmp_path):
    """A store with one memory, as a planned stop leaves it."""
    config = store_config(tmp_path)
    with closing(MemoryStore(config)) as store:
        store.remember('The parser owns escapes.')
    store.record_planned_stop()
    return store


@pytest.fixture
def reopened(stopped, check):
    with closing(MemoryStore(stopped.authority_config, create=False, after_planned_stop=True)) as store:
        yield store


@pytest.fixture
def pool(check):
    with ThreadPoolExecutor(max_workers=4) as workers:
        yield workers
        check.release.set()  # A failed test must not leave a worker waiting for it.


def _record_path(store):
    return store.database.store_path.with_name(RECORD)


def _reads_before_its_check(store):
    """Whether a service starting now serves reads before it has checked the rows itself."""
    with closing(MemoryStore(store.authority_config, create=False, after_planned_stop=True)) as started:
        assert _contents(started) == ['The parser owns escapes.']
        return started.check_owed


def _contents(store):
    return sorted(record.content for record in store.list_records())


def _damage(store):
    """One row that breaks its table's own rule, which only the whole-store check sees."""
    with closing(open_encrypted_db(store.database.store_path, store.database._key, durability='full')) as conn:
        conn.execute('PRAGMA ignore_check_constraints=ON')
        conn.execute("INSERT INTO projection_outbox(record_id,op,enqueued_at) VALUES ('untyped','upsert','t')")
        conn.commit()


def test_reads_answer_while_a_save_waits_for_the_rows_to_be_checked(reopened, check, pool):
    assert reopened.check_owed and check.runs == 0
    finishing = pool.submit(reopened.finish_check)
    assert check.began.wait(10)
    saving = pool.submit(_remember, reopened, 'Saved while the store was being checked.')

    assert _contents(reopened) == ['The parser owns escapes.']
    with reopened.database.query_snapshot() as reader:
        assert reader.has_records()
    assert reopened.database.health_counts()['current_memories'] == 1
    assert not saving.done() and reopened.check_owed

    check.release.set()
    finishing.result(10)
    saving.result(10)
    assert not reopened.check_owed and check.runs == 1
    assert _contents(reopened) == ['Saved while the store was being checked.', 'The parser owns escapes.']


def _write(operation, *arguments):
    """A write as another thread makes it, under its own authority."""
    from daecore.operations.contract import Initiator
    from daecore.operations.registry import INTERNAL_OPERATION_TYPES
    from daecore.operations.runtime import operation_scope

    with operation_scope(INTERNAL_OPERATION_TYPES['canonical-store-mutation'], initiator=Initiator.INTERNAL):
        return operation(*arguments)


def _remember(store, text):
    return _write(store.remember, text)


def test_a_save_runs_the_check_itself_when_nothing_else_has_begun_it(reopened, check):
    check.release.set()
    _remember(reopened, 'Saved first of all.')
    assert check.runs == 1 and not reopened.check_owed


def test_a_save_in_a_tool_call_gives_up_unapplied_when_its_time_ends(reopened, check, pool):
    finishing = pool.submit(reopened.finish_check)
    assert check.began.wait(10)
    with (bind_deadline(RequestDeadline(time.perf_counter(), REPLY_RESERVE + .2)),
          pytest.raises(MemoryStoreLockTimeout, match='still being checked')):
        _remember(reopened, 'This save ran out of time.')
    check.release.set()
    finishing.result(10)
    assert _contents(reopened) == ['The parser owns escapes.']


def test_sqlite_refuses_a_write_that_did_not_wait(reopened, check):
    connection = reopened.database._connection()
    with pytest.raises(Exception, match='readonly'):
        connection.execute("INSERT INTO runtime_state(key,value) VALUES ('ungated','1')")
    connection.rollback()
    check.release.set()
    reopened.finish_check()
    assert reopened.database._connection() is connection
    connection.execute("INSERT INTO runtime_state(key,value) VALUES ('gated','1')")
    connection.rollback()


def test_workers_read_at_once_and_wait_for_the_same_check(reopened, check, pool):
    with closing(reopened.database.projection_worker_database()) as worker:
        finishing = pool.submit(reopened.finish_check)
        assert check.began.wait(10)
        assert worker.has_records() and worker.check_owed
        check.release.set()
        finishing.result(10)
        worker.finish_check()
        assert check.runs == 1 and not worker.check_owed


def test_a_workers_own_write_waits_for_the_check(reopened, check, pool):
    """The search projector records its progress without the store lock, so its database waits by itself."""
    with closing(reopened.database.projection_worker_database()) as worker:
        [item] = worker.pending_projection(limit=1)
        finishing = pool.submit(reopened.finish_check)
        assert check.began.wait(10)
        completing = pool.submit(_write, worker.complete_projection, item.seq)
        time.sleep(.1)
        assert not completing.done() and worker.pending_projection(limit=1) == [item]
        check.release.set()
        finishing.result(10)
        completing.result(10)
        assert worker.pending_projection(limit=1) == []


def _index_is_free(path):
    with generation_lease(path):
        return True


def test_a_recalls_record_waits_without_holding_the_index(reopened, check, pool, tmp_path):
    """Whoever finds the index lease held gives up at once, so a waiting record must not keep it."""
    from daecore.server.recall_returns import record_against_current_corpus, returned_links
    from tests._helpers.evidence_ids import corp_ref
    from tests._helpers.serving_index import create_index

    path = tmp_path / 'index.db'
    create_index(path)
    [record] = reopened.list_records()
    links = list(returned_links({'items': [
        {'memory_id': record.id, 'kind': 'owned_memory', 'rank': 1, 'selection_confident': True,
         'incarnation_id': record.incarnation_id, 'revision_identity': record.correction_revision_identity},
        {'memory_id': corp_ref('1'), 'kind': 'source_projection', 'rank': 2}]}))
    occurrence = {'schema_version': 1, 'occurrence_id': 'occ_first', 'created_at': '2026-12-16T12:00:00Z'}
    finishing = pool.submit(reopened.finish_check)
    assert check.began.wait(10)
    recording = pool.submit(_write, lambda: record_against_current_corpus(
        store=reopened, index_path=path, response_id='resp_first', occurrence=occurrence, links=links,
        now=datetime(2026, 12, 16, 12, tzinfo=UTC)))
    time.sleep(.2)
    assert not recording.done() and _index_is_free(path)
    check.release.set()
    finishing.result(10)
    assert recording.result(10)['counted'] == [record.id]


def test_a_queued_search_update_waits_without_holding_the_index(reopened, check, pool, tmp_path):
    path = tmp_path / 'index.db'
    waited = []

    def project(_record):
        waited.append(check.release.is_set())
        assert _index_is_free(path)

    with closing(reopened.database.projection_worker_database()) as worker:
        drainer = OutboxDrainer(worker, project=project, remove=lambda _id: None)
        finishing = pool.submit(reopened.finish_check)
        assert check.began.wait(10)
        draining = pool.submit(drainer._drain_if_pending)
        time.sleep(.2)
        assert not draining.done() and waited == []
        check.release.set()
        finishing.result(10)
        assert draining.result(10) == 1 and waited == [True]


def test_a_worker_that_closes_leaves_the_check_its_owner_still_owes(reopened, check):
    reopened.database.projection_worker_database().close()
    check.release.set()
    reopened.finish_check()
    assert not reopened.check_owed


def test_open_time_upkeep_runs_once_the_rows_are_checked(reopened, check, monkeypatch):
    from daecore.memory.canonical import connections

    upkeep = []
    monkeypatch.setattr(connections, 'converge_reference_index', lambda conn: upkeep.append(check.runs))
    reopened.list_records()
    assert upkeep == []
    check.release.set()
    reopened.finish_check()
    reopened.list_records()
    reopened.list_records()
    assert upkeep == [1]


def test_rows_that_fail_their_check_stop_every_later_read_and_save(stopped, check):
    """The proof the last stop left is not used again once this process has seen the rows fail."""
    _damage(stopped)
    stopped.record_planned_stop()
    check.release.set()
    with pytest.raises(DatabaseIntegrityError, match='projection_outbox'):
        MemoryStore(stopped.authority_config, create=False)
    with closing(MemoryStore(stopped.authority_config, create=False, after_planned_stop=True)) as store:
        assert _contents(store) == ['The parser owns escapes.']
        with pytest.raises(DatabaseIntegrityError, match='projection_outbox'):
            store.finish_check()
        database = store.database
        for read in (store.list_records, database.health_counts, database.has_records, database.erasure_generation_floor):
            with pytest.raises(DatabaseIntegrityError):
                read()
        with pytest.raises(DatabaseIntegrityError), store.database.query_snapshot():
            pass
        # A tool that only reads skips the upkeep that would otherwise meet the damage first.
        with read_posture.observation_read(True), pytest.raises(DatabaseIntegrityError):
            database.erasure_generation_floor()
        with pytest.raises(DatabaseIntegrityError):
            store.remember('Nothing is saved to a damaged store.')


def test_a_store_whose_structure_changed_is_refused_before_any_read(stopped, check):
    with closing(open_encrypted_db(stopped.database.store_path, stopped.database._key, durability='full')) as conn:
        conn.execute('CREATE TABLE another(value)')
        conn.commit()
    stopped.record_planned_stop()
    with pytest.raises(EncryptedSchemaMismatchError):
        MemoryStore(stopped.authority_config, create=False, after_planned_stop=True)
    assert check.runs == 0


def test_a_file_put_in_place_after_the_record_was_read_is_checked_first(stopped, check):
    check.release.set()
    other_file = (0, 0)
    with closing(CanonicalDatabase(stopped.database.memory_dir, stopped.database._key, stopped=other_file)) as database:
        assert database.has_records() and check.runs == 1 and not database.check_owed


def test_closing_ends_a_running_check_at_once(stopped, monkeypatch, pool):
    began = threading.Event()

    def endless(connection):
        began.set()
        connection.execute(
            'WITH RECURSIVE n(i) AS (SELECT 1 UNION ALL SELECT i+1 FROM n) SELECT count(*) FROM n').fetchone()

    monkeypatch.setattr(sqlite_identity, 'require_database_integrity', endless)
    store = MemoryStore(stopped.authority_config, create=False, after_planned_stop=True)
    finishing = pool.submit(store.finish_check)
    assert began.wait(10)
    store.close()
    with pytest.raises(InterruptedError):
        finishing.result(10)
    assert not store.database.checked


def test_setting_a_damaged_memory_aside_waits_and_ends_with_the_store(stopped, monkeypatch, pool):
    """A worker that meets one writes through a connection of its own, which the store's closing must still end."""
    with closing(open_encrypted_db(stopped.database.store_path, stopped.database._key, durability='full')) as conn:
        [identity] = conn.execute('SELECT id FROM records').fetchone()
        conn.execute("UPDATE records SET payload=json_set(payload, '$.schema_version', 999)")
        conn.commit()
    stopped.record_planned_stop()
    began = threading.Event()

    def endless(connection):
        began.set()
        connection.execute(
            'WITH RECURSIVE n(i) AS (SELECT 1 UNION ALL SELECT i+1 FROM n) SELECT count(*) FROM n').fetchone()

    monkeypatch.setattr(sqlite_identity, 'require_database_integrity', endless)
    with closing(MemoryStore(stopped.authority_config, create=False, after_planned_stop=True)) as store:
        with closing(store.database.projection_worker_database()) as worker:
            reading = pool.submit(worker.get_record, identity)
            assert began.wait(10) and not reading.done()
            store.abandon_check()
            with pytest.raises(InterruptedError):
                reading.result(10)


def test_a_check_not_yet_begun_is_refused_once_the_store_is_closing(reopened, check):
    reopened.abandon_check()
    with pytest.raises(InterruptedError):
        _remember(reopened, 'Too late.')
    assert check.runs == 0 and reopened.check_owed


def test_a_caller_that_runs_out_of_time_does_not_waste_the_check_it_made(reopened, check, monkeypatch):
    """The rows were read through to the end, so the next caller need not read them again."""
    late, clock, verify = [0], time.monotonic, sqlite_identity.require_database_integrity

    def slow(connection):
        late[0] = 3600
        verify(connection)

    monkeypatch.setattr(time, 'monotonic', lambda: clock() + late[0])
    monkeypatch.setattr(sqlite_identity, 'require_database_integrity', slow)
    check.release.set()
    with pytest.raises(TimeoutError):
        reopened.database.finish_check(timeout_seconds=600)
    assert reopened.database.checked and not reopened.check_owed


# The record itself


def test_the_record_is_spent_by_the_start_that_reads_it(stopped, check):
    path = _record_path(stopped)
    assert path.exists()
    with closing(MemoryStore(stopped.authority_config, create=False, after_planned_stop=True)) as first:
        assert first.check_owed and not path.exists()
    check.release.set()
    with closing(MemoryStore(stopped.authority_config, create=False, after_planned_stop=True)) as second:
        assert not second.check_owed and check.runs == 1


def test_only_a_starting_service_uses_the_record(stopped, check):
    check.release.set()
    with closing(MemoryStore(stopped.authority_config, create=False)) as other:
        assert not other.check_owed and check.runs == 1
    assert _record_path(stopped).exists()


def _touch(path):
    info = path.stat()
    os.utime(path, ns=(info.st_atime_ns, info.st_mtime_ns + 1_000_000))


def _replace(path):
    info, copy = path.stat(), path.with_name('copy')
    copy.write_bytes(path.read_bytes())
    os.utime(copy, ns=(info.st_atime_ns, info.st_mtime_ns))
    copy.replace(path)


def _lengthen(path):
    info = path.stat()
    with path.open('ab') as file:
        file.write(b'\0')
    os.utime(path, ns=(info.st_atime_ns, info.st_mtime_ns))


def _leave_a_write_log(path):
    path.with_name(path.name + '-wal').write_bytes(b'frames')


@pytest.mark.parametrize('change', [_touch, _replace, _lengthen, _leave_a_write_log])
def test_a_store_changed_since_it_stopped_is_checked_first(stopped, check, change):
    check.release.set()
    record = _record_path(stopped)
    saved = record.read_bytes()
    assert _reads_before_its_check(stopped)
    record.write_bytes(saved)
    change(stopped.database.store_path)
    assert not _reads_before_its_check(stopped)
    assert not record.exists()


@pytest.mark.parametrize('payload', [b'', b'{', b'[]', b'{}', b'{"bytes": 1}', b'x' * 2000])
def test_a_record_that_does_not_describe_the_store_is_not_used(stopped, payload):
    _record_path(stopped).write_bytes(payload)
    assert not _reads_before_its_check(stopped)


def test_a_record_that_cannot_be_deleted_is_not_used(stopped, monkeypatch):
    """It would otherwise vouch for the store again after a crash."""
    def refused(_path, **_kwargs):
        raise PermissionError('in use')

    with monkeypatch.context() as fault:
        fault.setattr(type(_record_path(stopped)), 'unlink', refused)
        assert not _reads_before_its_check(stopped)


def test_no_record_is_left_while_a_write_log_holds_changes(stopped):
    path, record = stopped.database.store_path, _record_path(stopped)
    record.unlink()
    _leave_a_write_log(path)
    stopped.record_planned_stop()
    assert not record.exists()


def test_the_write_log_is_emptied_beside_an_open_connection_but_not_beside_a_read(tmp_path):
    config = store_config(tmp_path)
    with closing(MemoryStore(config)) as store, closing(MemoryStore(config)) as other:
        store.remember('The parser owns escapes.')
        with other.database.query_snapshot() as reader:
            assert reader.has_records() and not store.empty_write_log()
        rows = store.database._connection().execute('SELECT id FROM records UNION ALL SELECT id FROM records')
        assert rows.fetchone() and not store.empty_write_log()  # A read of its own that has not finished.
        rows.close()
        assert store.empty_write_log()
        store.close()
        store.record_planned_stop()
        assert _record_path(store).exists()


def test_another_version_of_daecore_checks_first(stopped, monkeypatch):
    """Its own open may owe upkeep, such as a newer reference index, that has to come before any read."""
    monkeypatch.setattr(record_holds, 'runtime_identity', lambda: 'another version')
    assert not _reads_before_its_check(stopped)


def test_the_record_names_the_runtime_and_the_file_and_nothing_else(stopped):
    info = stopped.database.store_path.stat()
    assert json.loads(_record_path(stopped).read_bytes()) == {
        'runtime': record_holds.runtime_identity(), 'device': info.st_dev, 'inode': info.st_ino, 'bytes': info.st_size, 'modified_ns': info.st_mtime_ns}


def test_an_erasure_left_unfinished_waits_for_the_check_and_comes_before_any_read(stopped, check, monkeypatch):
    from daecore.memory import forget

    order = []
    check.release.set()
    monkeypatch.setattr(forget, 'erasure_convergence_required', lambda *_args, **_kwargs: True)
    monkeypatch.setattr(forget, 'due_forget_mutation_unit', lambda: nullcontext(True))
    monkeypatch.setattr(forget, 'ensure_erasure_ready', lambda *_args, **_kwargs: order.append(check.runs))
    with closing(MemoryStore(stopped.authority_config, create=False, after_planned_stop=True)) as store:
        assert order == [1] and not store.check_owed
