from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import subprocess
import sys
import threading
from contextlib import closing
from datetime import UTC, datetime
from pathlib import Path

import pytest

from daecore.evidence_identity import EvidenceKind, derive
from daecore.memory.canonical.database import CanonicalDatabase
from daecore.memory.canonical.store_schema import ENCRYPTED_SCHEMA_VERSION
from daecore.memory.records.contracts import (
    MemoryEventType,
    memory_id,
)
from daecore.memory.records.coordinates import Origin
from daecore.memory.records.origin_rights import IMPORTED_SOURCE_UID_KEY
from daecore.memory.records.schema import (
    MemoryEvent,
    MemoryRecord,
)
from tests._helpers.evidence_ids import corp_ref
from tests._helpers.processes import PROCESS_START


def _record(content: str = 'durable body') -> MemoryRecord:
    now = datetime(2026, 7, 15, tzinfo=UTC)
    return MemoryRecord(
        id=memory_id(content),
        content=content,
        created_at=now,
        updated_at=now,
    )


def _event(record: MemoryRecord) -> MemoryEvent:
    return MemoryEvent(
        record_id=record.id,
        event_type=MemoryEventType.CREATED,
        created_at=datetime(2026, 7, 15, tzinfo=UTC),
        reason='created',
    )


def _imported_record(content: str) -> MemoryRecord:
    """One source-owned row whose content may change without changing source."""
    source_uid = 'daecore.test/outbox/native-source'
    now = datetime(2026, 7, 15, tzinfo=UTC)
    return MemoryRecord(
        id=derive(EvidenceKind.IMPORTED, source_uid),
        content=content,
        origin=Origin.IMPORTED,
        origin_subtype='claude',
        metadata={IMPORTED_SOURCE_UID_KEY: source_uid, '_daecore_source_id': 'src_' + '1' * 32},
        created_at=now,
        updated_at=now,
    )


def _database(tmp_path) -> CanonicalDatabase:
    database = CanonicalDatabase(tmp_path / 'memory', b'q' * 32)
    _OPEN_DATABASES.append(database)
    return database


@pytest.mark.usefixtures('canonical_store_authority')
def test_stopping_a_busy_drainer_keeps_its_database_until_the_worker_finishes(tmp_path, monkeypatch):
    from daecore.memory.projection_outbox import OutboxDrainer

    database = _database(tmp_path)
    record = _record()
    database.commit_remember(record, _event(record))
    worker_database = database.projection_worker_database()
    entered, release, closed = threading.Event(), threading.Event(), threading.Event()
    close = worker_database.close

    def observed_close():
        closed.set()
        close()

    def project(_record):
        entered.set()
        assert release.wait(5), 'test did not release the active projection'

    monkeypatch.setattr(worker_database, 'close', observed_close)
    drainer = OutboxDrainer(worker_database, project=project, remove=lambda _id: None, poll_seconds=0.01)
    drainer.start()
    try:
        assert entered.wait(5), 'real projection worker did not start'
        with pytest.raises(TimeoutError, match='still running'):
            drainer.stop(timeout=0)
        assert not closed.is_set()
    finally:
        release.set()
        drainer.stop(timeout=5)
    assert closed.is_set()
    assert database.pending_projection() == []


@pytest.mark.usefixtures('canonical_store_authority')
def test_background_projection_retries_a_transient_store_read_failure(tmp_path, monkeypatch, capsys):
    from daecore.memory.projection_outbox import OutboxDrainer

    database = _database(tmp_path)
    record = _record()
    database.commit_remember(record, _event(record))
    worker_database = database.projection_worker_database()
    pending = worker_database.pending_projection
    calls = 0
    projected = threading.Event()

    def interrupted_read(**kwargs):
        nonlocal calls
        calls += 1
        if calls <= 2:  # Both the cheap probe and the actual batch read fail.
            raise OSError('temporary projection read failure')
        return pending(**kwargs)

    monkeypatch.setattr(worker_database, 'pending_projection', interrupted_read)
    drainer = OutboxDrainer(worker_database, project=lambda _record: projected.set(),
                           remove=lambda _id: None, poll_seconds=0.01)
    drainer.start()
    try:
        assert projected.wait(5), 'a transient store error permanently stopped projection'
    finally:
        drainer.stop(timeout=5)
    assert database.pending_projection() == []
    assert 'temporary projection read failure' in capsys.readouterr().err


_OPEN_DATABASES: list[CanonicalDatabase] = []


@pytest.fixture(autouse=True)
def _close_databases():
    yield
    while _OPEN_DATABASES:
        _OPEN_DATABASES.pop().close()


def _run_abrupt_writer(memory_dir: Path, mode: str) -> subprocess.CompletedProcess[str]:
    repo_root = Path(__file__).resolve().parents[2]
    env = os.environ.copy()
    prior_pythonpath = env.get('PYTHONPATH')
    env['PYTHONPATH'] = os.pathsep.join(
        part
        for part in (str(repo_root / 'src'), str(repo_root), prior_pythonpath)
        if part
    )
    script = r'''
import os
import sys
from datetime import UTC, datetime
from pathlib import Path

from daecore.memory.records.contracts import MemoryEventType, memory_id
from daecore.memory.records.schema import MemoryEvent, MemoryRecord
from daecore.memory.canonical.database import CanonicalDatabase
from daecore.operations.contract import Initiator
from daecore.operations.registry import INTERNAL_OPERATION_TYPES
from daecore.operations.runtime import operation_scope

memory_dir = Path(sys.argv[1])
mode = sys.argv[2]
now = datetime(2026, 7, 15, tzinfo=UTC)
record = MemoryRecord(
    id=memory_id('acknowledged durable body'),
    content='acknowledged durable body',
    created_at=now,
    updated_at=now,
)
database = CanonicalDatabase(memory_dir, b'q' * 32)
if mode == 'commit':
    event = MemoryEvent(
        record_id=record.id,
        event_type=MemoryEventType.CREATED,
        created_at=now,
        reason='created',
    )
    with operation_scope(
        INTERNAL_OPERATION_TYPES['canonical-store-mutation'],
        initiator=Initiator.INTERNAL,
    ):
        database.commit_remember(record, event)
elif mode == 'uncommitted':
    conn = database._connection()
    conn.execute('BEGIN IMMEDIATE')
    from daecore.memory.canonical.store_schema import RECORD_COLUMNS
    from tests._helpers.memory_state import raw_record_values

    conn.execute('INSERT INTO records (' + ','.join(RECORD_COLUMNS) + ') VALUES ('
                 + ','.join('?' for _ in RECORD_COLUMNS) + ')', raw_record_values(record))
    conn.execute("INSERT INTO projection_outbox(record_id, op, enqueued_at, attempts) VALUES (?, 'upsert', ?, 0)",
                 (record.id, record.to_dict()['created_at']))
else:
    raise AssertionError(mode)
print('ACK', flush=True)
os._exit(0)
'''
    return subprocess.run(
        [sys.executable, '-c', PROCESS_START + script, str(memory_dir), mode],
        check=False,
        capture_output=True,
        text=True,
        env=env,
        timeout=30,
    )


def test_current_schema_includes_the_encrypted_outbox(tmp_path) -> None:
    database = _database(tmp_path)
    conn = database._connection()
    tables = {
        row[0]
        for row in conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table'"
        ).fetchall()
    }
    assert 'projection_outbox' in tables
    assert conn.execute(
        "SELECT value FROM daecore_meta WHERE key = 'encrypted_schema_version'"
    ).fetchone()[0] == str(ENCRYPTED_SCHEMA_VERSION)
    record_columns = {
        row['name'] for row in conn.execute('PRAGMA table_info(records)').fetchall()
    }
    assert 'scope' not in record_columns


@pytest.mark.usefixtures('canonical_store_authority')
def test_commit_remember_is_one_record_event_outbox_transaction(tmp_path) -> None:
    database = _database(tmp_path)
    record = _record()

    database.commit_remember(record, _event(record))

    assert database.get_record(record.id).content == record.content
    assert [event.event_type for event in database.list_events()] == [
        MemoryEventType.CREATED,
    ]
    pending = database.pending_projection()
    assert [(item.record_id, item.op) for item in pending] == [
        (record.id, 'upsert'),
    ]
    assert database._connection().execute('PRAGMA synchronous').fetchone()[0] == 2


@pytest.mark.usefixtures('canonical_store_authority')
def test_database_refuses_an_underived_record_before_any_row_commits(tmp_path) -> None:
    from daecore.memory.records.validation import RecordIdentityMismatchError

    database = _database(tmp_path)
    record = _record()
    record.content = 'different content under the original identity'

    with pytest.raises(RecordIdentityMismatchError, match='must derive'):
        database.commit_remember(record, _event(record))

    conn = database._connection()
    assert conn.execute('SELECT COUNT(*) FROM records').fetchone()[0] == 0
    assert conn.execute('SELECT COUNT(*) FROM events').fetchone()[0] == 0
    assert conn.execute('SELECT COUNT(*) FROM projection_outbox').fetchone()[0] == 0


@pytest.mark.usefixtures('canonical_store_authority')
def test_record_event_commit_refuses_an_underived_record_atomically(tmp_path) -> None:
    from daecore.memory.records.validation import RecordIdentityMismatchError

    database = _database(tmp_path)
    record = _record()
    event = _event(record)
    record.content = 'different content under the original identity'

    with pytest.raises(RecordIdentityMismatchError, match='must derive'):
        database.commit_record_events([record], [event])

    conn = database._connection()
    assert conn.execute('SELECT COUNT(*) FROM records').fetchone()[0] == 0
    assert conn.execute('SELECT COUNT(*) FROM events').fetchone()[0] == 0
    assert conn.execute('SELECT COUNT(*) FROM projection_outbox').fetchone()[0] == 0


@pytest.mark.usefixtures('canonical_store_authority')
def test_retrieval_changes_cannot_bypass_projection_obligations(tmp_path) -> None:
    database = _database(tmp_path)
    record = _record()
    database.commit_remember(record, _event(record))
    original = database.pending_projection()[0]
    database.complete_projection(original.seq)
    revision = database.query_revision()

    # A retrieval-neutral update incurs no embedding or index write.
    record.updated_at = datetime(2026, 7, 16, tzinfo=UTC)
    database.commit_correction([record], [], enqueue_projection=False)
    assert database.pending_projection() == []
    assert database.query_revision() == revision

    # An annotation has no correction decision to authorize retirement.
    from daecore.memory.records.correction_history.contracts import CorrectionHistoryError
    from daecore.memory.records.succession import TERMINAL_SUCCESSION

    record.invalid_at = record.updated_at
    record.succession = TERMINAL_SUCCESSION
    with pytest.raises(CorrectionHistoryError, match='correction history'):
        database.commit_correction([record], [], enqueue_projection=False)
    assert database.get_record(record.id).is_current
    assert database.pending_projection() == []
    assert database.query_revision() == revision


@pytest.mark.usefixtures('canonical_store_authority')
def test_successor_instance_changes_invalidate_query_and_link_views(store):
    from daecore.memory.correction import supersede_record
    from daecore.memory.correction_request import CorrectionRequest, Replacement
    from daecore.memory.records.revisions import RepairedMemoryReview
    from tests._helpers.memory_revisions import reviewed_revisions

    prior = store.remember('Previous wording.').record
    winner = store.remember('Chosen wording.').record
    supersede_record(store, prior.id, CorrectionRequest(
        reason='Keep the new wording.', expected_revisions=reviewed_revisions(store, prior.id, winner=winner),
    ), replacement=Replacement(winner))
    database = store.database
    conn = database._connection()
    with conn:
        conn.execute("UPDATE records SET route_state='unavailable',route_incarnation_id=? WHERE id=?",
                     ('0' * 64, prior.id))
    for item in database.pending_projection():
        database.complete_projection(item.seq)
    query_revision, links_revision = database.query_revision(), database.links_revision(())
    assert store.get(prior.id).succession.state == 'unavailable'

    # The next edit restores the decision's exact successor. A reader of the old binding must restart.
    with pytest.raises(RepairedMemoryReview):
        database.commit_correction([store.get(prior.id)], [], enqueue_projection=False)
    assert store.get(prior.id).succession.target_incarnation_id == winner.incarnation_id
    assert database.replaced_memories(winner.id) == (prior.id,)
    assert database.query_revision() == query_revision + 1
    assert database.links_revision(()) > links_revision
    pending = database.pending_projection()
    assert [(item.record_id, item.op) for item in pending] == [(prior.id, 'upsert')]
    database.commit_correction([store.get(prior.id)], [], enqueue_projection=False)
    assert database.pending_projection() == pending, 'a neutral write must preserve the worker acknowledgement token'


def test_acknowledged_remember_survives_abrupt_process_exit(tmp_path) -> None:
    memory_dir = tmp_path / 'memory'

    child = _run_abrupt_writer(memory_dir, 'commit')

    assert child.returncode == 0, child.stderr
    assert child.stdout.strip() == 'ACK'
    reopened = CanonicalDatabase(memory_dir, b'q' * 32)
    record_id = memory_id('acknowledged durable body')
    assert reopened.get_record(record_id).content == 'acknowledged durable body'
    assert [event.event_type for event in reopened.list_events()] == [
        MemoryEventType.CREATED,
    ]
    assert [item.record_id for item in reopened.pending_projection()] == [
        record_id,
    ]
    (stage,) = reopened.pending_projection()
    assert stage.op == 'upsert'
    reopened.close()


def test_abrupt_exit_cannot_publish_an_uncommitted_partial_write(tmp_path) -> None:
    memory_dir = tmp_path / 'memory'

    child = _run_abrupt_writer(memory_dir, 'uncommitted')

    assert child.returncode == 0, child.stderr
    assert child.stdout.strip() == 'ACK'
    reopened = CanonicalDatabase(memory_dir, b'q' * 32)
    assert reopened.get_record(memory_id('acknowledged durable body')) is None
    assert reopened.pending_projection() == []


@pytest.mark.usefixtures('canonical_store_authority')
def test_commit_remember_rolls_back_everything_on_fault(tmp_path, monkeypatch):
    from tests._helpers.sql_faults import fail_after_write

    database = _database(tmp_path)
    record = _record()
    fault = fail_after_write(monkeypatch, database,
        matches=lambda sql, _args: sql.startswith('INSERT INTO projection_outbox'),
        error=RuntimeError('fault after record and obligation'))
    with pytest.raises(RuntimeError, match='fault after record'):
        database.commit_remember(record, _event(record))
    assert fault.matches == 1
    assert database.get_record(record.id) is None
    assert database.list_events() == []
    assert database.pending_projection() == []


@pytest.mark.usefixtures('canonical_store_authority')
def test_outbox_coalesces_latest_operation_and_tracks_failure(tmp_path) -> None:
    database = _database(tmp_path)
    record = _record()
    database.commit_remember(record, _event(record))
    first = database.pending_projection()[0]

    database.enqueue_projection(record.id, 'delete')
    pending = database.pending_projection()
    assert len(pending) == 1
    assert pending[0].seq > first.seq
    assert pending[0].op == 'delete'
    # Completion/failure of work read before the replacement must not consume
    # or poison the newer obligation.
    database.record_projection_failure(first.seq, 'index busy')
    failed = database.pending_projection()[0]
    assert failed.attempts == 0
    assert failed.last_error is None
    database.complete_projection(first.seq)
    assert database.pending_projection() == [failed]
    database.complete_projection(failed.seq)
    assert database.pending_projection() == []


@pytest.mark.usefixtures('canonical_store_authority')
def test_new_write_during_projection_cannot_be_acknowledged_as_old_work(
    tmp_path,
) -> None:
    from daecore.memory.projection_outbox import OutboxDrainer

    database = _database(tmp_path)
    old = _imported_record('old body')
    new = _imported_record('new body')
    database.commit_remember(old, _event(old))
    projected: list[str] = []

    def project(record) -> None:
        projected.append(record.content)
        if record.content == 'old body':
            database.commit_remember(new, _event(new))

    drainer = OutboxDrainer(
        database,
        project=project,
        remove=lambda _record_id: None,

    )

    assert drainer.drain_once() == 1
    pending = database.pending_projection()
    assert len(pending) == 1
    assert pending[0].record_id == old.id

    assert drainer.drain_once() == 1
    assert projected == ['old body', 'new body']
    assert database.pending_projection() == []


@pytest.mark.usefixtures('canonical_store_authority')
def test_outbox_drainer_replay_after_completion_crash_is_idempotent(
    tmp_path, monkeypatch,
) -> None:
    from daecore.memory.projection_outbox import OutboxDrainer

    now = [100.0]
    monkeypatch.setattr('daecore.memory.projection_outbox.time.monotonic', lambda: now[0])

    database = _database(tmp_path)
    record = _record()
    database.commit_remember(record, _event(record))
    projected: dict[str, str] = {}
    drainer = OutboxDrainer(
        database,
        project=lambda rec: projected.__setitem__(rec.id, rec.content),
        remove=lambda record_id: projected.pop(record_id, None),

    )
    real_complete = database.complete_projection
    calls = {'n': 0}

    def crash_once(seq: int) -> None:
        calls['n'] += 1
        if calls['n'] == 1:
            raise RuntimeError('crash after index commit')
        real_complete(seq)

    monkeypatch.setattr(database, 'complete_projection', crash_once)
    assert drainer.drain_once() == 0
    assert projected == {record.id: record.content}
    assert database.pending_projection()[0].attempts == 0
    assert database.pending_projection()[0].last_error == 'crash after index commit'
    assert drainer.drain_once() == 0
    now[0] += drainer.poll_seconds
    assert drainer.drain_once() == 1
    assert projected == {record.id: record.content}
    assert database.pending_projection() == []


@pytest.mark.usefixtures('canonical_store_authority')
def test_expected_generation_busy_does_not_age_the_obligation(tmp_path) -> None:
    from daecore.memory.projection_outbox import OutboxDrainer, ProjectionDeferred

    database = _database(tmp_path)
    record = _record()
    database.commit_remember(record, _event(record))
    drainer = OutboxDrainer(
        database,
        project=lambda _record: (_ for _ in ()).throw(
            ProjectionDeferred('generation build owns publication')
        ),
        remove=lambda _record_id: None,

    )

    assert drainer.drain_once() == 0
    pending = database.pending_projection()
    assert len(pending) == 1
    assert pending[0].attempts == 0
    assert pending[0].last_error is None


@pytest.mark.usefixtures('canonical_store_authority')
@pytest.mark.parametrize('lane', ['lexical_terms', 'vec_chunks'])
def test_missing_native_index_lane_keeps_the_record_and_retries_after_rebuild(tmp_path, lane):
    from daecore.memory.index_projection import project_record
    from daecore.memory.projection_outbox import OutboxDrainer
    from daecore.storage.index import chunk_projection, connections

    database = _database(tmp_path)
    record = _record()
    database.commit_remember(record, _event(record))
    conn = connections.open_db(tmp_path / 'broken.db')
    try:
        chunk_projection.init_schema(conn, embed_dim=3)
        conn.execute(f'DROP TABLE {lane}')
        conn.commit()

        def project(item):
            try:
                project_record(conn, item, [1., 0., 0.])
                conn.commit()
            except BaseException:
                conn.rollback()
                raise

        drainer = OutboxDrainer(database, project=project, remove=lambda _id: None)
        assert drainer.drain_once() == 0
        obligation, = database.pending_projection()
        assert obligation.attempts == 0
        assert lane in obligation.last_error
        assert database.get_record(record.id).content == record.content
        # Publication supplies a complete replacement; the worker's next start
        # must finish the original durable obligation without another remember.
        conn.close()
        conn = connections.open_db(tmp_path / 'rebuilt.db')
        chunk_projection.init_schema(conn, embed_dim=3)
        conn.commit()
        restarted = OutboxDrainer(database, project=project, remove=lambda _id: None)
        assert restarted.drain_once() == 1
        assert not database.pending_projection()
        reference = conn.execute('SELECT content_ref FROM chunks WHERE memory_id=?', (record.id,)).fetchone()[0]
        assert conn.payloads.read([bytes.fromhex(reference)])[0].decode('utf-8') == record.content
    finally:
        conn.close()


@pytest.mark.usefixtures('canonical_store_authority')
def test_model_staging_does_not_age_the_obligation(tmp_path) -> None:
    """A bundle mid-download is store-wide and transient, not record-specific.

    Without the allow-list entry, five writes inside a multi-minute first-run
    embedder download exhausted MAX_PROJECTION_ATTEMPTS per pending record
    and stranded healthy records outside the index until a full refresh.
    """
    from daecore.inference.model.registry import ModelStagingInProgress
    from daecore.memory.projection_outbox import OutboxDrainer

    database = _database(tmp_path)
    record = _record()
    database.commit_remember(record, _event(record))
    drainer = OutboxDrainer(
        database,
        project=lambda _record: (_ for _ in ()).throw(
            ModelStagingInProgress('embedder bundle is staging')
        ),
        remove=lambda _record_id: None,

    )

    assert drainer.drain_once() == 0
    pending = database.pending_projection()
    assert len(pending) == 1
    assert pending[0].attempts == 0
    assert pending[0].last_error is None


def test_idle_outbox_poll_does_not_admit_or_trace_an_operation(monkeypatch) -> None:
    """An empty 300ms poll is not a background execution."""
    from daecore.memory.projection_outbox import OutboxDrainer

    class EmptyDatabase:
        def pending_projection(self, *, limit=None, max_attempts=None):
            assert limit == 1
            assert max_attempts is not None
            return []

    drainer = OutboxDrainer(
        EmptyDatabase(),
        project=lambda _record: None,
        remove=lambda _record_id: None,

    )

    def unexpected_scope(_name):
        raise AssertionError('idle polling must not enter an operation scope')

    monkeypatch.setattr(
        'daecore.daemon.quiescence.background_mutation_unit',
        unexpected_scope,
    )

    assert drainer._drain_if_pending() == 0


def test_query_withdrawal_journal_shares_the_source_transaction() -> None:
    from daecore.memory.projection_outbox import enqueue_query_result_withdrawals

    conn = sqlite3.connect(':memory:')
    conn.execute(
        'CREATE TABLE daecore_meta (key TEXT PRIMARY KEY, value TEXT NOT NULL)'
    )
    conn.execute('BEGIN')
    enqueue_query_result_withdrawals(conn, [corp_ref('rolled-back-result')])
    conn.rollback()

    assert conn.execute('SELECT COUNT(*) FROM daecore_meta').fetchone()[0] == 0


def test_withdrawals_stream_in_order_and_a_retry_journals_nothing_new() -> None:
    from daecore.memory.projection_outbox import enqueue_query_result_withdrawals

    conn = sqlite3.connect(':memory:')
    conn.execute('CREATE TABLE daecore_meta (key TEXT PRIMARY KEY, value TEXT NOT NULL)')
    ids = sorted(corp_ref(f'withdrawn {number}') for number in range(1000))

    batches = enqueue_query_result_withdrawals(conn, iter(ids))
    journaled = [json.loads(value)['result_ids'] for (value,) in conn.execute('SELECT value FROM daecore_meta')]
    assert batches == len(journaled) > 1 and sorted(item for batch in journaled for item in batch) == ids
    # The same withdrawals make the same batches, so a retry adds nothing.
    assert enqueue_query_result_withdrawals(conn, iter(ids)) == 0
    for disorder in ([ids[1], ids[0]], [ids[0], ids[0]]):
        with pytest.raises(ValueError, match='ascending order'):
            enqueue_query_result_withdrawals(conn, disorder)


@pytest.mark.parametrize('kept', ['all', 'mixed', 'none'])
def test_generation_withdrawals_list_exactly_the_corpus_rows_the_candidate_lost(kept):
    from daecore.memory.projection_outbox import journal_generation_withdrawals

    with closing(sqlite3.connect(':memory:')) as source, closing(sqlite3.connect(':memory:')) as target:
        for db in (source, target):
            db.execute('CREATE TABLE daecore_meta(key TEXT PRIMARY KEY, value TEXT)')
            db.execute('CREATE TABLE chunks(id TEXT PRIMARY KEY, memory_id TEXT)')
        ids = sorted(corp_ref(str(i)) for i in range(1100))
        source.executemany('INSERT INTO chunks VALUES (?, NULL)', ((key,) for key in reversed(ids)))
        source.execute("INSERT INTO chunks VALUES (?, 'memory')", (corp_ref('memory only'),))
        retained = ids if kept == 'all' else ids[::2] if kept == 'mixed' else []
        target.executemany('INSERT INTO chunks VALUES (?, NULL)', ((key,) for key in retained))
        if kept != 'all':
            target.execute("INSERT INTO chunks VALUES (?, 'memory')", (ids[1],))
        journal_generation_withdrawals(target, source)
        written = [item for (value,) in target.execute('SELECT value FROM daecore_meta ORDER BY rowid')
                   for item in json.loads(value)['result_ids']]
        assert written == sorted(set(ids) - set(retained))


@pytest.mark.usefixtures('index_and_store_write_authority')
def test_future_withdrawal_schema_is_carried_then_refused_without_acknowledgement(
    tmp_path,
) -> None:
    from daecore.memory import projection_outbox
    from daecore.storage.index import chunk_projection, connections
    from daecore.storage.index.generations import candidates, publication

    result_id = corp_ref('future-withdrawal')
    payload = json.dumps({
        'schema_version': projection_outbox.QUERY_WITHDRAWAL_SCHEMA_VERSION + 1,
        'result_ids': [result_id],
    }, sort_keys=True, separators=(',', ':'))
    key = (
        projection_outbox._QUERY_WITHDRAWAL_META_PREFIX
        + hashlib.sha256(payload.encode('utf-8')).hexdigest()
    )

    serving = sqlite3.connect(':memory:')
    serving.execute('CREATE TABLE daecore_meta (key TEXT PRIMARY KEY, value TEXT NOT NULL)')
    base = tmp_path / 'index.db'
    generation = candidates.begin_generation(base)
    target = connections.open_db(generation)
    chunk_projection.init_schema(target, embed_dim=3)
    serving.execute(
        'INSERT INTO daecore_meta(key, value) VALUES (?, ?)',
        (key, payload),
    )

    assert projection_outbox.carry_query_result_withdrawals(target, serving) == 1
    carried = target.execute(
        'SELECT key, value FROM daecore_meta WHERE key = ?', (key,),
    ).fetchone()
    assert tuple(carried) == (key, payload)
    target.commit()
    target.close()
    serving.close()
    publication.commit_generation(base, generation)

    with pytest.raises(projection_outbox.QueryWithdrawalJournalError):
        projection_outbox.IndexQueryWithdrawalJournal(base).pending()
    target = connections.open_db_readonly(base)
    try:
        assert target.execute('SELECT value FROM daecore_meta WHERE key = ?', (key,)).fetchone()[0] == payload
    finally:
        target.close()


def test_query_withdrawal_replays_after_cleanup_commit_before_ack() -> None:
    from daecore.memory.projection_outbox import (
        OutboxDrainer,
        QueryResultWithdrawal,
    )

    result_id = corp_ref('withdrawal-replay')

    class EmptyDatabase:
        def pending_projection(self, *, limit=None, max_attempts=None):
            return []

    class CrashOnceJournal:
        acknowledged = False
        attempts = 0

        def pending(self, *, limit=100):
            assert limit >= 1
            return [] if self.acknowledged else [
                QueryResultWithdrawal('query_result_withdrawal.v1.test', (result_id,))
            ]

        def apply(self, item, consumer):
            consumer(item.result_ids)
            self.attempts += 1
            if self.attempts == 1:
                raise RuntimeError('crash after canonical cleanup commit')
            self.acknowledged = True
            return True

    journal = CrashOnceJournal()
    withdrawn: set[str] = set()
    drainer = OutboxDrainer(
        EmptyDatabase(),
        project=lambda _record: None,
        remove=lambda _record_id: None,
        withdrawal_journal=journal,
        withdraw_results=lambda result_ids: withdrawn.update(result_ids),

    )

    assert drainer.drain_once() == 0
    assert withdrawn == {result_id}
    assert not journal.acknowledged
    drainer._withdrawal_poll_at = 0.0
    assert drainer.drain_once() == 1
    assert withdrawn == {result_id}
    assert journal.acknowledged


@pytest.mark.usefixtures('index_and_store_write_authority')
def test_query_withdrawal_replay_preserves_a_reappeared_result(tmp_path) -> None:
    from daecore.memory.projection_outbox import (
        IndexQueryWithdrawalJournal,
        enqueue_query_result_withdrawals,
    )
    from daecore.storage.index import chunk_projection, connections
    from daecore.storage.index.generations import candidates, lease, publication
    from tests._helpers.chunks import projected_chunk

    base = tmp_path / 'index.db'
    generation = candidates.begin_generation(base)
    conn = connections.open_db(generation)
    try:
        chunk_projection.init_schema(conn, embed_dim=3)
        restored = projected_chunk('content-addressed result restored after cleanup')
        chunk_projection.insert_chunk(
            conn,
            chunk=restored,
            embedding=[0.0, 0.0, 0.0],
            now_epoch=1,
        )
        restored_id = chunk_projection.resolve_chunk_id(
            restored,
            workspace_id=restored['workspace_id'],
        )
        absent_id = corp_ref('still-absent-result')
        enqueue_query_result_withdrawals(
            conn,
            [restored_id, absent_id],
        )
        conn.commit()
    finally:
        conn.close()
    publication.commit_generation(base, generation)

    journal = IndexQueryWithdrawalJournal(base)
    withdrawn: list[tuple[str, ...]] = []
    with lease.generation_lease(base):
        record = lease.generation_lease_path(base).read_bytes()
        pending = journal.pending()  # A poll reads beside a publisher and leaves its lock record alone.
        assert len(pending) == 1
        with pytest.raises(lease.GenerationLeaseHeldError):
            journal.apply(pending[0], withdrawn.append)
        assert lease.generation_lease_path(base).read_bytes() == record and not withdrawn

    assert journal.apply(pending[0], withdrawn.append)
    assert withdrawn == [(absent_id,)]
    assert journal.pending() == []


def test_idle_query_withdrawal_probe_is_rate_limited() -> None:
    from daecore.memory.projection_outbox import OutboxDrainer

    class EmptyDatabase:
        def pending_projection(self, *, limit=None, max_attempts=None):
            return []

    class EmptyJournal:
        calls = 0

        def pending(self, *, limit=100):
            self.calls += 1
            return []

        def apply(self, _item, _consumer):
            raise AssertionError('an empty journal has nothing to apply')

    journal = EmptyJournal()
    drainer = OutboxDrainer(
        EmptyDatabase(),
        project=lambda _record: None,
        remove=lambda _record_id: None,
        withdrawal_journal=journal,
        withdraw_results=lambda _result_ids: None,

    )

    assert drainer._has_pending_work() is False
    assert drainer._has_pending_work() is False
    assert journal.calls == 1
    drainer._withdrawal_poll_at = 0.0
    assert drainer._has_pending_work() is False
    assert journal.calls == 2


@pytest.mark.parametrize(('stage', 'contended'), [('pending', False), ('apply', False), ('apply', True)])
@pytest.mark.parametrize('stream_state', ['open', 'closed', 'broken-pipe'])
def test_withdrawal_backpressure_retries_without_reporting_unavailability(
    monkeypatch, capsys, stage, contended, stream_state,
):
    import sys
    from types import SimpleNamespace

    from daecore.memory import projection_outbox
    from daecore.storage.index.generations.lease import GenerationLeaseHeldError
    from tests._helpers.broken_stream import BrokenStream

    clock = [100.0]
    monkeypatch.setattr(projection_outbox.time, 'monotonic', lambda: clock[0])
    item = projection_outbox.QueryResultWithdrawal('test-withdrawal', (corp_ref('withdrawn'),))
    calls, withdrawn = [], []

    class Journal:
        failed = False
        done = False

        def attempt(self, operation):
            calls.append(operation)
            if operation == stage and not self.failed:
                self.failed = True
                error = GenerationLeaseHeldError if contended else OSError
                raise error('another owner is working' if contended else 'journal I/O failed')

        def pending(self, *, limit):
            self.attempt('pending')
            return [] if self.done else [item]

        def apply(self, pending, consumer):
            self.attempt('apply')
            consumer(pending.result_ids)
            self.done = True
            return True

    journal = Journal()
    drainer = projection_outbox.OutboxDrainer(
        SimpleNamespace(pending_projection=lambda **_kw: []),
        project=lambda _record: pytest.fail('no record projection is owed'),
        remove=lambda _id: pytest.fail('no record removal is owed'),
        withdrawal_journal=journal, withdraw_results=withdrawn.append,
    )
    with monkeypatch.context() as patch:
        if stream_state != 'open':
            error = ValueError('closed') if stream_state == 'closed' else BrokenPipeError('gone')
            patch.setattr(sys, 'stderr', BrokenStream(error))
        assert drainer.drain_once() == 0
    assert not journal.done and not withdrawn
    captured = capsys.readouterr()
    assert captured.out == ''
    if contended or stream_state != 'open':
        assert captured.err == ''
    else:
        expected = 'journal unavailable' if stage == 'pending' else 'cleanup deferred'
        assert expected in captured.err and 'journal I/O failed' in captured.err
    first_calls = list(calls)
    clock[0] += 2.9
    assert drainer.drain_once() == 0
    assert calls == first_calls
    clock[0] += 0.1
    assert drainer.drain_once() == 1
    assert withdrawn == [item.result_ids] and journal.done


@pytest.mark.usefixtures('offline_store_replacement_authority')
def test_transfer_publication_commits_every_family_and_its_obligations_once(tmp_path) -> None:
    database = _database(tmp_path)
    first = _record('first transferred body')
    second = _record('second transferred body')
    counts = database.publish_transfer(
        [
            ('record', first), ('record', second),
            ('event', _event(first)), ('event', _event(second)),
        ],
        erasure_generation=3, export_id='1' * 32, manifest_digest='a' * 64,
    )

    assert counts.counts == {'records': 2, 'events': 2, 'corrections': 0}
    assert database.get_record(first.id).content == first.content
    assert [event.record_id for event in database.list_events()] == [first.id, second.id]
    assert [(item.record_id, item.op) for item in database.pending_projection()] == [
        (first.id, 'upsert'),
        (second.id, 'upsert'),
    ]
    assert database.erasure_generation_floor() == 3


@pytest.mark.usefixtures('offline_store_replacement_authority')
def test_transfer_publication_preserves_existing_records_and_obligations(tmp_path) -> None:
    database = _database(tmp_path)
    existing = _record('already here')
    database.commit_remember(existing, _event(existing))
    incoming = _record('transferred body')

    database.publish_transfer([('record', incoming), ('event', _event(incoming))], erasure_generation=0,
                              export_id='1' * 32, manifest_digest='a' * 64)

    assert database.get_record(incoming.id).content == incoming.content
    assert database.get_record(existing.id).to_dict() == existing.to_dict()
    assert [event.record_id for event in database.list_events()] == [existing.id, incoming.id]
    assert [(item.record_id, item.op) for item in database.pending_projection()] == [
        (existing.id, 'upsert'), (incoming.id, 'upsert'),
    ]


@pytest.mark.usefixtures('offline_store_replacement_authority')
def test_transfer_publication_rolls_back_everything_on_fault(tmp_path, monkeypatch):
    from tests._helpers.sql_faults import fail_after_write

    database = _database(tmp_path)
    first = _record('first transferred body')
    second = _record('second transferred body')
    fault = fail_after_write(monkeypatch, database,
        matches=lambda sql, args: sql.startswith('INSERT INTO projection_outbox') and args[0] == second.id,
        error=RuntimeError('fault after the first record'))
    with pytest.raises(RuntimeError, match='fault after the first record'):
        database.publish_transfer(
            [('record', first), ('record', second), ('event', _event(first))], erasure_generation=0,
            export_id='1' * 32, manifest_digest='a' * 64)
    assert fault.matches == 1
    assert database.get_record(first.id) is None
    assert database.get_record(second.id) is None
    assert database.list_events() == []
    assert database.pending_projection() == []
    assert database.erasure_generation_floor() == 0
