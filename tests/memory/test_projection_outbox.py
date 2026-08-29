from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

import pytest

from daecore.evidence_identity import EvidenceKind, derive
from daecore.memory.coordinate_runtime import IMPORTED_SOURCE_UID_KEY
from daecore.memory.coordinates import Origin
from daecore.memory.record_holds import payload_sha256
from daecore.memory.schema import (
    MemoryEvent,
    MemoryEventType,
    MemoryRecord,
    TierMode,
    memory_id,
)
from daecore.memory.sqlcipher_backend import SqlcipherBackend
from daecore.storage.encrypted_schema import ENCRYPTED_SCHEMA_VERSION
from tests._helpers.evidence_ids import corp_ref


def _record(content: str = 'durable body') -> MemoryRecord:
    now = datetime(2026, 7, 15, tzinfo=UTC)
    return MemoryRecord(
        id=memory_id(content),
        content=content,
        tier_mode=TierMode.PINNED_LONG,
        content_types=['mechanism'],
        created_at=now,
        updated_at=now,
        observed_at=now,
        content_type='mechanism',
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
        metadata={IMPORTED_SOURCE_UID_KEY: source_uid},
        content_types=['mechanism'],
        created_at=now,
        updated_at=now,
        observed_at=now,
        content_type='mechanism',
    )


def _backend(tmp_path) -> SqlcipherBackend:
    backend = SqlcipherBackend(tmp_path / 'memory', b'q' * 32)
    _OPEN_BACKENDS.append(backend)
    return backend


_OPEN_BACKENDS: list[SqlcipherBackend] = []


@pytest.fixture(autouse=True)
def _close_backends():
    yield
    while _OPEN_BACKENDS:
        _OPEN_BACKENDS.pop().close()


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

from daecore.memory.schema import (
    MemoryEvent,
    MemoryEventType,
    MemoryRecord,
    TierMode,
    memory_id,
)
from daecore.memory.sqlcipher_backend import SqlcipherBackend
from daecore.operations.contract import Initiator
from daecore.operations.registry import INTERNAL_OPERATION_TYPES
from daecore.operations.runtime import operation_scope

memory_dir = Path(sys.argv[1])
mode = sys.argv[2]
now = datetime(2026, 7, 15, tzinfo=UTC)
record = MemoryRecord(
    id=memory_id('acknowledged durable body'),
    content='acknowledged durable body',
    tier_mode=TierMode.PINNED_LONG,
    content_types=['mechanism'],
    created_at=now,
    updated_at=now,
    observed_at=now,
    content_type='mechanism',
)
backend = SqlcipherBackend(memory_dir, b'q' * 32)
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
        backend.commit_remember(record, event)
elif mode == 'uncommitted':
    conn = backend._connection()
    conn.execute('BEGIN IMMEDIATE')
    backend._upsert_record_core(conn, record)
    backend._enqueue_projection_core(conn, record.id, 'upsert')
else:
    raise AssertionError(mode)
print('ACK', flush=True)
os._exit(0)
'''
    return subprocess.run(
        [sys.executable, '-c', script, str(memory_dir), mode],
        check=False,
        capture_output=True,
        text=True,
        env=env,
        timeout=30,
    )


def test_current_schema_includes_encrypted_outbox_and_stamp_ledger(tmp_path) -> None:
    backend = _backend(tmp_path)
    conn = backend._connection()
    tables = {
        row[0]
        for row in conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table'"
        ).fetchall()
    }
    assert {'projection_outbox', 'stamp_ledger'} <= tables
    assert backend.get_meta('encrypted_schema_version') == str(ENCRYPTED_SCHEMA_VERSION)
    record_columns = {
        row['name'] for row in conn.execute('PRAGMA table_info(records)').fetchall()
    }
    assert 'scope' not in record_columns


@pytest.mark.usefixtures('canonical_store_authority')
def test_commit_remember_is_one_record_event_outbox_transaction(tmp_path) -> None:
    backend = _backend(tmp_path)
    record = _record()
    stamp = {
        'ts': record.created_at.isoformat(),
        'record_id': record.id,
        'content': record.content,
        'posteriors': {'mechanism': 0.9},
    }

    backend.commit_remember(record, _event(record), stamp_entry=stamp)

    assert backend.get_record(record.id).content == record.content
    assert [event.event_type for event in backend.list_events()] == [
        MemoryEventType.CREATED,
    ]
    pending = backend.pending_projection()
    assert [(item.record_id, item.op) for item in pending] == [
        (record.id, 'upsert'),
    ]
    assert backend.read_stamp_ledger() == [stamp]
    assert backend._connection().execute('PRAGMA synchronous').fetchone()[0] == 2


@pytest.mark.usefixtures('canonical_store_authority')
def test_backend_refuses_an_underived_record_before_any_row_commits(tmp_path) -> None:
    from daecore.memory.validation import RecordIdentityMismatchError

    backend = _backend(tmp_path)
    record = _record()
    record.content = 'different content under the original identity'

    with pytest.raises(RecordIdentityMismatchError, match='must derive'):
        backend.commit_remember(record, _event(record))

    conn = backend._connection()
    assert conn.execute('SELECT COUNT(*) FROM records').fetchone()[0] == 0
    assert conn.execute('SELECT COUNT(*) FROM events').fetchone()[0] == 0
    assert conn.execute('SELECT COUNT(*) FROM projection_outbox').fetchone()[0] == 0


@pytest.mark.usefixtures('canonical_store_authority')
def test_record_event_commit_refuses_an_underived_record_atomically(tmp_path) -> None:
    from daecore.memory.validation import RecordIdentityMismatchError

    backend = _backend(tmp_path)
    record = _record()
    event = _event(record)
    record.content = 'different content under the original identity'

    with pytest.raises(RecordIdentityMismatchError, match='must derive'):
        backend.commit_record_events([record], [event])

    conn = backend._connection()
    assert conn.execute('SELECT COUNT(*) FROM records').fetchone()[0] == 0
    assert conn.execute('SELECT COUNT(*) FROM events').fetchone()[0] == 0
    assert conn.execute('SELECT COUNT(*) FROM projection_outbox').fetchone()[0] == 0


@pytest.mark.usefixtures('offline_store_replacement_authority')
def test_portable_import_refuses_an_underived_record_atomically(tmp_path) -> None:
    from daecore.memory.validation import RecordIdentityMismatchError

    backend = _backend(tmp_path)
    record = _record()
    event = _event(record)
    record.content = 'different content under the original identity'

    with pytest.raises(RecordIdentityMismatchError, match='must derive'):
        backend.commit_portable_import(
            records={record.id: record},
            events=[event],
            edges={},
            bindings=[],
            conversations=[],
        )

    conn = backend._connection()
    assert conn.execute('SELECT COUNT(*) FROM records').fetchone()[0] == 0
    assert conn.execute('SELECT COUNT(*) FROM events').fetchone()[0] == 0
    assert conn.execute('SELECT COUNT(*) FROM projection_outbox').fetchone()[0] == 0


def test_acknowledged_remember_survives_abrupt_process_exit(tmp_path) -> None:
    memory_dir = tmp_path / 'memory'

    child = _run_abrupt_writer(memory_dir, 'commit')

    assert child.returncode == 0, child.stderr
    assert child.stdout.strip() == 'ACK'
    reopened = SqlcipherBackend(memory_dir, b'q' * 32)
    record_id = memory_id('acknowledged durable body')
    assert reopened.get_record(record_id).content == 'acknowledged durable body'
    assert [event.event_type for event in reopened.list_events()] == [
        MemoryEventType.CREATED,
    ]
    assert [item.record_id for item in reopened.pending_projection()] == [
        record_id,
    ]


def test_abrupt_exit_cannot_publish_an_uncommitted_partial_write(tmp_path) -> None:
    memory_dir = tmp_path / 'memory'

    child = _run_abrupt_writer(memory_dir, 'uncommitted')

    assert child.returncode == 0, child.stderr
    assert child.stdout.strip() == 'ACK'
    reopened = SqlcipherBackend(memory_dir, b'q' * 32)
    assert reopened.get_record(memory_id('acknowledged durable body')) is None
    assert reopened.pending_projection() == []


@pytest.mark.usefixtures('canonical_store_authority')
def test_commit_remember_rolls_back_everything_on_fault(tmp_path, monkeypatch) -> None:
    backend = _backend(tmp_path)
    record = _record()

    def fail(_conn, _record_id, _op):
        raise RuntimeError('fault after record/event')

    monkeypatch.setattr(backend, '_enqueue_projection_core', fail)
    with pytest.raises(RuntimeError, match='fault after record'):
        backend.commit_remember(record, _event(record))

    assert backend.get_record(record.id) is None
    assert backend.list_events() == []
    assert backend.pending_projection() == []


@pytest.mark.usefixtures('offline_store_replacement_authority')
def test_portable_import_replacement_is_one_transaction(tmp_path, monkeypatch) -> None:
    backend = _backend(tmp_path)
    old = _record('old durable state')
    backend.commit_remember(old, _event(old))
    new = _record('new imported state')

    def fail(_conn, _conversations):
        raise RuntimeError('fault after earlier table families')

    monkeypatch.setattr(backend, '_write_conversations_core', fail, raising=False)
    with pytest.raises(RuntimeError, match='earlier table families'):
        backend.commit_portable_import(
            records={new.id: new},
            events=[_event(new)],
            edges={},
            bindings=[{'binding_id': 'binding-new', 'record_id': new.id}],
            conversations=[{'conversation_id': 'conversation-new'}],
        )

    assert backend.get_record(old.id) is not None
    assert backend.get_record(new.id) is None
    assert [event.record_id for event in backend.list_events()] == [old.id]
    assert [(item.record_id, item.op) for item in backend.pending_projection()] == [
        (old.id, 'upsert'),
    ]


@pytest.mark.usefixtures('canonical_store_authority')
def test_outbox_coalesces_latest_operation_and_tracks_failure(tmp_path) -> None:
    backend = _backend(tmp_path)
    record = _record()
    backend.commit_remember(record, _event(record))
    first = backend.pending_projection()[0]

    backend.enqueue_projection(record.id, 'delete')
    pending = backend.pending_projection()
    assert len(pending) == 1
    assert pending[0].seq > first.seq
    assert pending[0].op == 'delete'
    # Completion/failure of work read before the replacement must not consume
    # or poison the newer obligation.
    backend.record_projection_failure(first.seq, 'index busy')
    failed = backend.pending_projection()[0]
    assert failed.attempts == 0
    assert failed.last_error is None
    backend.complete_projection(first.seq)
    assert backend.pending_projection() == [failed]
    backend.complete_projection(failed.seq)
    assert backend.pending_projection() == []


@pytest.mark.usefixtures('canonical_store_authority')
def test_new_write_during_projection_cannot_be_acknowledged_as_old_work(
    tmp_path,
) -> None:
    from daecore.memory.projection_outbox import OutboxDrainer

    backend = _backend(tmp_path)
    old = _imported_record('old body')
    new = _imported_record('new body')
    backend.commit_remember(old, _event(old))
    projected: list[str] = []

    def project(record) -> None:
        projected.append(record.content)
        if record.content == 'old body':
            backend.commit_remember(new, _event(new))

    drainer = OutboxDrainer(
        backend,
        project=project,
        remove=lambda _record_id: None,
        start=False,
    )

    assert drainer.drain_once() == 1
    pending = backend.pending_projection()
    assert len(pending) == 1
    assert pending[0].record_id == old.id

    assert drainer.drain_once() == 1
    assert projected == ['old body', 'new body']
    assert backend.pending_projection() == []


@pytest.mark.usefixtures('canonical_store_authority')
def test_outbox_drainer_replay_after_completion_crash_is_idempotent(
    tmp_path, monkeypatch,
) -> None:
    from daecore.memory.projection_outbox import OutboxDrainer

    backend = _backend(tmp_path)
    record = _record()
    backend.commit_remember(record, _event(record))
    projected: dict[str, str] = {}
    drainer = OutboxDrainer(
        backend,
        project=lambda rec: projected.__setitem__(rec.id, rec.content),
        remove=lambda record_id: projected.pop(record_id, None),
        start=False,
    )
    real_complete = backend.complete_projection
    calls = {'n': 0}

    def crash_once(seq: int) -> None:
        calls['n'] += 1
        if calls['n'] == 1:
            raise RuntimeError('crash after index commit')
        real_complete(seq)

    monkeypatch.setattr(backend, 'complete_projection', crash_once)
    assert drainer.drain_once() == 0
    assert projected == {record.id: record.content}
    assert backend.pending_projection()[0].attempts == 1
    assert drainer.drain_once() == 1
    assert projected == {record.id: record.content}
    assert backend.pending_projection() == []


@pytest.mark.usefixtures('canonical_store_authority')
def test_expected_generation_busy_does_not_age_the_obligation(tmp_path) -> None:
    from daecore.memory.projection_outbox import OutboxDrainer, ProjectionDeferred

    backend = _backend(tmp_path)
    record = _record()
    backend.commit_remember(record, _event(record))
    drainer = OutboxDrainer(
        backend,
        project=lambda _record: (_ for _ in ()).throw(
            ProjectionDeferred('generation build owns publication')
        ),
        remove=lambda _record_id: None,
        start=False,
    )

    assert drainer.drain_once() == 0
    pending = backend.pending_projection()
    assert len(pending) == 1
    assert pending[0].attempts == 0
    assert pending[0].last_error is None


@pytest.mark.usefixtures('canonical_store_authority')
def test_model_staging_does_not_age_the_obligation(tmp_path) -> None:
    """A bundle mid-download is store-wide and transient, not record-specific.

    Without the allow-list entry, five writes inside a multi-minute first-run
    embedder download exhausted MAX_PROJECTION_ATTEMPTS per pending record
    and stranded healthy records outside the index until a full refresh.
    """
    from daecore.inference.model.registry import ModelStagingInProgress
    from daecore.memory.projection_outbox import OutboxDrainer

    backend = _backend(tmp_path)
    record = _record()
    backend.commit_remember(record, _event(record))
    drainer = OutboxDrainer(
        backend,
        project=lambda _record: (_ for _ in ()).throw(
            ModelStagingInProgress('embedder bundle is staging')
        ),
        remove=lambda _record_id: None,
        start=False,
    )

    assert drainer.drain_once() == 0
    pending = backend.pending_projection()
    assert len(pending) == 1
    assert pending[0].attempts == 0
    assert pending[0].last_error is None


def test_idle_outbox_poll_does_not_admit_or_trace_an_operation(monkeypatch) -> None:
    """An empty 300ms poll is not a background execution."""
    from daecore.memory.projection_outbox import OutboxDrainer

    class EmptyBackend:
        def pending_projection(self, *, limit=None, max_attempts=None):
            assert limit == 1
            assert max_attempts is not None
            return []

    drainer = OutboxDrainer(
        EmptyBackend(),
        project=lambda _record: None,
        remove=lambda _record_id: None,
        start=False,
    )

    def unexpected_scope(_name):
        raise AssertionError('idle polling must not enter an operation scope')

    monkeypatch.setattr(
        'daecore.daemon.maintenance.quiescence.background_mutation_unit',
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


def test_future_withdrawal_schema_is_carried_then_refused_without_acknowledgement(
) -> None:
    from daecore.memory import projection_outbox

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
    target = sqlite3.connect(':memory:')
    for conn in (serving, target):
        conn.execute(
            'CREATE TABLE daecore_meta (key TEXT PRIMARY KEY, value TEXT NOT NULL)'
        )
    serving.execute(
        'INSERT INTO daecore_meta(key, value) VALUES (?, ?)',
        (key, payload),
    )

    assert projection_outbox.carry_query_result_withdrawals(target, serving) == 1
    carried = target.execute(
        'SELECT key, value FROM daecore_meta'
    ).fetchone()
    assert carried == (key, payload)

    with pytest.raises(projection_outbox.QueryWithdrawalJournalError):
        projection_outbox._decode_query_withdrawal(*carried)
    assert target.execute('SELECT COUNT(*) FROM daecore_meta').fetchone()[0] == 1
    serving.close()
    target.close()


def test_query_withdrawal_replays_after_cleanup_commit_before_ack() -> None:
    from daecore.memory.projection_outbox import (
        OutboxDrainer,
        QueryResultWithdrawal,
    )

    result_id = corp_ref('withdrawal-replay')

    class EmptyBackend:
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
        EmptyBackend(),
        project=lambda _record: None,
        remove=lambda _record_id: None,
        withdrawal_journal=journal,
        withdraw_results=lambda result_ids: withdrawn.update(result_ids),
        start=False,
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
    from daecore import storage
    from daecore.memory.projection_outbox import (
        IndexQueryWithdrawalJournal,
        enqueue_query_result_withdrawals,
    )
    from daecore.storage import index_generations as gens
    from tests._helpers.chunks import projected_chunk

    base = tmp_path / 'index.db'
    generation = gens.begin_generation(base)
    conn = storage.open_db(generation)
    try:
        storage.init_schema(conn, embed_dim=3)
        restored = projected_chunk('content-addressed result restored after cleanup')
        storage.insert_chunk(
            conn,
            chunk=restored,
            embedding=[0.0, 0.0, 0.0],
            now_epoch=1,
        )
        restored_id = storage.resolve_chunk_id(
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
    gens.commit_generation(base, generation)

    journal = IndexQueryWithdrawalJournal(base)
    pending = journal.pending()
    assert len(pending) == 1
    withdrawn: list[tuple[str, ...]] = []

    assert journal.apply(pending[0], withdrawn.append)
    assert withdrawn == [(absent_id,)]
    assert journal.pending() == []


def test_idle_query_withdrawal_probe_is_rate_limited() -> None:
    from daecore.memory.projection_outbox import OutboxDrainer

    class EmptyBackend:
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
        EmptyBackend(),
        project=lambda _record: None,
        remove=lambda _record_id: None,
        withdrawal_journal=journal,
        withdraw_results=lambda _result_ids: None,
        start=False,
    )

    assert drainer._has_pending_work() is False
    assert drainer._has_pending_work() is False
    assert journal.calls == 1
    drainer._withdrawal_poll_at = 0.0
    assert drainer._has_pending_work() is False
    assert journal.calls == 2


@pytest.mark.usefixtures('offline_store_replacement_authority')
def test_snapshot_replacement_rebuilds_outbox_from_current_records(tmp_path) -> None:
    backend = _backend(tmp_path)
    old = _record('old body')
    new = _record('replacement body')
    backend.commit_remember(old, _event(old))

    backend.replace_snapshot_contents(
        records={new.id: new},
        events=[],
        edges={},
        bindings=[],
    )

    assert backend.get_record(old.id) is None
    assert backend.get_record(new.id) is not None
    assert [(item.record_id, item.op) for item in backend.pending_projection()] == [
        (old.id, 'delete'),
        (new.id, 'upsert'),
    ]


@pytest.mark.parametrize('replacement', ['snapshot', 'portable'])
@pytest.mark.usefixtures('offline_store_replacement_authority')
def test_full_replacement_requeues_a_delete_for_each_held_survivor(
    tmp_path, replacement,
) -> None:
    backend = _backend(tmp_path)
    held = _record(f'{replacement} held body')
    replacement_record = _record(f'{replacement} visible replacement')
    backend.commit_remember(held, _event(held))
    conn = backend._connection()
    raw_payload = conn.execute(
        'SELECT payload FROM records WHERE id = ?', (held.id,),
    ).fetchone()[0]
    conn.execute(
        'INSERT INTO record_holds ('
        'record_id, payload_sha256, hold_type, reason_code, '
        'validator_identity, runtime_identity, record_schema_version, '
        'created_at, last_checked_at'
        ") VALUES (?, ?, 'quarantined', 'test_hold', 'prior-validator', "
        "'test-runtime', 5, '2026-01-01T00:00:00Z', "
        "'2026-01-01T00:00:00Z')",
        (held.id, payload_sha256(raw_payload)),
    )
    conn.commit()

    if replacement == 'snapshot':
        backend.replace_snapshot_contents(
            records={replacement_record.id: replacement_record},
            events=[],
            edges={},
            bindings=[],
        )
    else:
        backend.commit_portable_import(
            records={replacement_record.id: replacement_record},
            events=[],
            edges={},
            bindings=[],
            conversations=[],
        )

    pending = {
        item.record_id: item.op for item in backend.pending_projection()
    }
    assert pending == {
        held.id: 'delete',
        replacement_record.id: 'upsert',
    }


@pytest.mark.usefixtures('offline_store_replacement_authority')
def test_snapshot_restore_keeps_an_undrained_forget_delete_obligation(
    tmp_path,
) -> None:
    """A restore must not cancel an earlier forget's pending delete.

    The forgotten record is already out of the records table, so a
    rebuild-from-current-records would drop its
    `delete` obligation entirely and the forgotten content keeps being
    served from the retrieval index.
    """
    backend = _backend(tmp_path)
    forgotten = _record('forgotten body')
    survivor = _record('survivor body')
    backend.commit_remember(forgotten, _event(forgotten))
    backend.commit_remember(survivor, _event(survivor))
    # Forget `forgotten`: row gone, delete obligation queued and undrained.
    backend.commit_forget_state(records={survivor.id: survivor}, edges={})
    # Drain everything the setup queued, so the only pending obligation left
    # is the forget delete this test is about.
    for item in backend.pending_projection():
        if item.record_id != forgotten.id:
            backend.complete_projection(item.seq)

    restored = _record('restored body')
    backend.commit_snapshot_restore(
        records={survivor.id: survivor, restored.id: restored},
        events=backend.list_events(),
        edges={},
        restored_ids={restored.id},
    )

    pending = {item.record_id: item.op for item in backend.pending_projection()}
    assert pending.get(forgotten.id) == 'delete', (
        'the undrained forget delete must survive an unrelated restore'
    )
    assert pending.get(restored.id) == 'upsert'
    # An additive restore must not re-project records it never touched.
    assert survivor.id not in pending
    assert backend.get_record(restored.id) is not None
