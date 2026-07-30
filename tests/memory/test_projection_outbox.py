from __future__ import annotations

import os
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

import pytest

from daecore.memory.coordinates import Attention
from daecore.memory.schema import (
    MemoryEvent,
    MemoryEventType,
    MemoryRecord,
    MemoryTier,
)
from daecore.memory.sqlcipher_backend import SqlcipherBackend
from daecore.storage.encrypted_schema import ENCRYPTED_SCHEMA_VERSION


def _record(record_id: str = 'mem-1', content: str = 'durable body') -> MemoryRecord:
    now = datetime(2026, 7, 15, tzinfo=UTC)
    return MemoryRecord(
        id=record_id,
        content=content,
        tier=MemoryTier.LONG,
        attention=Attention.CANDIDATE,
        content_types=['mechanism'],
        created_at=now,
        updated_at=now,
        last_activated_at=now,
        observed_at=now,
        content_type='mechanism',
    )


def _event(record_id: str = 'mem-1') -> MemoryEvent:
    return MemoryEvent(
        record_id=record_id,
        event_type=MemoryEventType.CREATED,
        created_at=datetime(2026, 7, 15, tzinfo=UTC),
        reason='created',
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
        part for part in (str(repo_root / 'src'), prior_pythonpath) if part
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
    MemoryTier,
)
from daecore.memory.coordinates import Attention
from daecore.memory.sqlcipher_backend import SqlcipherBackend
from daecore.operations.contract import Initiator
from daecore.operations.registry import INTERNAL_OPERATION_TYPES
from daecore.operations.runtime import operation_scope

memory_dir = Path(sys.argv[1])
mode = sys.argv[2]
now = datetime(2026, 7, 15, tzinfo=UTC)
record = MemoryRecord(
    id='abrupt-record',
    content='acknowledged durable body',
    tier=MemoryTier.LONG,
    attention=Attention.CANDIDATE,
    content_types=['mechanism'],
    created_at=now,
    updated_at=now,
    last_activated_at=now,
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

    backend.commit_remember(record, _event(), stamp_entry=stamp)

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


def test_acknowledged_remember_survives_abrupt_process_exit(tmp_path) -> None:
    memory_dir = tmp_path / 'memory'

    child = _run_abrupt_writer(memory_dir, 'commit')

    assert child.returncode == 0, child.stderr
    assert child.stdout.strip() == 'ACK'
    reopened = SqlcipherBackend(memory_dir, b'q' * 32)
    assert reopened.get_record('abrupt-record').content == 'acknowledged durable body'
    assert [event.event_type for event in reopened.list_events()] == [
        MemoryEventType.CREATED,
    ]
    assert [item.record_id for item in reopened.pending_projection()] == [
        'abrupt-record',
    ]


def test_abrupt_exit_cannot_publish_an_uncommitted_partial_write(tmp_path) -> None:
    memory_dir = tmp_path / 'memory'

    child = _run_abrupt_writer(memory_dir, 'uncommitted')

    assert child.returncode == 0, child.stderr
    assert child.stdout.strip() == 'ACK'
    reopened = SqlcipherBackend(memory_dir, b'q' * 32)
    assert reopened.get_record('abrupt-record') is None
    assert reopened.pending_projection() == []


@pytest.mark.usefixtures('canonical_store_authority')
def test_commit_remember_rolls_back_everything_on_fault(tmp_path, monkeypatch) -> None:
    backend = _backend(tmp_path)
    record = _record()

    def fail(_conn, _record_id, _op):
        raise RuntimeError('fault after record/event')

    monkeypatch.setattr(backend, '_enqueue_projection_core', fail)
    with pytest.raises(RuntimeError, match='fault after record'):
        backend.commit_remember(record, _event())

    assert backend.get_record(record.id) is None
    assert backend.list_events() == []
    assert backend.pending_projection() == []


@pytest.mark.usefixtures('offline_store_replacement_authority')
def test_portable_import_replacement_is_one_transaction(tmp_path, monkeypatch) -> None:
    backend = _backend(tmp_path)
    old = _record('old', 'old durable state')
    backend.commit_remember(old, _event('old'))
    new = _record('new', 'new imported state')

    def fail(_conn, _conversations):
        raise RuntimeError('fault after earlier table families')

    monkeypatch.setattr(backend, '_write_conversations_core', fail, raising=False)
    with pytest.raises(RuntimeError, match='earlier table families'):
        backend.commit_portable_import(
            records={new.id: new},
            events=[_event('new')],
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
    backend.commit_remember(record, _event())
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
    from daecore.store.outbox import OutboxDrainer

    backend = _backend(tmp_path)
    old = _record(content='old body')
    new = _record(content='new body')
    backend.commit_remember(old, _event())
    projected: list[str] = []

    def project(record) -> None:
        projected.append(record.content)
        if record.content == 'old body':
            backend.commit_remember(new, _event())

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
    from daecore.store.outbox import OutboxDrainer

    backend = _backend(tmp_path)
    record = _record()
    backend.commit_remember(record, _event())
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
    from daecore.store.outbox import OutboxDrainer, ProjectionDeferred

    backend = _backend(tmp_path)
    record = _record()
    backend.commit_remember(record, _event())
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
    from daecore.inference.model_registry import ModelStagingInProgress
    from daecore.store.outbox import OutboxDrainer

    backend = _backend(tmp_path)
    record = _record()
    backend.commit_remember(record, _event())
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
    from daecore.store.outbox import OutboxDrainer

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


@pytest.mark.usefixtures('offline_store_replacement_authority')
def test_snapshot_replacement_rebuilds_outbox_from_current_records(tmp_path) -> None:
    backend = _backend(tmp_path)
    old = _record('old', 'old body')
    new = _record('new', 'replacement body')
    backend.commit_remember(old, _event('old'))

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
    forgotten = _record('forgotten', 'forgotten body')
    survivor = _record('survivor', 'survivor body')
    backend.commit_remember(forgotten, _event('forgotten'))
    backend.commit_remember(survivor, _event('survivor'))
    # Forget `forgotten`: row gone, delete obligation queued and undrained.
    backend.write_records({survivor.id: survivor})
    backend.enqueue_projection(forgotten.id, 'delete')
    # Drain everything the setup queued, so the only pending obligation left
    # is the forget delete this test is about.
    for item in backend.pending_projection():
        if item.record_id != forgotten.id:
            backend.complete_projection(item.seq)

    restored = _record('restored', 'restored body')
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
