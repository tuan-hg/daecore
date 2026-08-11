"""Autonomous scheduled-forget: watermark gate, entry-path sweep, concurrency.

Covers the wiring added for the autonomous sweep on top of the existing durable executor:
``forget_watermark``, ``maybe_sweep_due`` (the throttled entry-path helper),
the autonomous ``trigger`` audit discriminator, and the under-store-lock
concurrency-safety of ``execute_due_forgets`` when multiple entry points race.

All tests use a tmp DAECORE_HOME/config (``_config(tmp_path)``) and an explicit
``now=`` for determinism; none touch the live ~/.daecore store. No ONNX
isolation is needed (the forget path loads no model).
"""
from __future__ import annotations

import contextvars
import json
import threading
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

from daecore.memory.forget import (
    ForgetError,
    ForgetSelector,
    _reset_entry_throttle_for_tests,
    cancel_forget,
    execute_due_forgets,
    forget_watermark,
    maybe_sweep_due,
    required_confirmation_phrase,
    schedule_forget,
)
from daecore.memory.store import MemoryStore


def _authority_thread(target) -> threading.Thread:
    """Worker thread carrying the test's ambient operation authority.

    A fresh thread starts with empty contextvars, so the admitted operation
    context the autouse fixture installed would not reach the guarded store
    writers; each thread runs under its own copy of the creating context.
    """
    return threading.Thread(target=contextvars.copy_context().run, args=(target,))

_TEST_FACETS = ('trap', 'decision', 'constraint', 'mechanism', 'procedure')

def _remember_typed(store, content, types, **kw):
    """Write a record with EXACTLY `types` as its facet set, deterministically."""
    posteriors = {f: (0.95 if f in types else 0.02) for f in _TEST_FACETS}
    return store.remember(
        content, content_types=list(types), facet_posteriors=posteriors,
        classifier_version='test-clf', tau_version='test-tau', **kw,
    )


def _config(root):
    return SimpleNamespace(
        repo_root=root / 'project',
        memory_root=root / 'home' / 'memory',
    )


def _remember(store: MemoryStore, content: str, *, now: datetime, workspace_id=None):
    return _remember_typed(
        store, content, ['observation'], workspace_id=workspace_id, now=now,
    )


def _archon_rows(config) -> list[dict]:
    archon = config.memory_root.parent / 'archon.jsonl'
    if not archon.exists():
        return []
    return [
        json.loads(line)
        for line in archon.read_text(encoding='utf-8').splitlines()
        if line.strip()
    ]


def _schedule_one(config, store, *, now, content='forget me', delay_hours=1):
    # The sweep/watermark tests need SOME selector, not workspace matching;
    # `before` avoids the registry round-trip the workspace selector performs.
    _remember(store, content, now=now)
    return schedule_forget(
        config,
        ForgetSelector(before=now + timedelta(minutes=1)),
        confirmation=required_confirmation_phrase(1),
        now=now,
        delay_hours=delay_hours,
    )


def test_watermark_noop_when_nothing_pending(tmp_path):
    config = _config(tmp_path)
    store = MemoryStore(config)
    now = datetime(2026, 5, 22, tzinfo=UTC)
    scheduled = _schedule_one(config, store, now=now, delay_hours=1)

    # Before execute_after: not due -> watermark False, sweep deletes nothing.
    assert forget_watermark(config, now=now) is False
    assert maybe_sweep_due(config, trigger='autonomous', now=now) == []
    assert list_forgets_status(config, scheduled.forget_id) == 'pending'

    # Empty journal (fresh home) reports not-due.
    empty = _config(tmp_path / 'empty')
    assert forget_watermark(empty, now=now) is False


def test_watermark_due_includes_executing(tmp_path, monkeypatch):
    """An 'executing' op (crash-resume) is due-now regardless of clock.

    Guards the interrupted-resume invariant under the new watermark gate:
    if the only op is mid-execution with no pending siblings, the gate must
    still report due so the resume fires.
    """
    import daecore.memory.forget as forget_mod

    config = _config(tmp_path)
    store = MemoryStore(config)
    now = datetime(2026, 5, 22, tzinfo=UTC)
    record = _remember(store, 'resume me', now=now)
    schedule_forget(
        config,
        ForgetSelector(before=now + timedelta(minutes=1)),
        confirmation=required_confirmation_phrase(1),
        now=now,
        delay_hours=1,
    )

    # Interrupt after the snapshot+status=executing flush, before final commit.
    original_write = forget_mod._write_operations

    def _fail_executed(config_arg, operations):
        if any(op.status == 'executed' for op in operations):
            raise OSError('simulated final flush failure')
        return original_write(config_arg, operations)

    monkeypatch.setattr(forget_mod, '_write_operations', _fail_executed)
    try:
        execute_due_forgets(config, now=now + timedelta(hours=2))
    except OSError:
        pass
    monkeypatch.setattr(forget_mod, '_write_operations', original_write)

    # The op is now 'executing'. Even at a clock BEFORE its execute_after,
    # the watermark must report due (executing is always due-now).
    assert forget_watermark(config, now=now) is True
    resumed = maybe_sweep_due(config, trigger='autonomous', now=now)
    assert len(resumed) == 1
    assert MemoryStore(config).get(record.id) is None


def test_autonomous_sweep_deletes_and_audits_with_trigger(tmp_path):
    config = _config(tmp_path)
    store = MemoryStore(config)
    now = datetime(2026, 5, 22, tzinfo=UTC)
    record_id = _remember(store, 'auto forget', now=now).id
    schedule_forget(
        config,
        ForgetSelector(before=now + timedelta(minutes=1)),
        confirmation=required_confirmation_phrase(1),
        now=now,
        delay_hours=1,
    )

    due_at = now + timedelta(hours=1, seconds=1)
    assert forget_watermark(config, now=due_at) is True
    results = maybe_sweep_due(config, trigger='autonomous', now=due_at)

    assert len(results) == 1
    assert MemoryStore(config).get(record_id) is None

    executed = [r for r in _archon_rows(config) if r['kind'] == 'forget_executed']
    assert len(executed) == 1
    assert executed[0]['trigger'] == 'autonomous'

    # The audit row must VALIDATE (silent-drop guard): _append_archon_event
    # skips the write when validate_event_record returns issues.
    from daecore.observability.semconv import validate_event_record
    assert validate_event_record('archon', executed[0], file='archon.jsonl') == []


def test_operator_trigger_is_default(tmp_path):
    config = _config(tmp_path)
    store = MemoryStore(config)
    now = datetime(2026, 5, 22, tzinfo=UTC)
    _schedule_one(config, store, now=now, delay_hours=1)

    execute_due_forgets(config, now=now + timedelta(hours=1, seconds=1))
    executed = [r for r in _archon_rows(config) if r['kind'] == 'forget_executed']
    assert len(executed) == 1
    assert executed[0]['trigger'] == 'operator'


def test_cancelled_forget_not_swept(tmp_path):
    config = _config(tmp_path)
    store = MemoryStore(config)
    now = datetime(2026, 5, 22, tzinfo=UTC)
    record_id = _remember(store, 'cancel before sweep', now=now).id
    scheduled = schedule_forget(
        config,
        ForgetSelector(before=now + timedelta(minutes=1)),
        confirmation=required_confirmation_phrase(1),
        now=now,
        delay_hours=1,
    )
    cancel_forget(config, scheduled.forget_id, now=now)

    due_at = now + timedelta(hours=2)
    # A canceled op is not due; watermark stays False and sweep is a no-op.
    assert forget_watermark(config, now=due_at) is False
    assert maybe_sweep_due(config, trigger='autonomous', now=due_at) == []

    assert MemoryStore(config).get(record_id) is not None
    assert [r for r in _archon_rows(config) if r['kind'] == 'forget_executed'] == []


def test_double_invocation_idempotent(tmp_path):
    config = _config(tmp_path)
    store = MemoryStore(config)
    now = datetime(2026, 5, 22, tzinfo=UTC)
    record_id = _remember(store, 'idempotent forget', now=now).id
    schedule_forget(
        config,
        ForgetSelector(before=now + timedelta(minutes=1)),
        confirmation=required_confirmation_phrase(1),
        now=now,
        delay_hours=1,
    )

    due_at = now + timedelta(hours=1, seconds=1)
    first = maybe_sweep_due(config, trigger='autonomous', now=due_at)
    second = maybe_sweep_due(config, trigger='autonomous', now=due_at)

    assert len(first) == 1
    assert second == []  # second call: nothing due, no work
    assert MemoryStore(config).get(record_id) is None

    executed = [r for r in _archon_rows(config) if r['kind'] == 'forget_executed']
    assert len(executed) == 1  # exactly one audit row


def test_concurrent_sweeps_single_effect(tmp_path):
    """Two threads sweep the same due op -> exactly one snapshot + one audit row.

    The under-lock re-read added for the autonomous sweep is the unit under test. Before it, both
    threads read the journal pre-lock, both filtered the same op as due, and
    both could snapshot/delete -> double effect or a clobbered journal.
    """
    config = _config(tmp_path)
    store = MemoryStore(config)
    now = datetime(2026, 5, 22, tzinfo=UTC)
    record_id = _remember(store, 'race forget', now=now).id
    schedule_forget(
        config,
        ForgetSelector(before=now + timedelta(minutes=1)),
        confirmation=required_confirmation_phrase(1),
        now=now,
        delay_hours=1,
    )

    due_at = now + timedelta(hours=1, seconds=1)
    barrier = threading.Barrier(2)
    results: list[list] = []
    errors: list[BaseException] = []

    def _worker():
        try:
            barrier.wait()
            results.append(execute_due_forgets(config, now=due_at, trigger='autonomous'))
        except BaseException as exc:  # noqa: BLE001 — surfaced via errors list
            errors.append(exc)

    threads = [_authority_thread(_worker) for _ in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert errors == [], f'concurrent sweep raised: {errors}'
    # Exactly one thread did the deletion; the other saw the op already
    # 'executed' (filtered as not-due) and returned [].
    nonempty = [r for r in results if r]
    assert len(nonempty) == 1
    assert MemoryStore(config).get(record_id) is None

    executed = [r for r in _archon_rows(config) if r['kind'] == 'forget_executed']
    assert len(executed) == 1

    # Exactly one snapshot directory.
    quarantine = config.memory_root.parent / 'quarantine'
    snapshots = list(quarantine.glob('pre-forget-*')) if quarantine.exists() else []
    assert len(snapshots) == 1


def test_cancel_vs_sweep_consistent(tmp_path):
    """cancel_forget vs an autonomous sweep on a just-due op -> consistent state.

    Pre-fix, cancel_forget's whole-list write was unsynchronized against the
    under-lock sweep: a cancel that read 'pending' could clobber the sweep's
    'executed' (silent lost cancel — records gone, journal says canceled). The
    shared store lock now forces one of two CONSISTENT outcomes; the race
    winner is legitimately nondeterministic, so assert the invariant
    disjunctively, never a fixed winner.
    """
    config = _config(tmp_path)
    store = MemoryStore(config)
    now = datetime(2026, 5, 22, tzinfo=UTC)
    record_id = _remember(store, 'cancel race', now=now).id
    sched = schedule_forget(
        config,
        ForgetSelector(before=now + timedelta(minutes=1)),
        confirmation=required_confirmation_phrase(1),
        now=now,
        delay_hours=1,
    )

    due_at = now + timedelta(hours=1, seconds=1)
    barrier = threading.Barrier(2)
    cancel_outcome: list[object] = []
    sweep_results: list[list] = []
    errors: list[BaseException] = []

    def _sweep():
        try:
            barrier.wait()
            sweep_results.append(
                execute_due_forgets(config, now=due_at, trigger='autonomous')
            )
        except BaseException as exc:  # noqa: BLE001 — surfaced via errors
            errors.append(exc)

    def _cancel():
        try:
            barrier.wait()
            cancel_outcome.append(cancel_forget(config, sched.forget_id, now=due_at))
        except ForgetError as exc:
            cancel_outcome.append(exc)
        except BaseException as exc:  # noqa: BLE001 — surfaced via errors
            errors.append(exc)

    threads = [_authority_thread(_sweep), _authority_thread(_cancel)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert errors == [], f'cancel-vs-sweep raised unexpectedly: {errors}'
    final_status = list_forgets_status(config, sched.forget_id)
    executed_rows = [r for r in _archon_rows(config) if r['kind'] == 'forget_executed']
    record_present = MemoryStore(config).get(record_id) is not None
    cancel_result = cancel_outcome[0]

    if final_status == 'canceled':
        # Cancel won: record preserved, no execution audit, no swept records.
        assert record_present
        assert executed_rows == []
        assert sweep_results == [[]] or sweep_results == []
    else:
        # Sweep won: op executed, record gone, and the cancel was REJECTED with
        # an explicit error (the lost-cancel is now a raise, not silent).
        assert final_status == 'executed'
        assert not record_present
        assert len(executed_rows) == 1
        assert isinstance(cancel_result, ForgetError)


def test_schedule_vs_sweep_no_resurrection(tmp_path):
    """Scheduling a second op while a sweep executes the first -> no resurrection.

    Pre-fix, schedule_forget's whole-list append could revert a just-executed
    op to 'pending', re-arming a duplicate sweep + duplicate forget_executed
    row. The shared lock now serializes the two whole-list writes: the executed
    op stays executed (exactly one audit row) and the new op lands as pending.
    """
    config = _config(tmp_path)
    store = MemoryStore(config)
    now = datetime(2026, 5, 22, tzinfo=UTC)
    from daecore.workspace.registry import WorkspaceEntry, register_workspace
    for wsid, name in (('ws-a', 'repo-a'), ('ws-b', 'repo-b')):
        register_workspace(WorkspaceEntry(
            workspace_id=wsid, display_name=name,
            root_path=str(tmp_path / name),
        ))
    rec_a = _remember(store, 'first workspace-a', workspace_id='ws-a', now=now).id
    sched_a = schedule_forget(
        config,
        ForgetSelector(workspace='ws-a'),
        confirmation=required_confirmation_phrase(1),
        now=now,
        delay_hours=1,
    )
    # A second, distinct target so the new schedule does not overlap op A.
    _remember(store, 'second workspace-b', workspace_id='ws-b', now=now)

    due_at = now + timedelta(hours=1, seconds=1)
    barrier = threading.Barrier(2)
    sched_b_out: list[object] = []
    errors: list[BaseException] = []

    def _sweep():
        try:
            barrier.wait()
            execute_due_forgets(config, now=due_at, trigger='autonomous')
        except BaseException as exc:  # noqa: BLE001 — surfaced via errors
            errors.append(exc)

    def _schedule_b():
        try:
            barrier.wait()
            sched_b_out.append(
                schedule_forget(
                    config,
                    ForgetSelector(workspace='ws-b'),
                    confirmation=required_confirmation_phrase(1),
                    now=due_at,
                    delay_hours=1,
                )
            )
        except BaseException as exc:  # noqa: BLE001 — surfaced via errors
            errors.append(exc)

    threads = [_authority_thread(_sweep), _authority_thread(_schedule_b)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert errors == [], f'schedule-vs-sweep raised unexpectedly: {errors}'
    # Op A stays executed (never reverted to pending) with exactly one audit row.
    assert list_forgets_status(config, sched_a.forget_id) == 'executed'
    assert MemoryStore(config).get(rec_a) is None
    executed_rows = [r for r in _archon_rows(config) if r['kind'] == 'forget_executed']
    assert len(executed_rows) == 1
    # The newly scheduled op B survived the race as a pending journal entry.
    assert len(sched_b_out) == 1
    sched_b = sched_b_out[0]
    assert list_forgets_status(config, sched_b.forget_id) == 'pending'


def test_mcp_throttle_fires_once_per_window(tmp_path):
    """The in-process throttle gates the entry check to one real check/window."""
    _reset_entry_throttle_for_tests()
    config = _config(tmp_path)
    store = MemoryStore(config)
    now = datetime(2026, 5, 22, tzinfo=UTC)
    record_id = _remember(store, 'throttled forget', now=now).id
    schedule_forget(
        config,
        ForgetSelector(before=now + timedelta(minutes=1)),
        confirmation=required_confirmation_phrase(1),
        now=now,
        delay_hours=1,
    )

    due_at = now + timedelta(hours=1, seconds=1)
    # First call passes the throttle and sweeps.
    first = maybe_sweep_due(config, trigger='autonomous', throttle_seconds=60.0, now=due_at)
    # Second call within the window is throttled -> no-op even though the
    # watermark would otherwise be due (if anything remained).
    second = maybe_sweep_due(config, trigger='autonomous', throttle_seconds=60.0, now=due_at)

    assert len(first) == 1
    assert second == []
    assert MemoryStore(config).get(record_id) is None
    _reset_entry_throttle_for_tests()


# Helper used above; kept at module scope so the import block stays tidy.
def list_forgets_status(config, forget_id: str) -> str:
    from daecore.memory.forget import list_forgets

    for op in list_forgets(config, include_completed=True):
        if op.forget_id == forget_id:
            return op.status
    raise AssertionError(f'forget {forget_id} not found')


import pytest  # noqa: E402


@pytest.fixture(autouse=True)
def _ambient_operation_authority(forget_executor_authority):
    """Run every test in this module under the registered production
    capability for the surfaces it drives; direct backend and protocol
    writes are guarded and refuse without an admitted operation."""
    yield
