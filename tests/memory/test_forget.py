"""Operator forget protocol behavior for generated-memory records."""
from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import pytest

from daecore.memory import MemoryStore
from daecore.memory.forget import (
    ForgetError,
    ForgetSelector,
    cancel_forget,
    execute_due_forgets,
    list_forgets,
    plan_forget,
    recover_forget_snapshot,
    required_confirmation_phrase,
    schedule_forget,
)


def _config(root):
    return SimpleNamespace(
        repo_root=root / 'project',
        memory_root=root / 'home' / 'memory',
    )


def _remember(store: MemoryStore, content: str, *, scope: str, now: datetime):
    return store.remember(
        content,
        types=['observation'],
        scope=scope,
        now=now,
    )


def test_plan_forget_matches_scope_and_migration_alternate_scopes(tmp_path):
    config = _config(tmp_path)
    store = MemoryStore(config)
    now = datetime(2026, 5, 22, tzinfo=UTC)
    old = _remember(store, 'old scope', scope='old', now=now)
    alternate = _remember(store, 'alternate scope', scope='new', now=now)
    alternate.metadata['migration_alternate_scopes'] = ['old']
    store.save_record(alternate)
    _remember(store, 'new scope', scope='new', now=now)

    plan = plan_forget(config, ForgetSelector(scope='old'))

    assert plan.record_count == 2
    assert set(plan.record_ids) == {old.id, alternate.id}
    assert plan.confirmation_phrase == required_confirmation_phrase(2)


def test_plan_forget_before_defaults_to_created_at(tmp_path):
    config = _config(tmp_path)
    store = MemoryStore(config)
    old = _remember(
        store,
        'old memory',
        scope='repo',
        now=datetime(2024, 1, 1, tzinfo=UTC),
    )
    _remember(
        store,
        'new memory',
        scope='repo',
        now=datetime(2026, 1, 1, tzinfo=UTC),
    )

    plan = plan_forget(config, ForgetSelector(before='2025-01-01'))

    assert plan.record_ids == [old.id]


def test_plan_forget_all_uses_full_reset_confirmation(tmp_path):
    config = _config(tmp_path)
    store = MemoryStore(config)
    now = datetime(2026, 5, 22, tzinfo=UTC)
    _remember(store, 'first memory', scope='repo', now=now)
    _remember(store, 'second memory', scope='other', now=now)

    plan = plan_forget(config, ForgetSelector(all_records=True))

    assert plan.record_count == 2
    assert plan.confirmation_phrase == required_confirmation_phrase(
        2,
        all_records=True,
    )


def test_schedule_forget_requires_matching_confirmation_and_writes_audit(tmp_path):
    config = _config(tmp_path)
    store = MemoryStore(config)
    now = datetime(2026, 5, 22, 12, tzinfo=UTC)
    _remember(store, 'scoped memory', scope='repo', now=now)

    with pytest.raises(ForgetError, match='confirmation did not match'):
        schedule_forget(
            config,
            ForgetSelector(scope='repo'),
            confirmation='wrong',
            now=now,
        )

    result = schedule_forget(
        config,
        ForgetSelector(scope='repo'),
        confirmation=required_confirmation_phrase(1),
        now=now,
        delay_hours=0,
    )

    assert result.forget_id.startswith('fg_')
    assert result.record_count == 1
    assert result.execute_after == now + timedelta(hours=1)
    assert result.recovery_expires_at == now + timedelta(hours=1, days=30)
    pending = list_forgets(config)
    assert [item.forget_id for item in pending] == [result.forget_id]

    archon = config.memory_root.parent / 'archon.jsonl'
    kinds = [
        json.loads(line)['kind']
        for line in archon.read_text(encoding='utf-8').splitlines()
    ]
    assert kinds == ['forget_requested', 'forget_confirmed']


def test_forget_retry_redeletes_rule_stats_after_records_committed(tmp_path, monkeypatch):
    """Regression: if the procedural-stats cascade fails AFTER the record
    deletion commits, the retry must still delete stats for the operation's
    record_ids — not recompute an empty set from the already-gone records and
    orphan the procedural_rule_stats row past a completed privacy forget.

    The JSONL backend has no stats cascade, so a recording delete_rule_stats is
    patched onto it to exercise the forget retry logic directly.
    """
    config = _config(tmp_path)
    store = MemoryStore(config)
    now = datetime(2026, 5, 22, tzinfo=UTC)
    rule = store.remember(
        'fire when editing the ledger',
        types=['rule'],
        scope='repo',
        now=now,
        memory_kind='procedural',
        trigger_condition={'zone_match': ['ledger']},
    )
    schedule_forget(
        config,
        ForgetSelector(scope='repo'),
        confirmation=required_confirmation_phrase(1),
        now=now,
        delay_hours=0,
    )

    calls: list[set] = []
    state = {'fail_next': True}

    def _fake_delete_rule_stats(self, ids):
        calls.append(set(ids))
        if state['fail_next']:
            state['fail_next'] = False
            raise RuntimeError('injected stats-delete failure')

    monkeypatch.setattr(
        type(store._backend), 'delete_rule_stats', _fake_delete_rule_stats, raising=False,
    )

    due = now + timedelta(hours=1, seconds=1)
    # First attempt: records commit, then the stats delete fails → op retryable.
    with pytest.raises(RuntimeError, match='injected stats-delete failure'):
        execute_due_forgets(config, now=due)
    assert MemoryStore(config).get(rule.id) is None  # records already committed-gone

    # Retry: the stats cascade must re-target the operation's record_ids even
    # though the records are gone (old code recomputed an empty set and skipped).
    execute_due_forgets(config, now=due + timedelta(seconds=1))
    assert len(calls) == 2, 'retry did not re-attempt stats deletion'
    assert rule.id in calls[1], 'retry deleted stats for an empty / wrong id set'


def test_forget_batch_retry_redeletes_all_ops_stats_not_just_the_last(tmp_path, monkeypatch):
    """Multi-op regression: with two due forget operations, a later op's
    whole-list operations flush must not persist an earlier op's 'executed' to
    disk before the batch record + stats writes commit. If it does, a stats
    failure excludes the earlier op from retry (its status is already 'executed')
    and orphans its stats permanently. The executed flip is deferred until
    records + stats are durable, so on a failure BOTH ops stay re-runnable and
    the retry re-deletes BOTH ops' stats — not just the last op's.
    """
    config = _config(tmp_path)
    store = MemoryStore(config)
    now = datetime(2026, 5, 22, tzinfo=UTC)
    rule_a = store.remember('rule a', types=['rule'], scope='scopeA', now=now,
                            memory_kind='procedural', trigger_condition={'zone_match': ['ledger']})
    rule_b = store.remember('rule b', types=['rule'], scope='scopeB', now=now,
                            memory_kind='procedural', trigger_condition={'zone_match': ['auth']})
    schedule_forget(config, ForgetSelector(scope='scopeA'),
                    confirmation=required_confirmation_phrase(1), now=now, delay_hours=0)
    schedule_forget(config, ForgetSelector(scope='scopeB'),
                    confirmation=required_confirmation_phrase(1), now=now, delay_hours=0)

    calls: list[set] = []
    state = {'fail_next': True}

    def _fake_delete_rule_stats(self, ids):
        calls.append(set(ids))
        if state['fail_next']:
            state['fail_next'] = False
            raise RuntimeError('injected stats-delete failure')

    monkeypatch.setattr(
        type(store._backend), 'delete_rule_stats', _fake_delete_rule_stats, raising=False,
    )

    due = now + timedelta(hours=1, seconds=1)
    with pytest.raises(RuntimeError, match='injected stats-delete failure'):
        execute_due_forgets(config, now=due)

    # Retry: the stats cascade must re-target BOTH ops' record ids. On the old
    # in-loop-flip code the earlier op leaked to 'executed' and was dropped from
    # retry, so calls[1] would contain only the last op's id.
    execute_due_forgets(config, now=due + timedelta(seconds=1))
    assert len(calls) == 2, 'retry did not re-attempt the stats cascade'
    assert {rule_a.id, rule_b.id} <= calls[1], f'retry missed an op: {calls[1]}'
    assert MemoryStore(config).get(rule_a.id) is None
    assert MemoryStore(config).get(rule_b.id) is None


def test_cancel_forget_marks_pending_operation_canceled(tmp_path):
    config = _config(tmp_path)
    store = MemoryStore(config)
    now = datetime(2026, 5, 22, tzinfo=UTC)
    _remember(store, 'cancel me', scope='repo', now=now)
    scheduled = schedule_forget(
        config,
        ForgetSelector(scope='repo'),
        confirmation=required_confirmation_phrase(1),
        now=now,
    )

    canceled = cancel_forget(config, scheduled.forget_id, now=now)

    assert canceled.status == 'canceled'
    assert list_forgets(config) == []
    assert list_forgets(config, include_completed=True)[0].status == 'canceled'


def test_execute_due_forgets_creates_snapshot_removes_records_and_recover_restores(tmp_path):
    config = _config(tmp_path)
    store = MemoryStore(config)
    now = datetime(2026, 5, 22, tzinfo=UTC)
    first = _remember(store, 'forget first', scope='repo', now=now)
    second = _remember(store, 'forget second', scope='repo', now=now)
    keep = _remember(store, 'keep me', scope='other', now=now)
    store.reinforce_edges([first.id, second.id])
    scheduled = schedule_forget(
        config,
        ForgetSelector(scope='repo'),
        confirmation=required_confirmation_phrase(2),
        now=now,
        delay_hours=1,
    )

    early = execute_due_forgets(config, now=now + timedelta(minutes=30))
    assert early == []
    assert store.get(first.id) is not None

    executed = execute_due_forgets(config, now=now + timedelta(hours=1, seconds=1))

    assert [item.forget_id for item in executed] == [scheduled.forget_id]
    snapshot = executed[0].snapshot_path
    assert snapshot is not None
    assert (snapshot / 'manifest.json').exists()
    assert store.get(first.id) is None
    assert store.get(second.id) is None
    assert store.get(keep.id) is not None
    assert store.list_edges() == []

    recovered = recover_forget_snapshot(config, snapshot, now=now + timedelta(days=10))

    assert recovered.records_recovered == 2
    assert MemoryStore(config).get(first.id) is not None
    assert MemoryStore(config).get(second.id) is not None
    assert MemoryStore(config).get(keep.id) is not None
    assert len(MemoryStore(config).list_edges()) == 1


def test_execute_due_forgets_does_not_delete_until_executing_state_is_persisted(
    monkeypatch,
    tmp_path,
):
    import daecore.memory.forget as forget_mod

    config = _config(tmp_path)
    store = MemoryStore(config)
    now = datetime(2026, 5, 22, tzinfo=UTC)
    record = _remember(store, 'journal before delete', scope='repo', now=now)
    schedule_forget(
        config,
        ForgetSelector(scope='repo'),
        confirmation=required_confirmation_phrase(1),
        now=now,
        delay_hours=1,
    )
    original_write = forget_mod._write_operations

    def _fail_executing(config_arg, operations):
        if any(operation.status == 'executing' for operation in operations):
            raise OSError('simulated operation-log failure')
        return original_write(config_arg, operations)

    monkeypatch.setattr(forget_mod, '_write_operations', _fail_executing)

    with pytest.raises(OSError, match='simulated operation-log failure'):
        execute_due_forgets(config, now=now + timedelta(hours=2))

    assert MemoryStore(config).get(record.id) is not None
    assert list_forgets(config, include_completed=True)[0].status == 'pending'


def test_execute_due_forgets_resumes_interrupted_executing_operation(
    monkeypatch,
    tmp_path,
):
    import daecore.memory.forget as forget_mod

    config = _config(tmp_path)
    store = MemoryStore(config)
    now = datetime(2026, 5, 22, tzinfo=UTC)
    record = _remember(store, 'resume final status', scope='repo', now=now)
    scheduled = schedule_forget(
        config,
        ForgetSelector(scope='repo'),
        confirmation=required_confirmation_phrase(1),
        now=now,
        delay_hours=1,
    )
    original_write = forget_mod._write_operations

    def _fail_executed(config_arg, operations):
        if any(operation.status == 'executed' for operation in operations):
            raise OSError('simulated final operation-log failure')
        return original_write(config_arg, operations)

    monkeypatch.setattr(forget_mod, '_write_operations', _fail_executed)

    with pytest.raises(OSError, match='simulated final operation-log failure'):
        execute_due_forgets(config, now=now + timedelta(hours=2))

    operation = list_forgets(config, include_completed=True)[0]
    assert operation.status == 'executing'
    assert operation.snapshot_path is not None
    assert operation.snapshot_path.exists()
    assert MemoryStore(config).get(record.id) is None

    monkeypatch.setattr(forget_mod, '_write_operations', original_write)
    resumed = execute_due_forgets(config, now=now + timedelta(hours=2, seconds=1))

    assert [item.forget_id for item in resumed] == [scheduled.forget_id]
    assert resumed[0].snapshot_path == operation.snapshot_path
    completed = list_forgets(config, include_completed=True)[0]
    assert completed.status == 'executed'
    assert completed.snapshot_path == operation.snapshot_path


def test_recover_refuses_expired_snapshot(tmp_path):
    config = _config(tmp_path)
    store = MemoryStore(config)
    now = datetime(2026, 5, 22, tzinfo=UTC)
    _remember(store, 'expire snapshot', scope='repo', now=now)
    schedule_forget(
        config,
        ForgetSelector(scope='repo'),
        confirmation=required_confirmation_phrase(1),
        now=now,
        delay_hours=1,
    )
    executed = execute_due_forgets(config, now=now + timedelta(hours=1, seconds=1))[0]

    with pytest.raises(ForgetError, match='snapshot expired'):
        recover_forget_snapshot(
            config,
            executed.snapshot_path,
            now=now + timedelta(days=32),
        )
