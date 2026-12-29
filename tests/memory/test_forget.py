"""Delayed final erasure through its current encrypted state machine."""
from __future__ import annotations

import os
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import pytest

from daecore.memory.canonical.erasure_ledger import ErasureAuthority, erasure_ledger_path
from daecore.memory.erasure_selection import ForgetError
from daecore.memory.forget import (
    FORGET_DELAY,
    erasure_convergence_required,
    execute_due_forgets,
    find_request,
    forget_watermark,
    list_requests,
    plan_forget,
    schedule_forget,
    undo_forget,
)
from daecore.memory.records.authorship import MemoryAuthor
from daecore.memory.store import MemoryStore
from tests._helpers.erasure import full_ledger_checks

pytestmark = pytest.mark.usefixtures('frozen_forget_clock', 'forget_executor_authority')

_NOW = datetime(2026, 8, 29, 12, tzinfo=UTC)
_DUE = _NOW + FORGET_DELAY + timedelta(seconds=1)


def _config(root):
    return SimpleNamespace(
        repo_root=root / 'project',
        memory_root=root / 'home' / 'memory',
    )


def _remember(store, content, *, now=_NOW, **kwargs):
    return store.remember(content, now=now, **kwargs).record


def _schedule(config, store, content='erase me'):
    record = _remember(store, content)
    request = schedule_forget(
        config, plan_forget(config, reference=record.id), now=_NOW,
    )
    return request, record


def test_schedule_is_encrypted_and_waits_the_fixed_delay(tmp_path):
    config = _config(tmp_path)
    store = MemoryStore(config)
    request, record = _schedule(config, store)

    assert request.execute_after == _NOW + FORGET_DELAY
    assert find_request(config, request.request_id).status == 'pending'
    assert not (config.memory_root.parent / 'forget').exists()
    assert not (config.memory_root.parent / 'audit.jsonl').exists()
    raw = erasure_ledger_path(config.memory_root.parent).read_bytes()
    assert record.id.encode() not in raw
    assert record.incarnation_id.encode() not in raw


def test_undo_is_available_until_execution_begins(tmp_path):
    config = _config(tmp_path)
    store = MemoryStore(config)
    request, record = _schedule(config, store)

    undone = undo_forget(config, request.request_id, now=_NOW)
    assert undone.status == 'undone'
    assert list_requests(config) == []
    assert store.get(record.id) is not None


def test_due_execution_deletes_the_exact_incarnation(tmp_path):
    config = _config(tmp_path)
    store = MemoryStore(config)
    request, record = _schedule(config, store)

    assert not forget_watermark(config, now=_NOW)
    result = execute_due_forgets(config, now=_DUE, store=store)

    assert [item.request_id for item in result] == [request.request_id]
    assert store.get(record.id) is None
    assert find_request(config, request.request_id).status == 'completed'
    with ErasureAuthority.open(
        config.memory_root.parent, key_config=config,
    ) as authority:
        assert authority.generation() == 1
        # One exact-incarnation marker and one identity marker per target.
        assert authority.marker_count() == 2
    assert store.database.erasure_generation_floor() == 1


def test_every_call_reads_the_live_forget_state_and_checks_an_unchanged_ledger_once(tmp_path, monkeypatch):
    from daecore.memory.publication import current_stamp, preparation_scope

    config = _config(tmp_path)
    store = MemoryStore(config)
    _schedule(config, store)
    assert execute_due_forgets(config, now=_DUE, store=store)
    store.close()
    full_checks = full_ledger_checks(monkeypatch)

    def call(at=_NOW):
        owed = erasure_convergence_required(config, store=store, now=at)
        if not owed:
            with preparation_scope(config, store):
                pass
        return owed

    assert not call()
    full_checks.clear()
    assert not call() and not call()
    assert full_checks == [], 'a call made the full check of a ledger that had not changed'
    # Time alone makes the next request due, and another connection can start it early.
    request, _record = _schedule(config, store, 'erase me too')
    assert not call() and call(_DUE + FORGET_DELAY)
    with preparation_scope(config, store):
        prepared = current_stamp()
    assert prepared.is_current()
    with ErasureAuthority.open(config.memory_root.parent, key_config=config) as writer:
        writer.begin_execution(request.request_id, at=_DUE + FORGET_DELAY)
    assert call() and forget_watermark(config, now=_NOW)
    with pytest.raises(RuntimeError, match='need recovery'):
        prepared.is_current()
    store.close()


def test_a_missing_or_older_ledger_refuses_after_it_was_proven(tmp_path):
    config = _config(tmp_path)
    store = MemoryStore(config)
    _schedule(config, store)
    ledger = erasure_ledger_path(config.memory_root.parent)
    earlier = tmp_path / 'earlier.enc'
    with ErasureAuthority.open(config.memory_root.parent, key_config=config) as writer:
        writer._conn.execute('PRAGMA wal_checkpoint(TRUNCATE)')
    earlier.write_bytes(ledger.read_bytes())
    assert execute_due_forgets(config, now=_DUE, store=store)
    assert not erasure_convergence_required(config, store=store, now=_NOW)
    if os.name == 'nt':
        store.database.ledger.close()  # Windows keeps an open file in place.
    for sidecar in ('-wal', '-shm'):
        ledger.with_name(ledger.name + sidecar).unlink(missing_ok=True)
    ledger.unlink()
    with pytest.raises(ForgetError, match='missing'):
        erasure_convergence_required(config, store=store, now=_NOW)
    earlier.replace(ledger)
    with pytest.raises(ForgetError, match='rolled back or replaced'):
        erasure_convergence_required(config, store=store, now=_NOW)
    store.close()


def test_completed_ledger_read_does_not_request_another_mutation(tmp_path):
    config = _config(tmp_path)
    store = MemoryStore(config)
    _schedule(config, store)
    assert execute_due_forgets(config, now=_DUE, store=store)
    store.close()
    assert not forget_watermark(config, now=_DUE)
    assert not forget_watermark(config, now=_DUE)


def test_retry_cannot_delete_a_new_incarnation_with_the_same_content(
    tmp_path, monkeypatch,
):
    config = _config(tmp_path)
    store = MemoryStore(config)
    request, historical = _schedule(config, store, 'same text later')
    original_complete = ErasureAuthority.complete_request

    def _fail_once(self, request_id, *, at):
        raise OSError('simulated receipt commit interruption')

    monkeypatch.setattr(ErasureAuthority, 'complete_request', _fail_once)
    assert execute_due_forgets(config, now=_DUE, store=store) == []
    assert store.get(historical.id) is None
    assert find_request(config, request.request_id).status == 'executing'

    recreated = _remember(
        store, 'same text later', now=_DUE + timedelta(hours=1),
    )
    assert recreated.id == historical.id
    assert recreated.incarnation_id != historical.incarnation_id

    monkeypatch.setattr(ErasureAuthority, 'complete_request', original_complete)
    execute_due_forgets(
        config, now=_DUE + timedelta(hours=2), store=store,
    )
    assert store.get(recreated.id).incarnation_id == recreated.incarnation_id
    assert find_request(config, request.request_id).status == 'completed'


def test_keyboard_interrupt_propagates_and_leaves_a_retryable_request(
    tmp_path, monkeypatch,
):
    from tests._helpers.sql_faults import fail_after_write

    config = _config(tmp_path)
    store = MemoryStore(config)
    request, _record = _schedule(config, store, 'interrupt me')

    fail_after_write(monkeypatch, store.database,
                     matches=lambda sql, _params: sql.startswith('DELETE FROM records '),
                     error=KeyboardInterrupt())
    with pytest.raises(KeyboardInterrupt):
        execute_due_forgets(config, now=_DUE, store=store)

    assert find_request(config, request.request_id).status == 'executing'
    assert store.get(_record.id) is not None


def test_plan_is_revalidated_after_approval(tmp_path):
    config = _config(tmp_path)
    store = MemoryStore(config)
    record = _remember(store, 'approval target')
    plan = plan_forget(config, reference=record.id)
    store.database._connection().execute(
        'UPDATE records SET incarnation_id = ? WHERE id = ?',
        ('f' * 64, record.id),
    )
    store.database._connection().commit()

    with pytest.raises(ForgetError, match='changed after approval'):
        schedule_forget(config, plan, now=_NOW)


def test_request_ids_reject_path_traversal_before_any_lookup(tmp_path):
    config = _config(tmp_path)
    with pytest.raises(ForgetError, match='is not a forget request id'):
        undo_forget(config, '../../../victim', now=_NOW)


def test_identical_open_request_is_not_queued_twice(tmp_path):
    config = _config(tmp_path)
    store = MemoryStore(config)
    record = _remember(store, 'one pending request')
    plan = plan_forget(config, reference=record.id)
    schedule_forget(config, plan, now=_NOW)

    with pytest.raises(ForgetError, match='already owns'):
        schedule_forget(config, plan, now=_NOW)


def test_workspace_plan_includes_attributable_quarantined_records(
    tmp_path, monkeypatch,
):
    import json

    from daecore.memory.canonical.record_holds import PayloadFailure, create_hold
    from daecore.schema_versions import MEMORY_SCHEMA_VERSION
    from daecore.workspace.registry import Registry, WorkspaceEntry

    config = _config(tmp_path)
    store = MemoryStore(config)
    record = _remember(
        store,
        'held but still attributable',
        author=MemoryAuthor(workspace_id='ws-alpha'),
    )
    conn = store.database._connection()
    payload = json.loads(conn.execute(
        'SELECT payload FROM records WHERE id = ?', (record.id,),
    ).fetchone()['payload'])
    payload['schema_version'] = -1
    raw_payload = json.dumps(payload, sort_keys=True)
    conn.execute(
        'UPDATE records SET payload = ? WHERE id = ?',
        (raw_payload, record.id),
    )
    assert create_hold(
        conn,
        record_id=record.id,
        raw_payload=raw_payload,
        failure=PayloadFailure('test_quarantine', MEMORY_SCHEMA_VERSION),
        current_runtime_identity='test-runtime',
    )
    conn.commit()
    monkeypatch.setattr(
        'daecore.workspace.registry.load_registry',
        lambda: Registry(workspaces=(WorkspaceEntry('ws-alpha', 'alpha', str(tmp_path)),)),
    )

    plan = plan_forget(config, workspace='alpha')

    assert plan.record_ids == (record.id,)
    assert plan.quarantined_count == 1
    assert plan.unattributable_held_count == 0


def test_workspace_erasure_leaves_a_memory_saved_from_no_workspace(tmp_path, monkeypatch):
    from daecore.workspace.registry import Registry, WorkspaceEntry

    config = _config(tmp_path)
    store = MemoryStore(config)
    attributed = _remember(store, 'saved from the checkout', author=MemoryAuthor(workspace_id='ws-alpha'))
    _remember(store, 'saved from an unregistered worktree')
    monkeypatch.setattr(
        'daecore.workspace.registry.load_registry',
        lambda: Registry(workspaces=(WorkspaceEntry('ws-alpha', 'alpha', str(tmp_path)),)),
    )

    assert plan_forget(config, workspace='alpha').record_ids == (attributed.id,)
