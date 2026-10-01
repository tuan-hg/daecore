"""Delayed final erasure through its current encrypted state machine."""
from __future__ import annotations

from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import pytest

from daecore.memory.canonical.erasure_ledger import ErasureAuthority, erasure_ledger_path
from daecore.memory.forget import (
    FORGET_DELAY,
    ForgetError,
    execute_due_forgets,
    find_request,
    forget_watermark,
    list_requests,
    plan_forget,
    schedule_forget,
    undo_forget,
)
from daecore.memory.store import MemoryStore

_NOW = datetime(2026, 8, 29, 12, tzinfo=UTC)
_DUE = _NOW + FORGET_DELAY + timedelta(seconds=1)


@pytest.fixture(autouse=True)
def _freeze_forget_clock(monkeypatch):
    monkeypatch.setattr('daecore.memory.forget._utc_now', lambda: _NOW)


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
    assert store.backend.erasure_generation_floor() == 1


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
    config = _config(tmp_path)
    store = MemoryStore(config)
    request, _record = _schedule(config, store, 'interrupt me')

    def _interrupt(*_args, **_kwargs):
        raise KeyboardInterrupt

    monkeypatch.setattr(store.backend, 'commit_erasure', _interrupt)
    with pytest.raises(KeyboardInterrupt):
        execute_due_forgets(config, now=_DUE, store=store)

    assert find_request(config, request.request_id).status == 'executing'


def test_plan_is_revalidated_after_approval(tmp_path):
    config = _config(tmp_path)
    store = MemoryStore(config)
    record = _remember(store, 'approval target')
    plan = plan_forget(config, reference=record.id)
    store.backend._connection().execute(
        'UPDATE records SET incarnation_id = ? WHERE id = ?',
        ('f' * 64, record.id),
    )
    store.backend._connection().commit()

    with pytest.raises(ForgetError, match='changed after approval'):
        schedule_forget(config, plan, now=_NOW)


def test_request_ids_reject_path_traversal_before_any_lookup(tmp_path):
    config = _config(tmp_path)
    with pytest.raises(ForgetError, match='invalid forget request id'):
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

    from daecore.memory import forget
    from daecore.memory.canonical.record_holds import PayloadFailure, create_hold
    from daecore.schema_versions import MEMORY_SCHEMA_VERSION

    config = _config(tmp_path)
    store = MemoryStore(config)
    record = _remember(
        store,
        'held but still attributable',
        workspace_id='ws-alpha',
    )
    conn = store.backend._connection()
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
        forget,
        '_resolve_workspace_selector',
        lambda _token: ('ws-alpha', 'alpha'),
    )

    plan = plan_forget(config, workspace='alpha')

    assert plan.record_ids == (record.id,)
    assert plan.quarantined_count == 1
    assert plan.unattributable_held_count == 0


@pytest.fixture(autouse=True)
def _ambient_operation_authority():
    from daecore.operations.contract import Initiator
    from daecore.operations.runtime import operation_scope

    with operation_scope(
        'daecore.background.due_forget_sweep',
        initiator=Initiator.SCHEDULER,
    ):
        yield
