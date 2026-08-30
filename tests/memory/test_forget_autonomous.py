"""Synchronous erasure admission on normal store activity."""
from __future__ import annotations

from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import pytest

from daecore.memory.forget import (
    find_request,
    maybe_sweep_due,
    plan_forget,
    schedule_forget,
)
from daecore.memory.store import MemoryStore

_NOW = datetime(2026, 8, 29, 12, tzinfo=UTC)


@pytest.fixture(autouse=True)
def _freeze_forget_clock(monkeypatch):
    monkeypatch.setattr('daecore.memory.forget._utc_now', lambda: _NOW)


def _config(root):
    return SimpleNamespace(
        repo_root=root / 'project',
        memory_root=root / 'home' / 'memory',
    )


def _schedule_due(config, store, content='due memory'):
    record = store.remember(content, now=_NOW - timedelta(days=3)).record
    request = schedule_forget(
        config,
        plan_forget(config, reference=record.id),
        now=_NOW - timedelta(days=2),
    )
    return request, record


def test_opening_a_live_store_converges_due_erasure_before_return(tmp_path):
    config = _config(tmp_path)
    first = MemoryStore(config)
    request, record = _schedule_due(config, first)
    first.close()

    reopened = MemoryStore(config)

    assert reopened.get(record.id) is None
    assert find_request(config, request.request_id).status == 'completed'


def test_autonomous_sweep_is_synchronous_and_returns_the_commit(tmp_path):
    config = _config(tmp_path)
    store = MemoryStore(config)
    request, record = _schedule_due(config, store)

    results = maybe_sweep_due(config, store_factory=lambda: store)

    assert [result.request_id for result in results] == [request.request_id]
    assert store.get(record.id) is None


def test_future_request_does_not_open_a_second_store(tmp_path):
    config = _config(tmp_path)
    store = MemoryStore(config)
    record = store.remember('future memory', now=_NOW).record
    schedule_forget(
        config, plan_forget(config, reference=record.id), now=_NOW,
    )

    def _must_not_open():
        raise AssertionError('future request should stop at encrypted watermark')

    assert maybe_sweep_due(
        config, now=_NOW, store_factory=_must_not_open,
    ) == []


def test_future_request_does_not_hide_pending_projection_rows(tmp_path):
    config = _config(tmp_path)
    store = MemoryStore(config)
    record = store.remember('visible until erasure commits', now=_NOW).record
    schedule_forget(
        config, plan_forget(config, reference=record.id), now=_NOW,
    )

    pending = {item.id for item in store.pending_projection_records()}

    assert record.id in pending


def test_future_request_does_not_require_mutation_admission(
    tmp_path, monkeypatch,
):
    from daecore.memory import forget

    config = _config(tmp_path)
    first = MemoryStore(config)
    record = first.remember('future read remains available', now=_NOW).record
    schedule_forget(
        config, plan_forget(config, reference=record.id), now=_NOW,
    )
    first.close()

    def _must_not_admit():
        raise AssertionError('a future request needs no canonical mutation')

    monkeypatch.setattr(forget, 'due_forget_mutation_unit', _must_not_admit)
    reopened = MemoryStore(config)
    try:
        assert reopened.get(record.id) is not None
    finally:
        reopened.close()


@pytest.fixture(autouse=True)
def _ambient_operation_authority():
    from daecore.operations.contract import Initiator
    from daecore.operations.runtime import operation_scope

    with operation_scope(
        'daecore.background.due_forget_sweep',
        initiator=Initiator.SCHEDULER,
    ):
        yield
