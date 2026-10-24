"""Synchronous erasure admission on normal store activity."""
from __future__ import annotations

import os
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import pytest

from daecore.memory.forget import find_request, maybe_sweep_due, plan_forget, schedule_forget
from daecore.memory.store import MemoryStore

pytestmark = pytest.mark.usefixtures('frozen_forget_clock', 'forget_executor_authority')

_NOW = datetime(2026, 8, 29, 12, tzinfo=UTC)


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


@pytest.mark.skipif(os.name != 'nt', reason='Windows file replacement requires closed database handles')
def test_failed_store_open_releases_handles_before_rollback(tmp_path, monkeypatch):
    from daecore.memory.canonical.erasure_ledger import ErasureAuthority
    from daecore.memory.canonical.errors import MemoryStoreWriteError

    config = _config(tmp_path)
    monkeypatch.setenv('DAECORE_HOME', str(config.memory_root.parent))
    first = MemoryStore(config)
    request, record = _schedule_due(config, first)
    path = first.backend.store_path
    first.close()
    # Model a retained older store beside the independently permanent ledger.
    with ErasureAuthority.open(config.memory_root.parent, key_config=config) as ledger:
        ledger.begin_execution(request.request_id, at=_NOW)
        ledger.complete_request(request.request_id, at=_NOW)
    sentinel = config.memory_root.parent / 'disabled'
    sentinel.write_text('paused', encoding='utf-8')
    with pytest.raises(MemoryStoreWriteError, match='mutation is paused') as failed:
        MemoryStore(config, create=False)
    # Keep the original traceback alive, just as the updater does during
    # compensation. A leaked connection makes either rename fail on Windows.
    assert failed.value.__traceback__ is not None
    moved = path.with_name('rollback-copy.enc')
    path.rename(moved)
    moved.rename(path)
    sentinel.unlink()
    recovered = MemoryStore(config, create=False)
    try:
        assert recovered.get(record.id) is None
        assert recovered.backend.erasure_generation_floor() == 1
    finally:
        recovered.close()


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

    pending = {item.record.id for item in store.pending_projection_observations()}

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
