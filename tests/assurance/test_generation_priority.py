"""The internal monitor prioritizes new generations without starving other checks."""
from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import pytest

from daecore.assurance.monitoring import AssuranceMonitor
from daecore.assurance.providers import ProviderRegistry
from daecore.assurance_runtime.builtin import build_builtin_catalog
from daecore.retrieval.assurance_provider.index_check import RetrievalProvider
from daecore.retrieval.assurance_provider.inspection import RetrievalInspection
from daecore.storage.index.pointer import generation_path, pointer_path, read_pointer
from daecore.storage.meta_store import open_meta_store


@pytest.fixture
def evidence(tmp_path, canonical_store_authority):
    now = [datetime(2026, 9, 29, 12, tzinfo=UTC)]
    base = tmp_path / "index.db"
    failed = [False]
    calls = []

    def publish(generation):
        target = generation_path(base, generation)
        target.write_bytes(b"generation metadata fixture; no provider may open it")
        pointer_path(base).write_text(json.dumps({
            "schema": 1, "generation": generation, "filename": target.name,
            "created_at": now[0].timestamp(),
        }), encoding="utf-8")

    def inspect():
        pointer = read_pointer(base)
        generation = pointer.generation if pointer else None
        calls.append(generation)
        return RetrievalInspection(present=pointer is not None, generation=generation,
                                   authority_hash_faults=int(failed[0]))

    publish(1)
    store = open_meta_store(tmp_path, b"m" * 32)
    try:
        catalog = build_builtin_catalog()
        provider = RetrievalProvider(SimpleNamespace(index_path=base), b"m" * 32,
                                     workspace_count=1, inspector=inspect,
                                     clock=lambda: now[0])
        ledger = store.assurance_ledger()
        monitor = AssuranceMonitor(catalog, ProviderRegistry((provider,)), ledger,
                                   clock=lambda: now[0])

        yield SimpleNamespace(now=now, base=base, failed=failed, calls=calls,
                              publish=publish, ledger=ledger, monitor=monitor,
                              store_path=store.store_path, provider=provider)
    finally:
        store.close()


def test_continuous_replacements_do_not_starve_other_due_checks(evidence):
    evidence.monitor.run_health("index.retrieval.health")
    chosen = []
    for generation in range(2, 14):
        evidence.now[0] += timedelta(seconds=5)
        evidence.publish(generation)
        chosen.append(evidence.monitor.run_due(budget_seconds=0)[0].health_id)
    assert chosen[0] == "index.retrieval.health"
    assert chosen[::2] == ["index.retrieval.health"] * 6
    assert all(health_id != "index.retrieval.health" for health_id in chosen[1::2])


def test_startup_batch_does_not_leave_recheck_priority_throttled(evidence):
    evidence.monitor.run_health("index.retrieval.health")
    evidence.publish(2)
    initial = evidence.monitor.run_due()
    assert initial[0].health_id == "index.retrieval.health"
    assert len(initial) == 27
    evidence.now[0] += timedelta(seconds=121)
    evidence.publish(3)
    assert evidence.monitor.due_health_ids()[0] == "index.retrieval.health"
