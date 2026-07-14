"""Concurrency / clobber-safety tests for the maintenance write paths.

The decay, budget, and resolver passes historically read records lockless, then
wrote them back through ``update_many`` / ``save_record`` — which substitute the
whole caller record. A write by another thread landing between that read and the
write was silently lost (the maintenance pass overwrote it with its stale copy).
These tests pin the fix: the mutation is applied to a record re-read under the
store lock, so an unrelated concurrent update survives.
"""
from __future__ import annotations

import tempfile
import threading
import types
from datetime import UTC, datetime
from pathlib import Path

import pytest

from daecore.memory import MemoryEventType, MemoryStore, MemoryTier
from daecore.memory.budget import memory_compaction_plan
from daecore.memory.decay import apply_decay
from daecore.memory.schema import MemoryState


def _config(root: Path):
    return types.SimpleNamespace(repo_root=root)


def test_budget_archive_rechecks_eligibility_under_lock():
    """A candidate that becomes VALIDATED between the budget snapshot and the
    write must NOT be archived: the patch re-checks validated_use_count on the
    fresh record, rather than archiving the stale snapshot."""
    now = datetime(2026, 6, 24, tzinfo=UTC)
    with tempfile.TemporaryDirectory() as td:
        store = MemoryStore(_config(Path(td)))
        rec = store.remember('archive candidate body', tier=MemoryTier.LONG, now=now)
        # Demote it so memory_budget_report lists it as an archive candidate.
        store.update_many([_demoted(store, rec.id, now)])

        real_patch = store.patch_matching_under_lock

        def injecting_patch(**kwargs):
            # Simulate a VALIDATED activation landing after the budget snapshot
            # picked this record (vuc=0) but before the archive write commits.
            store.activate(rec.id, MemoryEventType.VALIDATED, now=now)
            return real_patch(**kwargs)

        store.patch_matching_under_lock = injecting_patch
        result = memory_compaction_plan(store, apply=True, now=now)

        assert rec.id not in result['archived_ids']
        assert store.get(rec.id).state is not MemoryState.ARCHIVED
        assert store.get(rec.id).validated_use_count == 1


@pytest.mark.parametrize("candidate_state", [MemoryState.DECAYED, MemoryState.EXPIRED])
def test_budget_archives_each_selected_lifecycle_state_from_fresh_record(
    candidate_state,
):
    """Both lifecycle states selected by the budget report remain archiveable.

    The update injected after candidate selection also proves compaction patches
    the fresh record instead of replacing it with its stale snapshot.
    """
    now = datetime(2026, 6, 24, tzinfo=UTC)
    with tempfile.TemporaryDirectory() as td:
        store = MemoryStore(_config(Path(td)))
        rec = store.remember(
            f"{candidate_state.value} archive candidate",
            tier=MemoryTier.LONG,
            now=now,
        )
        selected = store.get(rec.id)
        selected.state = candidate_state
        selected.strength = 0.0
        selected.updated_at = now
        store.update_many([selected])

        real_patch = store.patch_matching_under_lock

        def injecting_patch(**kwargs):
            fresh = store.get(rec.id)
            fresh.metadata["concurrent_marker"] = candidate_state.value
            store.update_many([fresh])
            return real_patch(**kwargs)

        store.patch_matching_under_lock = injecting_patch
        result = memory_compaction_plan(store, apply=True, now=now)

        archived = store.get(rec.id)
        archived_events = [
            event
            for event in store.list_events()
            if event.record_id == rec.id
            and event.event_type is MemoryEventType.ARCHIVED
        ]
        assert result["archived_ids"] == [rec.id]
        assert archived.state is MemoryState.ARCHIVED
        assert archived.metadata["concurrent_marker"] == candidate_state.value
        assert len(archived_events) == 1


def _demoted(store, record_id, now):
    record = store.get(record_id)
    record.state = MemoryState.DECAYED
    record.strength = 0.0
    record.updated_at = now
    return record


def test_decay_does_not_clobber_concurrent_validations():
    """Two writers: one decays the store repeatedly, one VALIDATEs a record
    repeatedly. Every validation must survive — decay re-reads under the lock
    and so cannot overwrite a record another thread just updated."""
    iterations = 60
    with tempfile.TemporaryDirectory() as td:
        store = MemoryStore(_config(Path(td)))
        rec = store.remember('hot record kept alive by validations', tier=MemoryTier.LONG)
        start = threading.Barrier(2)
        errors: list[Exception] = []

        def validator():
            try:
                start.wait()
                for _ in range(iterations):
                    store.activate(rec.id, MemoryEventType.VALIDATED)
            except Exception as exc:  # noqa: BLE001 — surface to the assertion
                errors.append(exc)

        def decayer():
            try:
                start.wait()
                for _ in range(iterations):
                    apply_decay(store, apply=True)
            except Exception as exc:  # noqa: BLE001
                errors.append(exc)

        threads = [threading.Thread(target=validator), threading.Thread(target=decayer)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()

        assert errors == []
        # No lost updates: every VALIDATED bump is durable despite the decay
        # pass writing the same record on every iteration.
        assert store.get(rec.id).validated_use_count == iterations
