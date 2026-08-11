"""Clobber-safety for current dormancy and decay maintenance writes."""
from __future__ import annotations

import threading
from datetime import UTC, datetime

from daecore.memory import Attention, MemoryEventType, MemoryTier
from daecore.memory.budget import memory_compaction_plan
from daecore.memory.decay import apply_decay
from daecore.memory.store import MemoryStore


def test_compaction_rechecks_validation_eligibility_under_lock(tmp_path) -> None:
    now = datetime(2026, 6, 24, tzinfo=UTC)
    store = MemoryStore(tmp_path)
    try:
        record = store.remember("dormancy candidate body", tier=MemoryTier.LONG, now=now)
        real_patch = store.patch_matching_under_lock

        def injecting_patch(**kwargs):
            store.activate(
                record.id,
                MemoryEventType.VALIDATED,
                now=now,
                operator_attributed=True,
            )
            return real_patch(**kwargs)

        store.patch_matching_under_lock = injecting_patch
        result = memory_compaction_plan(
            store,
            apply=True,
            now=now,
            working_caps={MemoryTier.SHORT: 0, MemoryTier.LONG: 0},
        )
        after = store.get(record.id)
        assert record.id not in result["dormant_ids"]
        assert after.attention is Attention.ESTABLISHED
        assert after.validated_use_count == 1
    finally:
        store.close()


def test_compaction_patches_fresh_record_without_losing_concurrent_metadata(tmp_path) -> None:
    now = datetime(2026, 6, 24, tzinfo=UTC)
    store = MemoryStore(tmp_path)
    try:
        record = store.remember("fresh dormancy candidate", tier=MemoryTier.LONG, now=now)
        real_patch = store.patch_matching_under_lock

        def injecting_patch(**kwargs):
            fresh = store.get(record.id)
            fresh.metadata["concurrent_marker"] = "preserved"
            store.update_many([fresh])
            return real_patch(**kwargs)

        store.patch_matching_under_lock = injecting_patch
        result = memory_compaction_plan(
            store,
            apply=True,
            now=now,
            working_caps={MemoryTier.SHORT: 0, MemoryTier.LONG: 0},
        )
        after = store.get(record.id)
        events = [
            event
            for event in store.list_events()
            if event.record_id == record.id
            and event.event_type is MemoryEventType.DORMANCY
        ]
        assert result["dormant_ids"] == [record.id]
        assert after.attention is Attention.DORMANT
        assert after.metadata["concurrent_marker"] == "preserved"
        assert len(events) == 1
    finally:
        store.close()


def test_decay_does_not_clobber_concurrent_operator_validations(tmp_path) -> None:
    iterations = 30
    store = MemoryStore(tmp_path)
    try:
        record = store.remember("hot record kept alive by validations", tier=MemoryTier.LONG)
        start = threading.Barrier(2)
        errors: list[Exception] = []

        def validator() -> None:
            try:
                start.wait()
                for _ in range(iterations):
                    store.activate(
                        record.id,
                        MemoryEventType.VALIDATED,
                        operator_attributed=True,
                    )
            except Exception as exc:  # noqa: BLE001
                errors.append(exc)

        def decayer() -> None:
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
        assert store.get(record.id).validated_use_count == iterations
    finally:
        store.close()
