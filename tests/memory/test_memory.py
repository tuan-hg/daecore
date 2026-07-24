"""Core encrypted generated-memory behavior."""
from __future__ import annotations

import types
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from unittest import mock

import pytest

from daecore.memory import (
    Attention,
    MemoryEventType,
    MemoryStore,
    MemoryStoreLockTimeout,
    MemoryTier,
    apply_decay,
)


@contextmanager
def _store(root, **kwargs):
    store = MemoryStore(types.SimpleNamespace(repo_root=root), **kwargs)
    try:
        yield store
    finally:
        store.close()


def test_remember_persists_generated_memory_record(tmp_path) -> None:
    with _store(tmp_path) as store:
        record = store.remember(
            "Mirror Daecore changes to the sibling OSS repo.",
            tier=MemoryTier.SHORT,
            producer_id="agent",
            tags=["mirror", "daecore"],
        )
    with _store(tmp_path) as reopened:
        loaded = reopened.get(record.id)
        assert loaded is not None
        assert loaded.content == record.content
        assert loaded.attention is Attention.CANDIDATE
        assert loaded.tags == ["mirror", "daecore"]


def test_duplicate_remember_reinforces_without_bloating_store(tmp_path) -> None:
    with _store(tmp_path) as store:
        first = store.remember("Use parity check after syncing Daecore.")
        first_recall_count = first.recall_count
        second = store.remember("Use parity check after syncing Daecore.")
        assert second.id == first.id
        assert len(store.list_records(include_inactive=True)) == 1
        assert second.recall_count > first_recall_count


def test_duplicate_reinforcement_is_atomic(tmp_path) -> None:
    with _store(tmp_path, encryption_key=b"\x8d" * 32) as store:
        first = store.remember("Atomic duplicate reinforcement contract.")
        before = store.get(first.id).to_dict()
        events_before = [event.to_dict() for event in store.list_events()]
        pending_before = list(store.backend.pending_projection())
        with mock.patch.object(
            store.backend,
            "commit_activation",
            side_effect=RuntimeError("injected event write failure"),
        ), pytest.raises(RuntimeError, match="injected event"):
            store.remember(
                "Atomic duplicate reinforcement contract.",
                producer_id="second-producer",
            )
        assert store.get(first.id).to_dict() == before
        assert [event.to_dict() for event in store.list_events()] == events_before
        assert store.backend.pending_projection() == pending_before


def test_overload_governor_keeps_burst_write_in_candidate_attention(tmp_path) -> None:
    now = datetime(2026, 5, 7, tzinfo=UTC)
    with _store(tmp_path) as store:
        for index in range(3):
            store.remember(
                f"Burst memory {index}",
                tier=MemoryTier.SHORT,
                now=now + timedelta(minutes=index),
                overload_threshold=3,
            )
        overloaded = store.remember(
            "Burst memory that should enter overload probation.",
            tier=MemoryTier.SHORT,
            now=now + timedelta(minutes=4),
            overload_threshold=3,
        )
        assert overloaded.attention is Attention.CANDIDATE
        assert overloaded.strength < 0.55
        assert overloaded.base_half_life_hours < 1080.0
        assert overloaded.metadata["overload"]["pressure"] > 0


def test_content_budget_truncates_and_keeps_candidate_attention(tmp_path) -> None:
    with _store(tmp_path) as store:
        record = store.remember(
            "Important context. " + ("noisy detail " * 100),
            tier=MemoryTier.SHORT,
            content_byte_limit=160,
        )
        assert record.attention is Attention.CANDIDATE
        assert len(record.content.encode("utf-8")) <= 160
        assert record.metadata["content_budget"]["truncated"] is True


def test_remember_times_out_when_store_lock_is_unavailable(tmp_path) -> None:
    config = types.SimpleNamespace(
        repo_root=tmp_path,
        lock_timeout_seconds=0.01,
        lock_retry_interval_seconds=0.001,
    )
    store = MemoryStore(config)
    try:
        with mock.patch.object(
            store,
            "_acquire_file_lock_nonblocking",
            return_value=False,
        ), mock.patch("daecore.memory.store.time.sleep", return_value=None), pytest.raises(
            MemoryStoreLockTimeout
        ):
            store.remember("write should fail instead of hanging forever")
        assert store.list_records(include_inactive=True) == []
    finally:
        store.close()


def test_decay_demotes_weak_record_while_validation_establishes_strong_record(tmp_path) -> None:
    now = datetime(2026, 5, 7, tzinfo=UTC)
    with _store(tmp_path) as store:
        weak = store.remember(
            "Temporary import-order failure.",
            tier=MemoryTier.SHORT,
            now=now - timedelta(days=150),
        )
        strong = store.remember(
            "Mirror parity check is required after Daecore changes.",
            tier=MemoryTier.SHORT,
            now=now - timedelta(days=30),
        )
        for _ in range(5):
            strong = store.activate(
                strong.id,
                MemoryEventType.VALIDATED,
                now=now - timedelta(days=20),
                reason="Repeatedly validated by mirror parity runs.",
                operator_attributed=True,
            )
        apply_decay(store, now=now, apply=True)
        weak_after = store.get(weak.id)
        strong_after = store.get(strong.id)
        assert weak_after.attention is Attention.DORMANT
        assert strong_after.attention is Attention.ESTABLISHED
        assert strong_after.strength > weak_after.strength


def test_operator_use_is_stronger_than_delivery_only(tmp_path) -> None:
    now = datetime(2026, 5, 7, tzinfo=UTC)
    with _store(tmp_path) as store:
        record = store.remember("Maybe useful memory.", now=now)
        recalled = store.activate(record.id, MemoryEventType.RECALLED, now=now)
        recalled_strength = recalled.strength
        recalled_uses = recalled.successful_use_count
        used = store.activate(
            record.id,
            MemoryEventType.USED,
            now=now,
            operator_attributed=True,
        )
        assert used.strength > recalled_strength
        assert used.successful_use_count > recalled_uses
