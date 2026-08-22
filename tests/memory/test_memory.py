"""Core encrypted generated-memory behavior."""
from __future__ import annotations

import types
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from unittest import mock

import pytest

from daecore.memory import Attention, MemoryEventType, MemoryTier
from daecore.memory.lifecycle import SHORT_DORMANCY, TierMode
from daecore.memory.schema import memory_id
from daecore.memory.store import MemoryStore, MemoryStoreLockTimeout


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
        # A new revision is active and, having been written with an explicit
        # tier, pinned short. There is no probationary third state.
        assert loaded.attention_state() is Attention.ACTIVE
        assert loaded.tier_mode is TierMode.PINNED_SHORT
        assert loaded.tags == ["mirror", "daecore"]


def test_a_new_record_is_active_until_its_derived_deadline(tmp_path) -> None:
    now = datetime(2026, 5, 7, tzinfo=UTC)
    with _store(tmp_path) as store:
        record = store.remember("A durable observation.", now=now)

        assert record.tier_mode is TierMode.AUTO
        assert record.dormant_at == now + SHORT_DORMANCY
        assert record.dormancy_basis_event_type == MemoryEventType.CREATED.value
        assert record.attention_state(record.dormant_at - timedelta(seconds=1)) is (
            Attention.ACTIVE
        )
        assert record.attention_state(record.dormant_at) is Attention.DORMANT


def test_duplicate_remember_reaffirms_and_resets_the_deadline(tmp_path) -> None:
    now = datetime(2026, 5, 7, tzinfo=UTC)
    later = now + timedelta(days=10)
    with _store(tmp_path) as store:
        first = store.remember("Use parity check after syncing Daecore.", now=now)
        second = store.remember(
            "Use parity check after syncing Daecore.", now=later,
        )

        assert second.id == first.id
        assert len(store.list_records(include_inactive=True)) == 1
        # Exact-duplicate reaffirmation is a qualifying event: the anchor moves
        # to the second write, so the record stays active 30 days from THEN.
        assert second.dormant_at == later + SHORT_DORMANCY
        assert second.dormancy_basis_event_type == (
            MemoryEventType.REAFFIRMED.value
        )
        kinds = [
            event.event_type
            for event in store.events_for_record(first.id)
        ]
        assert MemoryEventType.REAFFIRMED in kinds


def test_duplicate_reinforcement_is_atomic(tmp_path) -> None:
    with _store(tmp_path, encryption_key=b"\x8d" * 32) as store:
        first = store.remember("Atomic duplicate reinforcement contract.")
        before = store.get(first.id).to_dict()
        events_before = [event.to_dict() for event in store.list_events()]
        pending_before = list(store.backend.pending_projection())
        with mock.patch.object(
            store.backend,
            "commit_record_events",
            side_effect=RuntimeError("injected event write failure"),
        ), pytest.raises(RuntimeError, match="injected event"):
            store.remember(
                "Atomic duplicate reinforcement contract.",
                producer_id="second-producer",
            )
        assert store.get(first.id).to_dict() == before
        assert [event.to_dict() for event in store.list_events()] == events_before
        assert store.backend.pending_projection() == pending_before


def test_overload_governor_records_pressure_without_penalising_lifecycle(
    tmp_path,
) -> None:
    # Write pressure is an operator signal, not a lifecycle verdict: the
    # retired model docked strength and half-life for it. The successor derives
    # the deadline from events alone, so a burst write is a normal active
    # record that carries the pressure evidence in its metadata.
    now = datetime(2026, 5, 7, tzinfo=UTC)
    with _store(tmp_path) as store:
        for index in range(3):
            store.remember(
                f"Burst memory {index}",
                now=now + timedelta(minutes=index),
                overload_threshold=3,
            )
        overloaded = store.remember(
            "Burst memory that should be recorded under pressure.",
            now=now + timedelta(minutes=4),
            overload_threshold=3,
        )

        at = now + timedelta(minutes=4)
        assert overloaded.metadata["overload"]["pressure"] > 0
        assert overloaded.attention_state(at) is Attention.ACTIVE
        assert overloaded.dormant_at == at + SHORT_DORMANCY


def test_content_limit_refuses_without_mutating_or_rewriting(tmp_path) -> None:
    content = "Important context. " + ("noisy detail " * 100)
    with _store(tmp_path) as store:
        with pytest.raises(ValueError, match="exceeds the 160-byte memory content limit"):
            store.remember(
                content,
                tier=MemoryTier.SHORT,
                content_byte_limit=160,
            )
        assert store.list_records(include_inactive=True) == []


def test_caller_limit_cannot_raise_the_global_ceiling(tmp_path) -> None:
    # content_byte_limit is a narrowing test seam, never a way to widen the
    # global safety ceiling: a caller passing MAX+1 must still be refused.
    from daecore.memory.schema import MAX_MEMORY_CONTENT_BYTES

    content = "x" * (MAX_MEMORY_CONTENT_BYTES + 1)
    with _store(tmp_path) as store:
        with pytest.raises(ValueError, match="memory content limit"):
            store.remember(
                content,
                content_byte_limit=MAX_MEMORY_CONTENT_BYTES + 1,
            )
        assert store.list_records(include_inactive=True) == []


def test_content_within_limit_is_preserved_exactly(tmp_path) -> None:
    content = "é" * 75
    with _store(tmp_path) as store:
        record = store.remember(
            content,
            tier=MemoryTier.SHORT,
            content_byte_limit=160,
        )
        assert record.content == content
        assert record.id == memory_id(content)
        assert "content_budget" not in record.metadata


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


def test_an_untouched_record_goes_dormant_while_a_validated_one_stays_active(
    tmp_path,
) -> None:
    """Dormancy is a deadline, not a swept score.

    Nothing runs to demote the weak record: its anchor is simply old. The
    validated record's anchor moved, so the same clock reads it as active.
    """
    now = datetime(2026, 5, 7, tzinfo=UTC)
    with _store(tmp_path) as store:
        weak = store.remember(
            "Temporary import-order failure.",
            now=now - timedelta(days=150),
        )
        strong = store.remember(
            "Mirror parity check is required after Daecore changes.",
            now=now - timedelta(days=150),
        )
        strong = store.record_assessment(
            strong.id,
            MemoryEventType.VALIDATED,
            now=now - timedelta(days=5),
            reason="Validated by a mirror parity run.",
            operator_attributed=True,
        )

        assert store.get(weak.id).attention_state(now) is Attention.DORMANT
        assert store.get(strong.id).attention_state(now) is Attention.ACTIVE
        assert strong.dormant_at > weak.dormant_at


def test_only_validation_earns_lifecycle_credit_among_assessments(tmp_path) -> None:
    """`used` is retained evidence; `validated` is an explicit assessment.

    Both are operator-attributed, and neither is a passive measurement — but
    only one of them resets the dormancy anchor.
    """
    now = datetime(2026, 5, 7, tzinfo=UTC)
    later = now + timedelta(days=10)
    with _store(tmp_path) as store:
        record = store.remember("Maybe useful memory.", now=now)
        baseline = record.dormant_at

        used = store.record_assessment(
            record.id, MemoryEventType.USED, now=later, operator_attributed=True,
        )
        assert used.dormant_at == baseline

        validated = store.record_assessment(
            record.id,
            MemoryEventType.VALIDATED,
            now=later,
            operator_attributed=True,
        )
        assert validated.dormant_at == later + SHORT_DORMANCY
        assert validated.dormancy_basis_event_type == (
            MemoryEventType.VALIDATED.value
        )


def test_an_assessment_without_operator_attribution_is_refused(tmp_path) -> None:
    with _store(tmp_path) as store:
        record = store.remember("A claim awaiting assessment.")
        with pytest.raises(ValueError, match="operator attribution"):
            store.record_assessment(record.id, MemoryEventType.VALIDATED)
