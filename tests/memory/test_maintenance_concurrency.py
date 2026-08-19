"""Clobber-safety for concurrent lifecycle writes.

The retired model had two background writers (a decay sweep and a budget
compaction) that could overwrite an operator's validation mid-flight. The
successor has no sweep at all — dormancy is a derived deadline — so the
clobber surface is now the lifecycle writers themselves: every one of them
re-materializes the whole record from its events under the store lock, and a
lost event or a stale projection would be invisible until something read it.
"""
from __future__ import annotations

import threading
from datetime import UTC, datetime, timedelta

from daecore.memory import Attention, MemoryEventType, MemoryTier
from daecore.memory.lifecycle import (
    LONG_DORMANCY,
    SHORT_DORMANCY,
    TierMode,
    derive_lifecycle,
)
from daecore.memory.store import MemoryStore

NOW = datetime(2026, 6, 24, tzinfo=UTC)


def _derived_matches_stored(store: MemoryStore, record_id: str, *, now) -> bool:
    """Whether the stored projection equals what the record's events derive."""
    record = store.get(record_id)
    state = derive_lifecycle(
        created_at=record.created_at,
        events=store.events_for_record(record_id),
        now=now,
    )
    return (
        record.tier_mode == state.tier_mode
        and record.dormant_at == state.dormant_at
        and record.auto_long_until == state.auto_long_until
        and record.dormancy_basis_event_id == state.dormancy_basis_event_id
        and record.dormancy_basis_event_at == state.dormancy_basis_event_at
    )


def test_a_tier_change_never_discards_a_concurrent_validation(tmp_path) -> None:
    now = NOW
    store = MemoryStore(tmp_path)
    try:
        record = store.remember("a durable claim", now=now - timedelta(days=1))
        store.record_assessment(
            record.id,
            MemoryEventType.VALIDATED,
            now=now,
            operator_attributed=True,
        )
        pinned = store.set_tier_mode(record.id, TierMode.PINNED_LONG, now=now)

        # The pin recomputes from the validation anchor, not from creation.
        assert pinned.tier_mode is TierMode.PINNED_LONG
        assert pinned.effective_tier(now) is MemoryTier.LONG
        assert pinned.dormant_at == now + LONG_DORMANCY
        assert _derived_matches_stored(store, record.id, now=now)
    finally:
        store.close()


def test_a_tier_change_does_not_revive_a_dormant_revision(tmp_path) -> None:
    """Changing tier is a decision about durability, not about attention."""
    born = NOW - timedelta(days=200)
    store = MemoryStore(tmp_path)
    try:
        record = store.remember("an untouched claim", now=born)
        assert store.get(record.id).attention_state(NOW) is Attention.DORMANT

        pinned = store.set_tier_mode(record.id, TierMode.PINNED_LONG, now=NOW)

        assert pinned.attention_state(NOW) is Attention.DORMANT
        assert pinned.dormant_at == born + SHORT_DORMANCY
        assert _derived_matches_stored(store, record.id, now=NOW)
    finally:
        store.close()


def test_an_explicit_revival_is_what_brings_a_dormant_revision_back(tmp_path) -> None:
    born = NOW - timedelta(days=200)
    store = MemoryStore(tmp_path)
    try:
        record = store.remember("an untouched claim", now=born)

        revived = store.revive(record.id, now=NOW)

        assert revived.attention_state(NOW) is Attention.ACTIVE
        assert revived.dormant_at == NOW + SHORT_DORMANCY
        assert revived.dormancy_basis_event_type == MemoryEventType.REVIVED.value
        assert _derived_matches_stored(store, record.id, now=NOW)
    finally:
        store.close()


def test_concurrent_lifecycle_writers_lose_no_events_and_leave_no_stale_state(
    tmp_path,
) -> None:
    iterations = 30
    store = MemoryStore(tmp_path)
    try:
        record = store.remember("hot record kept alive by validations")
        start = threading.Barrier(2)
        errors: list[Exception] = []

        def validator() -> None:
            try:
                start.wait()
                for _ in range(iterations):
                    store.record_assessment(
                        record.id,
                        MemoryEventType.VALIDATED,
                        operator_attributed=True,
                    )
            except Exception as exc:  # noqa: BLE001
                errors.append(exc)

        def pinner() -> None:
            try:
                start.wait()
                for index in range(iterations):
                    store.set_tier_mode(
                        record.id,
                        TierMode.PINNED_LONG if index % 2 else TierMode.AUTO,
                    )
            except Exception as exc:  # noqa: BLE001
                errors.append(exc)

        threads = [threading.Thread(target=validator), threading.Thread(target=pinner)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()

        assert errors == []
        events = store.events_for_record(record.id)
        validations = [
            event for event in events
            if event.event_type is MemoryEventType.VALIDATED
        ]
        assert len(validations) == iterations
        # Whichever order the two writers interleaved in, the record must end
        # up storing exactly what its own ledger derives.
        assert _derived_matches_stored(
            store, record.id, now=store.get(record.id).updated_at,
        )
    finally:
        store.close()
