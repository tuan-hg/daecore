"""Clobber-safety for concurrent lifecycle writes.

The retired model had two background writers that could overwrite another
record mutation mid-flight. The successor serializes additive annotations and
lifecycle changes under the same store lock, so neither writer may clobber the
other's record fields or event.
"""
from __future__ import annotations

import contextvars
import threading
from datetime import UTC, datetime, timedelta

import pytest

from daecore.memory.correction import annotate_record
from daecore.memory.records.contracts import ANNOTATIONS_ACTIVE_CAP, MemoryEventType
from daecore.memory.records.lifecycle import (
    SHORT_DORMANCY,
    Attention,
    TierMode,
    derive_lifecycle,
)
from daecore.memory.store import MemoryStore

NOW = datetime(2026, 6, 24, tzinfo=UTC)

pytestmark = pytest.mark.usefixtures('canonical_store_authority')


def _derived_matches_stored(store: MemoryStore, record_id: str, *, now) -> bool:
    """Whether the stored projection equals what the record's events derive."""
    record = store.get(record_id)
    state = derive_lifecycle(
        created_at=record.created_at,
        events=store.subject_events_for_record(record_id),
        now=now,
    )
    return (
        record.tier_mode == state.tier_mode
        and record.dormant_at == state.dormant_at
        and record.auto_long_until == state.auto_long_until
        and record.dormancy_basis_event_id == state.dormancy_basis_event_id
        and record.dormancy_basis_event_at == state.dormancy_basis_event_at
    )


def test_a_tier_change_does_not_revive_a_dormant_revision(tmp_path) -> None:
    """Changing tier is a decision about durability, not about attention."""
    born = NOW - timedelta(days=200)
    store = MemoryStore(tmp_path)
    try:
        record = store.remember("an untouched claim", now=born).record
        assert store.get(record.id).attention_state(NOW) is Attention.DORMANT

        pinned = store.set_tier_mode(record.id, TierMode.PINNED_LONG, now=NOW)

        assert pinned.attention_state(NOW) is Attention.DORMANT
        assert pinned.dormant_at == born + SHORT_DORMANCY
        assert _derived_matches_stored(store, record.id, now=NOW)
    finally:
        store.close()


def test_concurrent_annotation_and_tier_writes_lose_no_events_or_state(
    tmp_path,
) -> None:
    iterations = 30
    # Fill the new-note admission limit while the pinner keeps flipping the
    # tier past it. Retained older collections may contain more notes.
    notes = ANNOTATIONS_ACTIVE_CAP
    store = MemoryStore(tmp_path)
    try:
        record = store.remember("a record with concurrent additive notes").record
        start = threading.Barrier(2)
        errors: list[Exception] = []

        def annotator() -> None:
            try:
                start.wait()
                for index in range(notes):
                    annotate_record(
                        store,
                        record.id,
                        content=f'concurrent annotation {index}',
                    )
            except Exception as exc:  # noqa: BLE001 - the worker hands its failure to the test, which asserts none
                errors.append(exc)

        def pinner() -> None:
            try:
                start.wait()
                for index in range(iterations):
                    store.set_tier_mode(
                        record.id,
                        TierMode.PINNED_LONG if index % 2 else TierMode.AUTO,
                    )
            except Exception as exc:  # noqa: BLE001 - the worker hands its failure to the test, which asserts none
                errors.append(exc)

        contexts = [contextvars.copy_context(), contextvars.copy_context()]
        threads = [
            threading.Thread(target=contexts[0].run, args=(annotator,)),
            threading.Thread(target=contexts[1].run, args=(pinner,)),
        ]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()

        assert errors == []
        events = store.subject_events_for_record(record.id)
        annotations = [
            event for event in events
            if event.event_type is MemoryEventType.ANNOTATED
        ]
        assert len(annotations) == notes
        # Whichever order the two writers interleaved in, the record must end
        # up storing exactly what its own ledger derives.
        assert _derived_matches_stored(
            store, record.id, now=store.get(record.id).updated_at,
        )
    finally:
        store.close()
