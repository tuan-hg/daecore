"""Core encrypted generated-memory behavior."""
from __future__ import annotations

import types
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from unittest import mock

import pytest

from daecore.memory import Attention, MemoryEventType
from daecore.memory.lifecycle import SHORT_DORMANCY, TierMode
from daecore.memory.schema import memory_id
from daecore.memory.store import MemoryStore, MemoryStoreLockTimeout

pytestmark = pytest.mark.usefixtures('canonical_store_authority')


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
            producer_id="agent",
        ).record
    with _store(tmp_path) as reopened:
        loaded = reopened.get(record.id)
        assert loaded is not None
        assert loaded.content == record.content
        # A new revision is active under automatic lifecycle policy.
        assert loaded.attention_state() is Attention.ACTIVE
        assert loaded.tier_mode is TierMode.AUTO
        assert not {'tags', 'zone', 'code_anchors'} & loaded.to_dict().keys()


@pytest.mark.parametrize('argument,value', [
    ('tags', ['ops']), ('zone', 'api'),
    ('code_anchors', [{'file_path_pattern': 'src/api.py', 'symbol_name': 'serve'}]),
])
def test_remember_refuses_retired_coordinates_before_writing(tmp_path, argument, value) -> None:
    with _store(tmp_path) as store:
        with pytest.raises(TypeError, match=argument):
            store.remember('A write with a retired coordinate.', **{argument: value})
        assert store.list_records(include_inactive=True) == []
        assert store.list_events() == []


def test_a_new_record_is_active_until_its_derived_deadline(tmp_path) -> None:
    now = datetime(2026, 5, 7, tzinfo=UTC)
    with _store(tmp_path) as store:
        record = store.remember("A durable observation.", now=now).record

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
        first = store.remember("Use parity check after syncing Daecore.", now=now).record
        second = store.remember(
            "Use parity check after syncing Daecore.", now=later,
        ).record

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
            for event in store.subject_events_for_record(first.id)
        ]
        assert MemoryEventType.REAFFIRMED in kinds


def test_subject_events_for_records_groups_one_read_by_record(tmp_path) -> None:
    """One indexed read serves a whole candidate set: every requested id is a
    key, events keep their order per record, and an id with no events maps to
    an empty list instead of being dropped."""
    now = datetime(2026, 5, 7, tzinfo=UTC)
    with _store(tmp_path) as store:
        first = store.remember("First owned memory for the grouped read.", now=now).record
        second = store.remember("Second owned memory for the grouped read.", now=now).record
        store.remember(
            "First owned memory for the grouped read.", now=now + timedelta(days=1),
        )
        grouped = store.subject_events_for_records([first.id, second.id, "mem_missing"])
        assert set(grouped) == {first.id, second.id, "mem_missing"}
        assert [event.event_type for event in grouped[first.id]] == [
            MemoryEventType.CREATED,
            MemoryEventType.REAFFIRMED,
        ]
        assert [event.event_type for event in grouped[second.id]] == [
            MemoryEventType.CREATED,
        ]
        assert grouped["mem_missing"] == []
        assert [event.event_id for event in grouped[first.id]] == [
            event.event_id for event in store.subject_events_for_record(first.id)
        ]


def test_duplicate_reinforcement_is_atomic(tmp_path) -> None:
    with _store(tmp_path, encryption_key=b"\x8d" * 32) as store:
        first = store.remember("Atomic duplicate reinforcement contract.").record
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
    # Write pressure is an operator signal, not a lifecycle verdict. The
    # deadline derives from events alone, so a burst write is a normal active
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
        ).record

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
            content_byte_limit=160,
        ).record
        assert record.content == content
        assert record.id == memory_id(content)
        assert "content_budget" not in record.metadata


def test_intake_pressure_counts_mixed_precision_boundaries_exactly(tmp_path) -> None:
    start_second = datetime(2026, 8, 1, 10, 0, 0, tzinfo=UTC)
    end_second = datetime(2026, 8, 1, 11, 0, 0, tzinfo=UTC)
    with _store(tmp_path) as store:
        store.remember('before fractional lower bound', now=start_second)
        store.remember(
            'inside fractional lower bound',
            now=start_second + timedelta(microseconds=500_000),
        )
        store.remember('inside zero-microsecond upper bound', now=end_second)
        store.remember(
            'after fractional upper bound',
            now=end_second + timedelta(microseconds=500_000),
        )

        pressure = store.intake_pressure(
            now=end_second + timedelta(microseconds=250_000),
            window_hours=1,
            threshold=99,
        )

    assert pressure['recent_created'] == 2


def test_intake_pressure_refuses_a_naive_clock(tmp_path) -> None:
    with _store(tmp_path) as store, pytest.raises(
        ValueError, match='timezone-aware'
    ):
        store.intake_pressure(now=datetime(2026, 8, 1, 11, 0, 0))


def test_remember_observes_intake_pressure_before_the_writer_lock(
    tmp_path, monkeypatch,
) -> None:
    with _store(tmp_path) as store:
        held = False
        original_locked = store._locked
        original_pressure = store._engine.intake_pressure

        @contextmanager
        def tracked_lock():
            nonlocal held
            with original_locked():
                held = True
                try:
                    yield
                finally:
                    held = False

        def tracked_pressure(**kwargs):
            assert not held, 'intake-pressure query ran under the writer lock'
            return original_pressure(**kwargs)

        monkeypatch.setattr(store, '_locked', tracked_lock)
        monkeypatch.setattr(store._engine, 'intake_pressure', tracked_pressure)

        result = store.remember('Intake pressure stays outside admission.')

    assert result.record.content == 'Intake pressure stays outside admission.'


def test_remember_refuses_an_exact_inactive_revision(tmp_path) -> None:
    from daecore.memory.correction import supersede_record

    content = 'A corrected statement must not be reaffirmed while inactive.'
    with _store(tmp_path) as store:
        record = store.remember(content).record
        supersede_record(store, record.id, reason='the statement is no longer true')
        before = store.get(record.id).to_dict()

        with pytest.raises(ValueError, match='matches inactive revision'):
            store.remember(content)

        assert store.get(record.id).to_dict() == before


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


def test_an_untouched_record_goes_dormant_while_a_reaffirmed_one_stays_active(
    tmp_path,
) -> None:
    """Dormancy is a deadline, not a swept score.

    Nothing runs to demote the weak record: its anchor is simply old. The
    reaffirmed record's anchor moved, so the same clock reads it as active.
    """
    now = datetime(2026, 5, 7, tzinfo=UTC)
    with _store(tmp_path) as store:
        weak = store.remember(
            "Temporary import-order failure.",
            now=now - timedelta(days=150),
        ).record
        strong = store.remember(
            "Mirror parity check is required after Daecore changes.",
            now=now - timedelta(days=150),
        ).record
        store.remember(
            strong.content,
            now=now - timedelta(days=5),
        )
        strong = store.get(strong.id)
        assert strong is not None

        assert store.get(weak.id).attention_state(now) is Attention.DORMANT
        assert store.get(strong.id).attention_state(now) is Attention.ACTIVE
        assert strong.dormant_at > weak.dormant_at
