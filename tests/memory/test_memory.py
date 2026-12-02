"""Core encrypted generated-memory behavior."""
from __future__ import annotations

from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from unittest import mock

import pytest

from daecore.memory.correction_request import CorrectionRequest
from daecore.memory.records.authorship import MemoryAuthor
from daecore.memory.records.contracts import MemoryEventType, memory_id
from daecore.memory.store import MemoryStore, MemoryStoreLockTimeout
from tests._helpers.memory_revisions import reviewed_revisions
from tests._helpers.memory_store import store_config

pytestmark = pytest.mark.usefixtures('canonical_store_authority')


@contextmanager
def _store(root, **kwargs):
    store = MemoryStore(store_config(root), **kwargs)
    try:
        yield store
    finally:
        store.close()


def test_remember_persists_generated_memory_record(tmp_path) -> None:
    with _store(tmp_path) as store:
        record = store.remember(
            "Mirror Daecore changes to the sibling OSS repo.",
            author=MemoryAuthor(producer_id="agent"),
        ).record
    with _store(tmp_path) as reopened:
        loaded = reopened.get(record.id)
        assert loaded is not None
        assert loaded.content == record.content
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


def test_duplicate_remember_reaffirms_the_existing_memory(tmp_path) -> None:
    now = datetime(2026, 5, 7, tzinfo=UTC)
    later = now + timedelta(days=10)
    with _store(tmp_path) as store:
        first = store.remember("Use parity check after syncing Daecore.", now=now).record
        second = store.remember(
            "Use parity check after syncing Daecore.", now=later,
        ).record

        assert second.id == first.id
        assert len(store.list_records(include_inactive=True)) == 1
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
        pending_before = list(store.database.pending_projection())
        with mock.patch.object(
            store.database,
            "commit_record_events",
            side_effect=RuntimeError("injected event write failure"),
        ), pytest.raises(RuntimeError, match="injected event"):
            store.remember(
                "Atomic duplicate reinforcement contract.",
                author=MemoryAuthor(producer_id="second-producer"),
            )
        assert store.get(first.id).to_dict() == before
        assert [event.to_dict() for event in store.list_events()] == events_before
        assert store.database.pending_projection() == pending_before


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
    from daecore.memory.records.contracts import MAX_MEMORY_CONTENT_BYTES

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


def test_remember_refuses_an_exact_inactive_revision(tmp_path) -> None:
    from daecore.memory.correction import supersede_record

    content = 'A corrected statement must not be reaffirmed while inactive.'
    with _store(tmp_path) as store:
        record = store.remember(content).record
        supersede_record(store, record.id, CorrectionRequest(
            reason='the statement is no longer true',
            expected_revisions=reviewed_revisions(store, record.id),
        ),
        )
        before = store.get(record.id).to_dict()

        with pytest.raises(ValueError, match='matches inactive revision'):
            store.remember(content)

        assert store.get(record.id).to_dict() == before


def test_remember_times_out_when_store_lock_is_unavailable(tmp_path) -> None:
    config = store_config(tmp_path)
    config.lock_timeout_seconds = 0.01
    config.lock_retry_interval_seconds = 0.001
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


def test_a_write_in_a_call_waits_for_the_store_lock_as_long_as_the_call_allows(tmp_path) -> None:
    """Outside a call the configured limit ends this wait; inside one, only the call's deadline does."""
    import time

    from daecore.request_deadline import REPLY_RESERVE, RequestDeadline, bind_deadline

    config = store_config(tmp_path)
    config.lock_timeout_seconds = 0.01
    config.lock_retry_interval_seconds = 0.001
    store = MemoryStore(config)
    real = store._acquire_file_lock_nonblocking
    released_at = time.monotonic() + 0.2  # another process holds the store lock this long
    try:
        with mock.patch.object(store, '_acquire_file_lock_nonblocking',
                               side_effect=lambda handle: time.monotonic() >= released_at and real(handle)):
            with bind_deadline(RequestDeadline(time.perf_counter(), REPLY_RESERVE + 5.0)):
                record = store.remember('Saved once the other writer let go of the store.').record
        assert time.monotonic() >= released_at
        assert store.get(record.id) is not None
    finally:
        store.close()


def test_a_write_whose_call_has_no_time_left_refuses_at_once_while_the_store_is_held(tmp_path) -> None:
    """An in-process holder once made a write wait without end; the call's deadline now ends the wait."""
    import threading
    import time
    from concurrent.futures import ThreadPoolExecutor

    from daecore.memory.canonical.access_lock import StoreAccessBusyError
    from daecore.request_deadline import REPLY_RESERVE, RequestDeadline, bind_deadline

    with _store(tmp_path) as store:
        held, release = threading.Event(), threading.Event()

        def hold():
            with store._locked():
                held.set()
                release.wait(10)

        def write_with_no_time_left():
            with bind_deadline(RequestDeadline(time.perf_counter(), REPLY_RESERVE)):
                return store.remember('A write the busy store refuses.')

        with ThreadPoolExecutor(max_workers=2) as pool:
            holder = pool.submit(hold)
            assert held.wait(5)
            try:
                started = time.monotonic()
                with pytest.raises((MemoryStoreLockTimeout, StoreAccessBusyError)):
                    pool.submit(write_with_no_time_left).result(timeout=5)
                assert time.monotonic() - started < 1
            finally:
                release.set()
            holder.result(timeout=5)
        assert store.list_records(include_inactive=True) == []


def test_a_write_whose_call_has_no_time_left_still_takes_a_free_store(tmp_path) -> None:
    """A spent allowance ends waiting, not trying: each lock is tried once before a write refuses."""
    import time

    from daecore.request_deadline import (
        REPLY_RESERVE,
        RequestDeadline,
        bind_deadline,
        wait_allowance,
    )

    with _store(tmp_path) as store:
        with bind_deadline(RequestDeadline(time.perf_counter(), REPLY_RESERVE)):
            assert wait_allowance() == 0.0
            record = store.remember('Saved although the call has no time left to wait.').record
        assert store.get(record.id) is not None


def test_a_store_lock_fault_is_reported_at_once_and_saves_nothing(tmp_path, monkeypatch) -> None:
    import errno
    import importlib
    import os

    from daecore.memory.store import MemoryStoreLockError

    config = store_config(tmp_path)
    config.lock_timeout_seconds = 5
    store = MemoryStore(config)
    module, _, name = ('msvcrt.locking' if os.name == 'nt' else 'fcntl.flock').partition('.')
    primitive = importlib.import_module(module)
    real = getattr(primitive, name)
    attempts = 0

    def failing(fd, *args):
        nonlocal attempts
        # Only the store's own lock faults; the store-access lease taken first still works.
        try:
            own = os.path.samestat(os.fstat(fd), os.stat(store.lock_path))
        except FileNotFoundError:
            own = False
        if own:
            attempts += 1
            raise OSError(errno.EIO, os.strerror(errno.EIO))
        return real(fd, *args)

    try:
        with monkeypatch.context() as patch:
            patch.setattr(primitive, name, failing)
            with pytest.raises(MemoryStoreLockError) as raised:
                store.remember("a write the faulted lock refuses")
            assert attempts == 1
        assert raised.value.errno == errno.EIO
        assert f'the memory store lock {store.lock_path} failed' in str(raised.value)
        assert store.list_records(include_inactive=True) == []
    finally:
        store.close()
