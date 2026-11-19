"""PST-008: File-lock contention + re-entrancy tests for MemoryStore.

Covers:
- Two-thread × 100 remember() calls on the same store directory produce
  200 distinct records with no lost writes.
- activate_many() with N IDs stays at _lock_depth <= 2 at every
  observable point (re-entrancy does not recurse infinitely).
"""
from __future__ import annotations

import tempfile
import threading
import unittest
from pathlib import Path

import pytest

from daecore.memory.store import MemoryStore
from tests._helpers.memory_store import store_config


class MemoryStoreConcurrencyTests(unittest.TestCase):
    # ------------------------------------------------------------------
    # Helper
    # ------------------------------------------------------------------

    def _make_store(self, root: Path) -> MemoryStore:
        return MemoryStore(store_config(root))

    # ------------------------------------------------------------------
    # Test 1: two threads × 100 remember() calls → 200 distinct records
    # ------------------------------------------------------------------

    def test_two_threads_no_lost_writes(self):
        """200 unique contents written by 2 threads all persist."""
        # ignore_cleanup_errors: on Windows a still-open `.store.lock` handle
        # (the store releases its OS lock per-block but keeps the file handle
        # until GC, not an explicit close) can block the tempdir unlink AFTER
        # the assertions have already passed — a teardown race, not a
        # correctness failure. Applied to every tempdir in this file.
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
            root = Path(td)
            store = self._make_store(root)

            errors: list[Exception] = []
            written_ids: list[str] = []
            id_lock = threading.Lock()

            def worker(thread_idx: int) -> None:
                for i in range(100):
                    # Each content string is globally unique → 200 distinct records.
                    content = f"thread-{thread_idx}-record-{i:03d}"
                    try:
                        record = store.remember(
                            content,
                        ).record
                        with id_lock:
                            written_ids.append(record.id)
                    except Exception as exc:  # noqa: BLE001 - a worker's failure is collected and asserted
                        with id_lock:
                            errors.append(exc)

            t0 = threading.Thread(target=worker, args=(0,))
            t1 = threading.Thread(target=worker, args=(1,))
            t0.start()
            t1.start()
            t0.join(timeout=30)
            t1.join(timeout=30)

            self.assertFalse(t0.is_alive() or t1.is_alive(), 'worker join timed out')
            self.assertFalse(errors, f"Worker exceptions: {errors}")
            self.assertEqual(
                len(written_ids),
                200,
                f"Expected 200 written IDs, got {len(written_ids)}",
            )

            # Re-read from disk to confirm persistence (not just in-memory cache).
            reload = self._make_store(root)
            all_records = reload.list_records(include_inactive=True)
            self.assertEqual(
                len(all_records),
                200,
                f"Expected 200 records on disk, found {len(all_records)}",
            )
            # Verify no ID collisions (all IDs must be distinct).
            self.assertEqual(
                len(set(r.id for r in all_records)),
                200,
                "Duplicate record IDs found — content hash collision or lost write",
            )

    @pytest.mark.usefixtures('canonical_store_authority')
    def test_reading_a_memory_does_not_cut_short_another_read_on_the_stores_connection(self):
        """Threads share the store's connection, so a read must not end a transaction on it: that would reset a
        statement another thread is still fetching, which is how one writer's read failed the other's write."""
        from daecore.memory.correction import supersede_record
        from daecore.memory.correction_request import CorrectionRequest, Replacement
        from tests._helpers.memory_revisions import reviewed_revisions

        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
            store = self._make_store(Path(td))
            saved = [store.remember(f'shared-connection-{i}').record.id for i in range(3)]
            winner = store.get(saved[0])
            supersede_record(store, saved[1], CorrectionRequest(
                reason='The policy changed.', expected_revisions=reviewed_revisions(store, saved[1], winner=winner),
            ), replacement=Replacement(winner))
            conn = store.database._connection()
            other_read = conn.execute('SELECT id FROM records ORDER BY id')
            first = other_read.fetchone()[0]

            statements = []
            conn.set_trace_callback(statements.append)
            try:
                self.assertEqual(store.get(winner.id).linked_memory_ids, [saved[1]])
            finally:
                conn.set_trace_callback(None)
            self.assertEqual(len(statements), 1, statements)
            self.assertIsNotNone(store.observe(saved[1]))
            self.assertEqual(len(store.list_records(include_inactive=True)), 3)

            self.assertEqual(sorted([first, *(row[0] for row in other_read.fetchall())]), sorted(saved))

    def test_a_write_reads_the_stores_connection_only_while_it_holds_the_writer_lock(self):
        """A write's own check of the store runs under the writer lock, so no write in another thread can roll
        back on the shared connection while that check is reading it."""
        from unittest import mock

        from daecore.memory.canonical.errors import MemoryStoreLockTimeout

        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
            store = self._make_store(Path(td))
            store.remember('lock-order-first')
            read_floor = store.database.erasure_generation_floor
            writer = threading.current_thread()
            lock_was_held: list[bool] = []

            def contend() -> None:
                try:
                    with store._locked_store(timeout_seconds=0):
                        lock_was_held.append(False)
                except MemoryStoreLockTimeout:
                    lock_was_held.append(True)

            def observed(**options):
                if threading.current_thread() is writer:
                    other = threading.Thread(target=contend)
                    other.start()
                    other.join(timeout=30)
                    self.assertFalse(other.is_alive(), 'writer-lock contender did not finish')
                return read_floor(**options)

            with mock.patch.object(store.database, 'erasure_generation_floor', observed):
                store.remember('lock-order-second')

            self.assertTrue(lock_was_held)
            self.assertTrue(all(lock_was_held), lock_was_held)

    # ------------------------------------------------------------------
    # Test 2: live batch operation re-entrancy — _lock_depth ≤ 2
    # ------------------------------------------------------------------

    def test_batch_write_lock_depth_bounded(self):
        """A live domain operation may safely re-enter the held store lock."""
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
            root = Path(td)
            store = self._make_store(root)

            # Seed N records.
            N = 10
            for i in range(N):
                store.remember(f"re-entrancy-probe-{i}")

            observed_depths: list[int] = []

            # Patch _locked to observe _lock_depth at each entry.
            original_locked = store._locked.__func__  # type: ignore[attr-defined]

            def patched_locked(self_inner):
                ctx = original_locked(self_inner)

                class _DepthObserver:
                    def __enter__(_self):
                        inner_ctx = ctx.__enter__()
                        observed_depths.append(self_inner._lock_depth)
                        return inner_ctx

                    def __exit__(_self, *args):
                        return ctx.__exit__(*args)

                return _DepthObserver()

            import types as _types
            store._locked = _types.MethodType(patched_locked, store)

            # An ordinary write must re-enter the already held store lock.
            with store._locked():
                for i in range(N):
                    store.remember(f"re-entrancy-probe-{i}")

            self.assertIn(2, observed_depths)
            max_depth = max(observed_depths)
            self.assertLessEqual(
                max_depth,
                2,
                f"_lock_depth exceeded 2 during writes: max observed = "
                f"{max_depth}. Depths: {observed_depths}",
            )

    # ------------------------------------------------------------------
    # Test 3: batch-write re-entrancy — does NOT deadlock (RLock)
    # ------------------------------------------------------------------

    def test_a_batch_write_does_not_deadlock(self):
        """The batch writers re-enter the store lock and must not deadlock."""
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
            root = Path(td)
            store = self._make_store(root)

            record_ids: list[str] = []
            for i in range(5):
                rec = store.remember(
                    f"deadlock-probe-{i}",
                ).record
                record_ids.append(rec.id)

            result: list = []
            exc_holder: list[Exception] = []

            def run():
                try:
                    with store._locked():
                        for i in range(5):
                            result.append(store.remember(f"deadlock-probe-{i}").record.id)
                except Exception as exc:  # noqa: BLE001 - a worker's failure is collected and asserted
                    exc_holder.append(exc)

            t = threading.Thread(target=run)
            t.start()
            t.join(timeout=10)

            self.assertFalse(
                t.is_alive(),
                "a batch write deadlocked (thread still alive after 10s)",
            )
            self.assertFalse(exc_holder, f"batch write raised: {exc_holder}")
            self.assertEqual(result, record_ids)
