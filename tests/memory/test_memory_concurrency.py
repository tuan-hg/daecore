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
import types
import unittest
from pathlib import Path
from unittest import mock

from daecore.memory import MemoryTier
from daecore.memory.store import MemoryStore


def _config(root: Path):
    return types.SimpleNamespace(repo_root=root)


class MemoryStoreConcurrencyTests(unittest.TestCase):
    # ------------------------------------------------------------------
    # Helper
    # ------------------------------------------------------------------

    def _make_store(self, root: Path) -> MemoryStore:
        return MemoryStore(_config(root))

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
                        # The classifier is patched off around the workers:
                        # this is a file-lock contention test, not a
                        # classifier-throughput test. Concurrent classifier
                        # inference has dedicated coverage elsewhere.
                        record = store.remember(
                            content,
                            content_types=["observation"],
                            tier=MemoryTier.SHORT,
                        )
                        with id_lock:
                            written_ids.append(record.id)
                    except Exception as exc:  # noqa: BLE001
                        with id_lock:
                            errors.append(exc)

            with mock.patch(
                'daecore.memory.engine._get_write_classifier',
                return_value=None,
            ):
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

    # ------------------------------------------------------------------
    # Test 2: activate_many re-entrancy — _lock_depth ≤ 2
    # ------------------------------------------------------------------

    def test_batch_write_lock_depth_bounded(self):
        """_lock_depth never exceeds 2 during activate_many (re-entrancy safe)."""
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
            root = Path(td)
            store = self._make_store(root)

            # Seed N records.
            N = 10
            record_ids: list[str] = []
            for i in range(N):
                rec = store.remember(
                    f"re-entrancy-probe-{i}",
                    tier=MemoryTier.SHORT,
                )
                record_ids.append(rec.id)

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

            # Coactivation is the surviving batch write: one call touching
            # every named record plus the edges between them.
            store.reinforce_edges(record_ids)

            self.assertTrue(
                len(observed_depths) > 0,
                "No lock-depth observations recorded — patch did not fire",
            )
            max_depth = max(observed_depths)
            self.assertLessEqual(
                max_depth,
                2,
                f"_lock_depth exceeded 2 during reinforce_edges: max observed = "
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
                    tier=MemoryTier.SHORT,
                )
                record_ids.append(rec.id)

            result: list = []
            exc_holder: list[Exception] = []

            def run():
                try:
                    edges = store.reinforce_edges(record_ids)
                    result.extend(edges)
                    # A second batch writer over the same records, in the same
                    # thread, exercises the re-entrant path directly.
                    store.update_many(
                        [store.get(record_id) for record_id in record_ids],
                    )
                except Exception as exc:  # noqa: BLE001
                    exc_holder.append(exc)

            t = threading.Thread(target=run)
            t.start()
            t.join(timeout=10)

            self.assertFalse(
                t.is_alive(),
                "a batch write deadlocked (thread still alive after 10s)",
            )
            self.assertFalse(exc_holder, f"batch write raised: {exc_holder}")
            # Five records fully connected -> one edge per unordered pair.
            self.assertEqual(len(result), 10, f"Expected 10 edges, got {len(result)}")

    # (The former Test 4 exercised merge_from atomicity; the cross-store merge
    # primitive was retired with the legacy per-repo memory migration.)
