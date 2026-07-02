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

from daecore.memory import MemoryEventType, MemoryStore, MemoryTier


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
                        # Declared types skip the free-form comprehension
                        # classifier: this is a file-lock contention test
                        # (PST-008), not a classifier-throughput test. Real
                        # ONNX classify here would make the test slow and
                        # environment-dependent (only when the bundle is
                        # staged), and concurrent classifier inference has its
                        # own dedicated coverage (test_locked_session,
                        # test_write_classifier_warmup).
                        record = store.remember(
                            content,
                            types=["observation"],
                            tier=MemoryTier.SHORT,
                            source="agent",
                        )
                        with id_lock:
                            written_ids.append(record.id)
                    except Exception as exc:  # noqa: BLE001
                        with id_lock:
                            errors.append(exc)

            t0 = threading.Thread(target=worker, args=(0,))
            t1 = threading.Thread(target=worker, args=(1,))
            t0.start()
            t1.start()
            t0.join(timeout=30)
            t1.join(timeout=30)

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

    def test_activate_many_lock_depth_bounded(self):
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
                    source="agent",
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

            store.activate_many(
                record_ids,
                MemoryEventType.USED,
                coactivate_all=False,
            )

            self.assertTrue(
                len(observed_depths) > 0,
                "No lock-depth observations recorded — patch did not fire",
            )
            max_depth = max(observed_depths)
            self.assertLessEqual(
                max_depth,
                2,
                f"_lock_depth exceeded 2 during activate_many: max observed = {max_depth}. "
                f"Depths: {observed_depths}",
            )

    # ------------------------------------------------------------------
    # Test 3: activate_many re-entrancy — does NOT deadlock (RLock)
    # ------------------------------------------------------------------

    def test_activate_many_does_not_deadlock(self):
        """activate_many with coactivate_all=True completes without deadlock."""
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
            root = Path(td)
            store = self._make_store(root)

            record_ids: list[str] = []
            for i in range(5):
                rec = store.remember(
                    f"deadlock-probe-{i}",
                    tier=MemoryTier.SHORT,
                    source="agent",
                )
                record_ids.append(rec.id)

            result: list = []
            exc_holder: list[Exception] = []

            def run():
                try:
                    activated = store.activate_many(
                        record_ids,
                        MemoryEventType.USED,
                        coactivate_all=True,
                    )
                    result.extend(activated)
                except Exception as exc:  # noqa: BLE001
                    exc_holder.append(exc)

            t = threading.Thread(target=run)
            t.start()
            t.join(timeout=10)

            self.assertFalse(t.is_alive(), "activate_many deadlocked (thread still alive after 10s)")
            self.assertFalse(exc_holder, f"activate_many raised: {exc_holder}")
            self.assertEqual(len(result), 5, f"Expected 5 activations, got {len(result)}")

    # ------------------------------------------------------------------
    # Test 4: merge_from atomicity — records and events stay consistent
    # ------------------------------------------------------------------

    def test_merge_from_records_and_events_stay_consistent_under_concurrent_calls(self):
        """PST-006 — merge_from must be atomic so records.jsonl and events.jsonl can't diverge.

        Two threads each merge 20 distinct records from separate source stores into
        a shared destination store. After both merges complete, every event that
        references a real record_id must point at a record that exists on disk, and
        every merged record must have at least one corresponding event.

        The __migration__ provenance event uses record_id='__migration__' (a
        synthetic sentinel, not a real record) and is excluded from the bijection
        check — only real-record events are validated.
        """
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as main_dir, \
             tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as src_a_dir, \
             tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as src_b_dir:
            main = self._make_store(Path(main_dir))
            src_a = self._make_store(Path(src_a_dir))
            src_b = self._make_store(Path(src_b_dir))

            # Seed each source with 20 distinct records (globally unique content).
            for i in range(20):
                src_a.remember(f"src-a-record-{i:03d}", source="agent")
                src_b.remember(f"src-b-record-{i:03d}", source="agent")

            errors: list[Exception] = []

            def merger(other):
                try:
                    main.merge_from(other)
                except Exception as exc:  # noqa: BLE001
                    errors.append(exc)

            t_a = threading.Thread(target=merger, args=(src_a,))
            t_b = threading.Thread(target=merger, args=(src_b,))
            t_a.start()
            t_b.start()
            t_a.join(timeout=60)
            t_b.join(timeout=60)

            self.assertFalse(t_a.is_alive(), "merge_from thread A hung (timeout 60s)")
            self.assertFalse(t_b.is_alive(), "merge_from thread B hung (timeout 60s)")
            self.assertFalse(errors, f"merge_from raised: {errors}")

            # Read from disk — not from in-memory caches.
            all_records = main.list_records(include_inactive=True)
            record_ids = {r.id for r in all_records}

            # Gather all events; exclude synthetic __migration__ sentinels and
            # any events whose record_id is empty/None.
            all_events = main.list_events()
            real_events = [
                e for e in all_events
                if e.record_id and not e.record_id.startswith('__')
            ]
            event_record_ids = {e.record_id for e in real_events}

            # Every event referencing a real record must point at a record that exists.
            orphan_event_refs = event_record_ids - record_ids
            self.assertFalse(
                orphan_event_refs,
                f"Events reference record IDs that do not exist in records.jsonl: "
                f"{orphan_event_refs}",
            )

            # Every merged record must have at least one corresponding event
            # (remember() emits a CREATED event per new record via _append_event_unlocked).
            records_without_events = record_ids - event_record_ids
            self.assertFalse(
                records_without_events,
                f"records.jsonl contains records with no matching event in events.jsonl: "
                f"{records_without_events}",
            )

            # Sanity: both sources contributed records (no silent drop).
            self.assertEqual(
                len(all_records),
                40,
                f"Expected 40 records (20 src-a + 20 src-b), found {len(all_records)}",
            )
