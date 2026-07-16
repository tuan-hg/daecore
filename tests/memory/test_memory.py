"""Adaptive three-layer memory lifecycle tests."""
from __future__ import annotations

import tempfile
import types
import unittest
from datetime import UTC, datetime, timedelta
from pathlib import Path
from unittest import mock

from daecore.memory import (
    MemoryEventType,
    MemoryState,
    MemoryStore,
    MemoryStoreLockTimeout,
    MemoryTier,
    apply_decay,
)


def _config(root: Path):
    return types.SimpleNamespace(repo_root=root)

class MemoryStoreTests(unittest.TestCase):
    def test_remember_persists_generated_memory_records(self):
        with tempfile.TemporaryDirectory() as td:
            store = MemoryStore(_config(Path(td)))

            record = store.remember(
                "Mirror Daecore changes to the sibling OSS repo.",
                tier=MemoryTier.SHORT,
                source="agent",
                tags=["mirror", "daecore"],
            )
            loaded = MemoryStore(_config(Path(td))).get(record.id)

            self.assertEqual(record.tier, MemoryTier.SHORT)
            self.assertEqual(record.state, MemoryState.ACTIVE)
            self.assertIsNotNone(loaded)
            self.assertEqual(loaded.content, record.content)
            self.assertEqual(loaded.tags, ["mirror", "daecore"])

    def test_duplicate_remember_reinforces_instead_of_bloating_store(self):
        with tempfile.TemporaryDirectory() as td:
            store = MemoryStore(_config(Path(td)))

            first = store.remember("Use parity check after syncing Daecore.", tier=MemoryTier.SHORT)
            second = store.remember("Use parity check after syncing Daecore.", tier=MemoryTier.SHORT)
            records = store.list_records(include_inactive=True)

            self.assertEqual(first.id, second.id)
            self.assertEqual(len(records), 1)
            self.assertGreater(second.recall_count, first.recall_count)
            self.assertGreater(second.strength, first.strength)

    def test_duplicate_remember_failure_cannot_commit_partial_reinforcement(self):
        """Metadata, activation, event, and outbox acknowledge as one unit."""
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            key = b'\x8d' * 32
            store = MemoryStore(
                _config(root), backend='sqlcipher', encryption_key=key,
            )
            first = store.remember(
                'Atomic duplicate reinforcement contract.',
                tier=MemoryTier.SHORT,
            )
            before = store.get(first.id).to_dict()
            events_before = [event.to_dict() for event in store.list_events()]
            pending_before = list(store.backend.pending_projection())

            with mock.patch.object(
                store.backend,
                'commit_activation',
                side_effect=RuntimeError('injected event write failure'),
                create=True,
            ):
                with self.assertRaisesRegex(RuntimeError, 'injected event'):
                    store.remember(
                        'Atomic duplicate reinforcement contract.',
                        tier=MemoryTier.SHORT,
                        source='second-producer',
                    )

            self.assertEqual(store.get(first.id).to_dict(), before)
            self.assertEqual(
                [event.to_dict() for event in store.list_events()],
                events_before,
            )
            self.assertEqual(store.backend.pending_projection(), pending_before)
            store.backend.close()

    def test_overload_governor_admits_burst_memory_as_short_lived_candidate(self):
        now = datetime(2026, 5, 7, tzinfo=UTC)
        with tempfile.TemporaryDirectory() as td:
            store = MemoryStore(_config(Path(td)))
            for idx in range(3):
                store.remember(
                    f"Burst memory {idx}",
                    tier=MemoryTier.SHORT,
                    now=now + timedelta(minutes=idx),
                    overload_threshold=3,
                )

            overloaded = store.remember(
                "Burst memory that should enter overload probation.",
                tier=MemoryTier.SHORT,
                now=now + timedelta(minutes=4),
                overload_threshold=3,
            )

            self.assertEqual(overloaded.state, MemoryState.CANDIDATE)
            self.assertLess(overloaded.strength, 0.55)
            self.assertLess(overloaded.base_half_life_hours, 1080.0)
            self.assertGreater(overloaded.metadata["overload"]["pressure"], 0)

    def test_content_budget_compacts_oversized_memory_into_candidate(self):
        with tempfile.TemporaryDirectory() as td:
            store = MemoryStore(_config(Path(td)))

            record = store.remember(
                "Important context. " + ("noisy detail " * 100),
                tier=MemoryTier.SHORT,
                content_byte_limit=160,
            )

            self.assertEqual(record.state, MemoryState.CANDIDATE)
            self.assertLessEqual(len(record.content.encode("utf-8")), 160)
            self.assertEqual(record.metadata["content_budget"]["truncated"], True)
            self.assertGreater(
                record.metadata["content_budget"]["original_bytes"],
                record.metadata["content_budget"]["stored_bytes"],
            )

    def test_remember_times_out_when_store_lock_is_unavailable(self):
        with tempfile.TemporaryDirectory() as td:
            store = MemoryStore(types.SimpleNamespace(
                repo_root=Path(td),
                lock_timeout_seconds=0.01,
                lock_retry_interval_seconds=0.0,
            ))

            with (
                mock.patch.object(store, "_acquire_file_lock_nonblocking", return_value=False),
                mock.patch("daecore.memory.store.time.sleep", return_value=None),
            ):
                with self.assertRaises(MemoryStoreLockTimeout):
                    store.remember(
                        "write should fail instead of hanging forever",
                        tier=MemoryTier.SHORT,
                    )

            self.assertFalse(store.records_path.exists())


class AdaptiveDecayTests(unittest.TestCase):
    def test_short_memory_decays_but_validated_activation_resists_forgetting(self):
        now = datetime(2026, 5, 7, tzinfo=UTC)
        with tempfile.TemporaryDirectory() as td:
            store = MemoryStore(_config(Path(td)))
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
                )

            report = apply_decay(store, now=now, apply=True)
            weak_after = store.get(weak.id)
            strong_after = store.get(strong.id)

            self.assertEqual(report["expired"], 0)
            self.assertEqual(weak_after.state, MemoryState.DECAYED)
            self.assertEqual(strong_after.state, MemoryState.ACTIVE)
            self.assertGreater(strong_after.strength, weak_after.strength)
            self.assertGreater(strong_after.base_half_life_hours, weak_after.base_half_life_hours)

    def test_recalled_only_is_weak_reinforcement(self):
        now = datetime(2026, 5, 7, tzinfo=UTC)
        with tempfile.TemporaryDirectory() as td:
            store = MemoryStore(_config(Path(td)))
            record = store.remember("Maybe useful memory.", tier=MemoryTier.SHORT, now=now)

            recalled = store.activate(record.id, MemoryEventType.RECALLED, now=now)
            used = store.activate(record.id, MemoryEventType.USED, now=now)

            self.assertGreater(used.strength, recalled.strength)
            self.assertGreater(used.successful_use_count, recalled.successful_use_count)
