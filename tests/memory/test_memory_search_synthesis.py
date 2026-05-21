"""Adaptive three-layer memory lifecycle tests."""
from __future__ import annotations

import tempfile
import types
import unittest
from datetime import UTC, datetime
from pathlib import Path

from daecore.memory import (
    MemoryEventType,
    MemoryState,
    MemoryStore,
    MemoryTier,
    memory_budget_report,
    memory_compaction_plan,
    search_memory,
    synthesize_coactivations,
)


def _config(root: Path):
    return types.SimpleNamespace(repo_root=root)

class MemorySearchAndSynthesisTests(unittest.TestCase):
    def test_search_prefers_reinforced_memory_over_unvalidated_match(self):
        now = datetime(2026, 5, 7, tzinfo=UTC)
        with tempfile.TemporaryDirectory() as td:
            store = MemoryStore(_config(Path(td)))
            weak = store.remember("Run Daecore parity check eventually.", tier=MemoryTier.SHORT, now=now)
            strong = store.remember(
                "Run sync_to_public.py --check after Daecore implementation changes.",
                tier=MemoryTier.SHORT,
                now=now,
            )
            for _ in range(3):
                store.activate(strong.id, MemoryEventType.VALIDATED, now=now)

            hits = search_memory(store, "Daecore parity check", now=now, limit=2)

            self.assertEqual(hits[0].record.id, strong.id)
            self.assertIn(weak.id, [hit.record.id for hit in hits])

    def test_repeated_coactivation_creates_synthesized_memory_candidate(self):
        now = datetime(2026, 5, 7, tzinfo=UTC)
        with tempfile.TemporaryDirectory() as td:
            store = MemoryStore(_config(Path(td)))
            a = store.remember("Mirror Daecore implementation changes to OSS repo.", tier=MemoryTier.SHORT, now=now)
            b = store.remember("Canonical Daecore git status can be misleading.", tier=MemoryTier.SHORT, now=now)
            c = store.remember("Run sync_to_public.py --check for parity.", tier=MemoryTier.SHORT, now=now)
            for _ in range(2):
                store.activate(a.id, MemoryEventType.USED, now=now, coactivated_ids=[b.id, c.id])
                store.activate(b.id, MemoryEventType.USED, now=now, coactivated_ids=[a.id, c.id])
                store.activate(c.id, MemoryEventType.USED, now=now, coactivated_ids=[a.id, b.id])

            synthesized = synthesize_coactivations(store, now=now, threshold=2, apply=True)

            self.assertEqual(len(synthesized), 1)
            self.assertEqual(synthesized[0].tier, MemoryTier.LONG)
            self.assertEqual(synthesized[0].state, MemoryState.CANDIDATE)
            self.assertEqual(set(synthesized[0].linked_memory_ids), {a.id, b.id, c.id})
            self.assertIn("Repeatedly co-activated", synthesized[0].content)

    def test_synthesis_excludes_superseded_memory_from_new_candidate(self):
        now = datetime(2026, 5, 7, tzinfo=UTC)
        with tempfile.TemporaryDirectory() as td:
            store = MemoryStore(_config(Path(td)))
            a = store.remember("Mirror Daecore changes to OSS repo.", tier=MemoryTier.SHORT, now=now)
            b = store.remember("Canonical git status is not enough for parity.", tier=MemoryTier.LONG, now=now)
            c = store.remember("Canonical git status is enough for parity.", tier=MemoryTier.LONG, now=now)
            c.state = MemoryState.SUPERSEDED
            store.save_record(c)
            for _ in range(2):
                store.activate(a.id, MemoryEventType.USED, now=now, coactivated_ids=[b.id, c.id])
                store.activate(b.id, MemoryEventType.USED, now=now, coactivated_ids=[a.id, c.id])

            synthesized = synthesize_coactivations(store, now=now, threshold=2, apply=True)

            self.assertEqual(len(synthesized), 1)
            self.assertEqual(set(synthesized[0].linked_memory_ids), {a.id, b.id})
            self.assertNotIn(c.content, synthesized[0].content)

    def test_coactivation_edges_persist_and_drive_synthesis(self):
        now = datetime(2026, 5, 7, tzinfo=UTC)
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            store = MemoryStore(_config(root))
            a = store.remember("Mirror Daecore implementation changes to OSS repo.", tier=MemoryTier.SHORT, now=now)
            b = store.remember("Canonical Daecore git status can be misleading.", tier=MemoryTier.SHORT, now=now)
            c = store.remember("Run sync_to_public.py --check for parity.", tier=MemoryTier.SHORT, now=now)
            for _ in range(2):
                store.activate(a.id, MemoryEventType.USED, now=now, coactivated_ids=[b.id, c.id])

            edges = MemoryStore(_config(root)).list_edges()
            synthesized = synthesize_coactivations(store, now=now, threshold=2, apply=True)

            self.assertEqual(len(edges), 3)
            self.assertTrue(all(edge.activation_count == 2 for edge in edges))
            self.assertEqual(len(synthesized), 1)
            self.assertEqual(set(synthesized[0].linked_memory_ids), {a.id, b.id, c.id})
            self.assertIn("edge_ids", synthesized[0].metadata)

    def test_memory_budget_report_flags_active_caps_and_bytes(self):
        with tempfile.TemporaryDirectory() as td:
            store = MemoryStore(_config(Path(td)))
            store.remember("First working memory.", tier=MemoryTier.WORKING)
            store.remember("Second working memory.", tier=MemoryTier.WORKING)
            store.remember("Third working memory.", tier=MemoryTier.WORKING)

            report = memory_budget_report(
                store,
                active_caps={MemoryTier.WORKING: 2, MemoryTier.SHORT: 10, MemoryTier.LONG: 10},
            )

            self.assertEqual(report["tiers"]["working"]["active_count"], 3)
            self.assertEqual(report["tiers"]["working"]["active_cap"], 2)
            self.assertEqual(report["tiers"]["working"]["over_active_cap"], 1)
            self.assertGreater(report["total_bytes"], 0)
            self.assertIn("archive_candidates", report)

    def test_memory_compaction_plan_dry_run_reports_synthesis_and_archive_candidates(self):
        now = datetime(2026, 5, 7, tzinfo=UTC)
        with tempfile.TemporaryDirectory() as td:
            store = MemoryStore(_config(Path(td)))
            a = store.remember("Mirror Daecore implementation changes to OSS repo.", tier=MemoryTier.SHORT, now=now)
            b = store.remember("Canonical Daecore git status can be misleading.", tier=MemoryTier.SHORT, now=now)
            for idx in range(3):
                store.remember(f"Temporary working memory {idx}.", tier=MemoryTier.WORKING, now=now)
            for _ in range(2):
                store.activate(a.id, MemoryEventType.USED, now=now, coactivated_ids=[b.id])

            plan = memory_compaction_plan(
                store,
                now=now,
                active_caps={MemoryTier.WORKING: 2, MemoryTier.SHORT: 10, MemoryTier.LONG: 10},
            )

            self.assertEqual(plan["applied"], False)
            self.assertGreaterEqual(len(plan["synthesis_candidates"]), 1)
            self.assertEqual(len(plan["archive_candidates"]), 1)
