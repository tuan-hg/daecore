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
            store.remember("First working memory.", tier=MemoryTier.SHORT)
            store.remember("Second working memory.", tier=MemoryTier.SHORT)
            store.remember("Third working memory.", tier=MemoryTier.SHORT)

            report = memory_budget_report(
                store,
                active_caps={MemoryTier.SHORT: 2, MemoryTier.LONG: 10},
            )

            self.assertEqual(report["tiers"]["short"]["active_count"], 3)
            self.assertEqual(report["tiers"]["short"]["active_cap"], 2)
            self.assertEqual(report["tiers"]["short"]["over_active_cap"], 1)
            self.assertGreater(report["total_bytes"], 0)
            self.assertIn("archive_candidates", report)

    def test_memory_compaction_plan_dry_run_reports_synthesis_and_archive_candidates(self):
        now = datetime(2026, 5, 7, tzinfo=UTC)
        with tempfile.TemporaryDirectory() as td:
            store = MemoryStore(_config(Path(td)))
            a = store.remember("Mirror Daecore implementation changes to OSS repo.", tier=MemoryTier.LONG, now=now)
            b = store.remember("Canonical Daecore git status can be misleading.", tier=MemoryTier.LONG, now=now)
            for idx in range(3):
                store.remember(f"Temporary working memory {idx}.", tier=MemoryTier.SHORT, now=now)
            for _ in range(2):
                store.activate(a.id, MemoryEventType.USED, now=now, coactivated_ids=[b.id])

            plan = memory_compaction_plan(
                store,
                now=now,
                active_caps={MemoryTier.SHORT: 2, MemoryTier.LONG: 10},
            )

            self.assertEqual(plan["applied"], False)
            self.assertGreaterEqual(len(plan["synthesis_candidates"]), 1)
            self.assertEqual(len(plan["archive_candidates"]), 1)


class TokenizerEdgePunctuationTests(unittest.TestCase):
    """The lexical scorer's tokenizer must not let prose punctuation hide a term.

    `_TOKEN_RE` keeps `.` `/` `-` inside tokens so identifiers survive whole;
    the regression is that it ALSO captured them at a token edge, so a clean
    query token (`stripe`) missed a punctuated record token (`stripe.`).
    """

    def test_edge_punctuation_stripped_but_internal_separators_kept(self):
        from daecore.memory.search import _tokens

        # Trailing prose punctuation is stripped — the bug that hid the term.
        self.assertEqual(_tokens("Report."), {"report"})
        self.assertEqual(_tokens("end- foo)"), {"end", "foo"})
        # Internal separators are PRESERVED so identifiers stay one token.
        self.assertEqual(
            _tokens("file.py a/b/c some-flag"),
            {"file.py", "a/b/c", "some-flag"},
        )

    def test_resolve_history_admits_relevance_matched_predecessors(self):
        # resolve_history augments an as_of read with SUPERSEDED predecessors by
        # RELEVANCE only (membership-monotone) — no content_types stamp gate.
        # A query-relevant superseded predecessor surfaces regardless of its facet.
        from daecore.memory.as_of import resolve_history
        from daecore.memory.correction import supersede_record
        now = datetime(2026, 1, 1, tzinfo=UTC)
        at = datetime(2026, 2, 1, tzinfo=UTC)
        with tempfile.TemporaryDirectory() as td:
            store = MemoryStore(_config(Path(td)))
            old = store.remember(
                'Adopt the alphaproto protocol.',
                tier=MemoryTier.LONG,
                now=now,
                types=['decision'],
                facet_posteriors={'decision': 0.95},
                classifier_version='test-classifier-v1',
                tau_version='test-tau-v1',
            )
            winner = store.remember('Adopt the betaproto protocol.', tier=MemoryTier.LONG)
            supersede_record(store, old.id, reason='changed', winner=winner,
                             winner_created=True)

            # The relevant 'decision' predecessor surfaces with no facet argument.
            out, sub, _, _ = resolve_history([], 'alphaproto', at, store)
            self.assertIn('alphaproto', ' '.join(i['text'] for i in out))

    def test_search_matches_term_with_trailing_sentence_period(self):
        now = datetime(2026, 5, 7, tzinfo=UTC)
        with tempfile.TemporaryDirectory() as td:
            store = MemoryStore(_config(Path(td)))
            hit = store.remember(
                "The scheduler uses cron.", tier=MemoryTier.LONG, now=now,
            )
            store.remember(
                "The scheduler uses systemd.", tier=MemoryTier.LONG, now=now,
            )

            # Query token `cron` (no period) must surface the `cron.` record;
            # before the edge-strip fix the record token was `cron.` and missed.
            hits = search_memory(store, "cron", now=now, limit=5)

            self.assertIn(hit.id, [h.record.id for h in hits])


import pytest  # noqa: E402


@pytest.fixture(autouse=True)
def _ambient_operation_authority(canonical_store_authority):
    """Run every test in this module under the registered production
    capability for the surfaces it drives; direct backend and protocol
    writes are guarded and refuse without an admitted operation."""
    yield
