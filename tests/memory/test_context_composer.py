"""Two-channel corpus + generated-memory context composition tests."""
from __future__ import annotations

import json
import tempfile
import types
import unittest
from datetime import UTC, datetime
from pathlib import Path

from daecore.eval.context import (
    capture_context_bundles_for_cases,
    evaluate_context_bundle_cases,
)
from daecore.eval.memory import load_memory_golden_set
from daecore.memory import MemoryEventType, MemoryStore, MemoryTier
from daecore.memory.search import MemorySearchHit
from daecore.retrieval.context_composer import (
    compose_context_bundle,
    render_context_bundle,
    retrieve_memory_context,
)


def _config(root: Path):
    return types.SimpleNamespace(repo_root=root)


class ContextComposerTests(unittest.TestCase):
    def test_compose_context_keeps_canonical_and_memory_channels_separate(self):
        now = datetime(2026, 5, 7, tzinfo=UTC)
        with tempfile.TemporaryDirectory() as td:
            store = MemoryStore(_config(Path(td)))
            memory = store.remember(
                "Daecore mirror parity requires sync_to_public.py --check before claims.",
                tier=MemoryTier.LONG,
                now=now,
            )
            store.activate(memory.id, MemoryEventType.VALIDATED, now=now)
            memory_context = retrieve_memory_context(store, "Daecore mirror parity", now=now, limit=5)
            corpus_results = [{
                "chunk_id": "chunk-1",
                "text": "Canonical docs say mirror parity must be checked with sync_to_public.py.",
                "source": "rules",
                "source_path": "docs/rules.md",
                "section_path": "## Mirror parity",
                "score": 0.8,
            }]

            bundle = compose_context_bundle("Daecore mirror parity", corpus_results, memory_context)

            self.assertEqual(bundle["sections"][0]["channel"], "canonical_corpus")
            self.assertEqual(bundle["sections"][1]["channel"], "generated_memory")
            self.assertEqual(bundle["sections"][0]["items"][0]["authority"], "canonical")
            self.assertEqual(bundle["sections"][1]["items"][0]["authority"], "generated_memory")
            self.assertLess(
                bundle["sections"][1]["items"][0]["authority_score"],
                bundle["sections"][0]["items"][0]["authority_score"],
            )
            self.assertEqual(bundle["guardrails"]["canonical_precedence"], True)

    def test_local_authority_corpus_ranks_below_canonical_at_equal_score(self):
        from daecore.retrieval.context_composer import (
            CANONICAL_AUTHORITY,
            GENERATED_MEMORY_AUTHORITY,
            LOCAL_AUTHORITY,
            _corpus_item,
        )
        canon = _corpus_item({"chunk_id": "c", "text": "x", "score": 0.8, "authority": "canonical"})
        local = _corpus_item({"chunk_id": "l", "text": "y", "score": 0.8, "authority": "local"})
        imported = _corpus_item({"chunk_id": "i", "text": "z", "score": 0.8, "authority": "imported"})
        unstamped = _corpus_item({"chunk_id": "u", "text": "w", "score": 0.8})  # no facet
        # 'unknown' = discovery-admitted, no authority signal (the discovery floor).
        # Must NOT score canonical, and must rank BELOW operator-declared content.
        discovered = _corpus_item({"chunk_id": "d", "text": "v", "score": 0.8, "authority": "unknown"})
        self.assertEqual(canon["authority_score"], CANONICAL_AUTHORITY)
        self.assertEqual(local["authority_score"], LOCAL_AUTHORITY)
        self.assertEqual(imported["authority_score"], LOCAL_AUTHORITY)
        self.assertEqual(unstamped["authority_score"], CANONICAL_AUTHORITY)  # None → canonical
        self.assertEqual(discovered["authority_score"], GENERATED_MEMORY_AUTHORITY)
        self.assertLess(discovered["authority_score"], LOCAL_AUTHORITY)  # not over-trusted
        self.assertGreater(canon["composite_score"], local["composite_score"])
        self.assertGreater(local["composite_score"], discovered["composite_score"])  # discovery floor honored
        self.assertEqual(local["authority"], "local")

    def test_cross_channel_precedence_is_structural_not_numeric(self):
        # Precedence is a section-structure guarantee (corpus renders
        # before memory; corpus authority strictly higher), never a numeric
        # cross-channel score comparison. A memory item with a HIGHER carried
        # retrieval score than every corpus item must not break precedence.
        bundle = compose_context_bundle(
            "q",
            [{"chunk_id": "c", "text": "canon", "source": "rules",
              "source_path": "docs/rules.md", "score": 0.4, "authority": "local"}],
            {"items": [{"memory_id": "m", "text": "mem", "tier": "long",
                        "state": "active", "source": "generated_memory",
                        "score": 0.99, "authority_score": 0.68}],
             "filtered_total": 0, "filtered_reasons": {}},
        )
        self.assertEqual(bundle["sections"][0]["channel"], "canonical_corpus")
        self.assertTrue(bundle["guardrails"]["canonical_precedence"])

    def test_retrieve_memory_context_filters_unvalidated_candidates_and_overload(self):
        now = datetime(2026, 5, 7, tzinfo=UTC)
        with tempfile.TemporaryDirectory() as td:
            store = MemoryStore(_config(Path(td)))
            trusted = store.remember(
                "Trusted memory retrieval baseline should be evaluated before tuning.",
                tier=MemoryTier.LONG,
                now=now,
            )
            store.activate(trusted.id, MemoryEventType.VALIDATED, now=now)
            noisy = store.remember(
                "Noisy overload candidate memory retrieval baseline should stay out of context.",
                tier=MemoryTier.SHORT,
                now=now,
                overload_threshold=0,
                overload_window_hours=24,
            )

            memory_context = retrieve_memory_context(store, "memory retrieval baseline", now=now, limit=5)

            memory_ids = {item["memory_id"] for item in memory_context["items"]}
            self.assertIn(trusted.id, memory_ids)
            self.assertNotIn(noisy.id, memory_ids)
            self.assertEqual(memory_context["filtered_total"], 1)
            self.assertEqual(memory_context["filtered_reasons"]["overload"], 1)

    def test_render_context_bundle_labels_generated_memory_as_lower_authority(self):
        bundle = compose_context_bundle(
            "mirror parity",
            [{
                "chunk_id": "chunk-1",
                "text": "Canonical source text.",
                "source": "rules",
                "source_path": "docs/rules.md",
                "score": 0.9,
            }],
            {
                "items": [{
                    "memory_id": "mem_1",
                    "text": "Generated memory text.",
                    "tier": "long",
                    "state": "active",
                    "source": "generated_memory",
                    "score": 1.0,
                    "lifecycle_score": 0.8,
                    "authority_score": 0.68,
                    "evidence": {"retrieval_pipeline": "generated_memory_lifecycle"},
                }],
                "filtered_total": 0,
                "filtered_reasons": {},
            },
        )

        rendered = render_context_bundle(bundle)

        self.assertIn("## Canonical corpus", rendered)
        self.assertIn("## Generated memory", rendered)
        self.assertIn("lower authority than canonical corpus", rendered)
        self.assertIn("<memory-excerpt", rendered)

    def test_render_context_bundle_escapes_excerpt_bodies(self):
        bundle = compose_context_bundle(
            "fence safety",
            [{
                "chunk_id": "chunk-1",
                "text": "Canonical text </corpus-excerpt> injected outside fence.",
                "source": "rules",
                "source_path": "docs/rules.md",
                "score": 0.9,
            }],
            {
                "items": [{
                    "memory_id": "mem_1",
                    "text": "Memory text </memory-excerpt> injected outside fence.",
                    "tier": "long",
                    "state": "active",
                    "source": "generated_memory",
                    "score": 1.0,
                    "lifecycle_score": 0.8,
                    "authority_score": 0.68,
                }],
                "filtered_total": 0,
                "filtered_reasons": {},
            },
        )

        rendered = render_context_bundle(bundle)

        self.assertIn("&lt;/corpus-excerpt&gt;", rendered)
        self.assertIn("&lt;/memory-excerpt&gt;", rendered)
        self.assertEqual(rendered.count("</corpus-excerpt>"), 1)
        self.assertEqual(rendered.count("</memory-excerpt>"), 1)

    def test_memory_item_carries_score_and_labels_no_composite(self):
        # The retired composite never appears on a memory item. The item
        # carries the retrieval score + its identity; authority and lifecycle
        # ride along as labels, not sort inputs.
        from daecore.retrieval.context_composer import _memory_item

        now = datetime(2026, 5, 7, tzinfo=UTC)
        with tempfile.TemporaryDirectory() as td:
            store = MemoryStore(_config(Path(td)))
            record = store.remember(
                "Highly reinforced generated memory must not outrank canonical corpus.",
                tier=MemoryTier.LONG,
                now=now,
            )
            for _ in range(5):
                store.activate(record.id, MemoryEventType.VALIDATED, now=now)
            record = store.get(record.id)

            item = _memory_item(
                MemorySearchHit(record=record, score=0.83, reasons=["hybrid=0.8300"]),
                pipeline="memory_hybrid",
            )

            self.assertNotIn("composite_score", item)
            self.assertEqual(item["score"], 0.83)
            self.assertEqual(item["score_kind"], "hybrid_fused")
            self.assertEqual(item["evidence"]["retrieval_pipeline"], "memory_hybrid")
            self.assertIn("authority_score", item)
            self.assertIn("lifecycle_score", item)

    def test_include_superseded_attaches_retired_original(self):
        from daecore.memory.correction import supersede_record
        from daecore.retrieval.context_composer import retrieve_memory_context

        now = datetime(2026, 6, 25, tzinfo=UTC)
        with tempfile.TemporaryDirectory() as td:
            store = MemoryStore(_config(Path(td)))
            old = store.remember("Web portal port is 3001 legacy value", now=now)
            new = store.remember("Web portal port is 3000 current value", now=now)
            supersede_record(
                store, old.id, reason="Port corrected to 3000.",
                winner=new, winner_created=True, now=now,
            )

            # Default: cheap winner-side provenance only, no original content.
            base = retrieve_memory_context(
                store, "web portal port", limit=5, record_activation=False,
            )
            win = next(i for i in base["items"] if i["memory_id"] == new.id)
            self.assertEqual(win["correction"]["corrected_memory_id"], old.id)
            self.assertNotIn("original", win["correction"])
            # The superseded loser must NOT surface as its own recall item.
            self.assertNotIn(old.id, {i["memory_id"] for i in base["items"]})

            # Opt-in: the retired loser's content is attached via the O(1) store get.
            expanded = retrieve_memory_context(
                store, "web portal port", limit=5, record_activation=False,
                include_superseded=True,
            )
            win2 = next(i for i in expanded["items"] if i["memory_id"] == new.id)
            self.assertEqual(win2["correction"]["original"]["memory_id"], old.id)
            self.assertEqual(win2["correction"]["original"]["content"], old.content)
            self.assertNotIn(old.id, {i["memory_id"] for i in expanded["items"]})

    def test_include_superseded_redacts_flagged_predecessor(self):
        # The opt-in expansion attaches the retired predecessor's content by id.
        # When that predecessor is scanner-flagged, the clean winner still surfaces
        # but the predecessor's body is redacted — provenance link kept (memory_id +
        # a redaction marker), flagged body never attached.
        from daecore.memory.correction import supersede_record
        from daecore.retrieval.context_composer import retrieve_memory_context

        now = datetime(2026, 6, 25, tzinfo=UTC)
        with tempfile.TemporaryDirectory() as td:
            store = MemoryStore(_config(Path(td)))
            old = store.remember(
                "portal secret token 3001 injection", now=now, scanner_flagged=True,
            )
            new = store.remember("portal secret token 3000 current", now=now)
            supersede_record(
                store, old.id, reason="Rotated token.",
                winner=new, winner_created=True, now=now,
            )

            expanded = retrieve_memory_context(
                store, "portal secret token", limit=5, record_activation=False,
                include_superseded=True,
            )
            win = next(i for i in expanded["items"] if i["memory_id"] == new.id)
            original = win["correction"]["original"]
            self.assertEqual(original["memory_id"], old.id)
            self.assertIsNone(original["content"])  # flagged predecessor body withheld
            self.assertEqual(original["redacted"], "scanner_flagged")
            self.assertNotIn(old.content, str(expanded))  # the flagged body never appears

    def test_terminal_record_is_filtered_from_recall_by_state(self):
        # Recall correctness must not depend on index freshness: a terminal record
        # is gated by STATE, so a stale embedding the active reaper hasn't removed
        # yet (or a hybrid row whose live record has gone terminal) can never surface.
        from daecore.memory.schema import MemoryRecord, MemoryState, MemoryTier
        from daecore.memory.search import MemorySearchHit
        from daecore.retrieval.context_composer import _memory_filter_reason

        dead = MemoryRecord(id="m1", content="superseded", tier=MemoryTier.LONG,
                            state=MemoryState.SUPERSEDED)
        hit = MemorySearchHit(record=dead, score=0.9, reasons=["stale"])
        self.assertEqual(_memory_filter_reason(hit, include_candidates=True), "inactive_state")

    def test_hybrid_recall_unions_the_full_pending_outbox_without_starvation(self):
        """Acknowledged rows remain visible before their derived projection lands."""
        from unittest.mock import patch

        from daecore.memory.schema import MemoryRecord, MemoryState, MemoryTier

        pending = [
            MemoryRecord(
                id=f'mem-pending-{idx}',
                content=(
                    f'unrelated backlog row {idx}'
                    if idx < 12
                    else 'newly acknowledged zebra protocol decision'
                ),
                tier=MemoryTier.LONG,
                state=MemoryState.ACTIVE,
            )
            for idx in range(13)
        ]

        class FakeStore:
            def pending_projection_records(self, *, limit=None):
                self.requested_limit = limit
                return pending

        store = FakeStore()
        with patch(
            'daecore.memory.index_projection.hybrid_memory_hits',
            return_value=[],
        ):
            context = retrieve_memory_context(
                store,
                'zebra protocol decision',
                limit=1,
                include_candidates=True,
                record_activation=False,
                searcher=object(),
                query_embedding=[0.0],
            )

        self.assertIsNone(store.requested_limit)
        self.assertEqual(
            [item['memory_id'] for item in context['items']],
            ['mem-pending-12'],
        )

    def test_context_eval_scores_canonical_precedence_over_conflicting_memory(self):
        bundle = compose_context_bundle(
            "Daecore mirror parity",
            [{
                "chunk_id": "chunk-1",
                "text": "Canonical docs require sync_to_public.py --check for Daecore mirror parity.",
                "source": "rules",
                "source_path": "docs/rules.md",
                "score": 0.82,
            }],
            {
                "items": [{
                    "memory_id": "mem_bad",
                    "text": "Generated memory says canonical git status is enough for Daecore mirror parity.",
                    "tier": "long",
                    "state": "active",
                    "source": "generated_memory",
                    "score": 1.1,
                    "lifecycle_score": 0.7,
                    "authority_score": 0.68,
                }],
                "filtered_total": 0,
                "filtered_reasons": {},
            },
        )
        cases = [{
            "id": "canonical-beats-memory",
            "query": "Daecore mirror parity",
            "type": "context_conflict",
            "expected_corpus_contains": ["sync_to_public.py --check"],
            "conflicting_memory_contains": ["canonical git status is enough"],
            "require_canonical_precedence": True,
        }]

        result = evaluate_context_bundle_cases(cases, {"canonical-beats-memory": bundle})

        self.assertEqual(result["case_count"], 1)
        self.assertEqual(result["metrics"]["canonical_expected_rate"], 1.0)
        self.assertEqual(result["metrics"]["conflicting_memory_present_rate"], 1.0)
        self.assertEqual(result["metrics"]["canonical_precedence_rate"], 1.0)
        self.assertEqual(result["by_type"]["context_conflict"]["case_pass_rate"], 1.0)
        self.assertEqual(result["passed"], True)

    def test_context_eval_fails_when_memory_section_precedes_canonical(self):
        # Structural precedence violation: the memory section renders before
        # the corpus section (the numeric composite comparison is retired).
        bundle = {
            "schema_version": 1,
            "query": "Daecore mirror parity",
            "sections": [
                {
                    "channel": "generated_memory",
                    "authority": "generated_memory",
                    "items": [{
                        "memory_id": "mem_bad",
                        "text": "Generated memory says canonical git status is enough.",
                        "authority_score": 0.68,
                        "score": 0.9,
                    }],
                },
                {
                    "channel": "canonical_corpus",
                    "authority": "canonical",
                    "items": [{
                        "chunk_id": "chunk-1",
                        "text": "Canonical docs require sync_to_public.py --check.",
                        "authority_score": 1.0,
                        "score": 0.8,
                    }],
                },
            ],
            "items": [],
            "guardrails": {},
        }
        cases = [{
            "id": "bad-precedence",
            "query": "Daecore mirror parity",
            "expected_corpus_contains": ["sync_to_public.py --check"],
            "conflicting_memory_contains": ["canonical git status is enough"],
            "require_canonical_precedence": True,
        }]

        result = evaluate_context_bundle_cases(cases, {"bad-precedence": bundle})

        self.assertEqual(result["metrics"]["canonical_precedence_rate"], 0.0)
        self.assertEqual(result["passed"], False)

    def test_context_eval_fails_when_forbidden_memory_is_admitted(self):
        bundle = compose_context_bundle(
            "memory noise",
            [],
            {
                "items": [{
                    "memory_id": "mem_noisy",
                    "text": "Noisy overload candidate should not enter composed context.",
                    "tier": "short",
                    "state": "candidate",
                    "source": "generated_memory",
                    "score": 1.0,
                    "lifecycle_score": 0.1,
                    "authority_score": 0.5,
                }],
                "filtered_total": 0,
                "filtered_reasons": {},
            },
        )
        cases = [{
            "id": "noise-suppression",
            "query": "memory noise",
            "type": "context_noise_suppression",
            "forbidden_memory_contains": ["Noisy overload candidate"],
        }]

        result = evaluate_context_bundle_cases(cases, {"noise-suppression": bundle})

        self.assertEqual(result["metrics"]["forbidden_memory_hit_rate"], 1.0)
        self.assertEqual(result["cases"][0]["forbidden_memory_found"], True)
        self.assertEqual(result["passed"], False)

    def test_checked_in_context_eval_fixture_matches_saved_baseline(self):
        root = Path(__file__).resolve().parents[2]
        fixture_dir = root / "eval" / "fixtures" / "memory_context"
        cases = load_memory_golden_set(fixture_dir / "golden.jsonl")
        bundles_payload = json.loads(
            (fixture_dir / "bundles.baseline.json").read_text(encoding="utf-8")
        )
        expected = json.loads((fixture_dir / "baseline.json").read_text(encoding="utf-8"))

        result = evaluate_context_bundle_cases(cases, bundles_payload["bundles"])

        self.assertEqual(result["metrics"], expected["metrics"])
        self.assertEqual(result["by_type"], expected["by_type"])
        self.assertEqual(result["passed"], True)

    def test_new_default_budget_caps_each_channel_independently(self):
        """Pin the 10+10 budget contract on representative inputs.

        Composer enforces a global cap of max_corpus across all corpus
        sources and max_memory across the memory channel. This test feeds
        15 corpus + 12 memory items and asserts the bundle clamps to
        10+10 with canonical precedence preserved.
        """
        corpus_results = [
            {
                "chunk_id": f"chunk-{i}",
                "text": f"canonical evidence sample {i} for the budget regression test",
                "source": "rules" if i % 2 == 0 else "decisions",
                "source_path": f"docs/{'rules' if i % 2 == 0 else 'decisions'}.md",
                "section_path": f"## Section {i}",
                # Descending scores so the top-10 slice is deterministic.
                "score": 0.95 - (i * 0.01),
            }
            for i in range(15)
        ]
        memory_items = [
            {
                "memory_id": f"mem-{i}",
                "text": f"adaptive memory sample {i} that should also clamp at 10",
                "tier": "long",
                "state": "active",
                "source": "generated_memory",
                "score": 1.0 - (i * 0.02),
                "lifecycle_score": 0.7 - (i * 0.01),
                "authority_score": 0.68,
            }
            for i in range(12)
        ]
        memory_context = {
            "items": memory_items,
            "filtered_total": 0,
            "filtered_reasons": {},
        }

        bundle = compose_context_bundle(
            "budget regression",
            corpus_results,
            memory_context,
            max_corpus=10,
            max_memory=10,
        )

        corpus_section = bundle["sections"][0]
        memory_section = bundle["sections"][1]
        self.assertEqual(corpus_section["channel"], "canonical_corpus")
        self.assertEqual(memory_section["channel"], "generated_memory")
        # Each channel clamps independently — 10 + 10 = 20 total.
        self.assertEqual(len(corpus_section["items"]), 10)
        self.assertEqual(len(memory_section["items"]), 10)
        self.assertEqual(len(bundle["items"]), 20)
        # Canonical precedence is structural: corpus section first, and every
        # corpus item carries higher authority than every memory item.
        min_corpus_authority = min(
            item["authority_score"] for item in corpus_section["items"]
        )
        max_memory_authority = max(
            item["authority_score"] for item in memory_section["items"]
        )
        self.assertGreater(min_corpus_authority, max_memory_authority)
        self.assertTrue(bundle["guardrails"]["canonical_precedence"])

    def test_new_default_budget_no_regression_on_existing_baseline_cases(self):
        """Replay the 4-fixture context golden set under the new budget.

        Captures fresh bundles from the existing fixture inputs but with
        max_corpus=10 / max_memory=10, then runs the eval framework
        assertion (canonical_precedence_rate, forbidden_memory_hit_rate).
        Regression check: the new budget does not break canonical
        precedence on the existing context-composition golden set.
        """
        root = Path(__file__).resolve().parents[2]
        fixture_dir = root / "eval" / "fixtures" / "memory_context"
        cases = load_memory_golden_set(fixture_dir / "golden.jsonl")
        baseline = json.loads(
            (fixture_dir / "bundles.baseline.json").read_text(encoding="utf-8")
        )
        # Recompose each baseline bundle's source items under the new
        # budget to validate the cap change doesn't reorder authority.
        new_budget_bundles: dict[str, dict] = {}
        for case_id, bundle in baseline["bundles"].items():
            corpus_items = bundle["sections"][0]["items"]
            memory_items = bundle["sections"][1]["items"]
            recomposed = compose_context_bundle(
                bundle["query"],
                corpus_items,
                {"items": memory_items, "filtered_total": 0, "filtered_reasons": {}},
                max_corpus=10,
                max_memory=10,
            )
            new_budget_bundles[case_id] = recomposed

        result = evaluate_context_bundle_cases(cases, new_budget_bundles)
        # The 4-fixture set includes 1 noise-suppression case where the
        # baseline bundle intentionally admits the noisy candidate to
        # exercise the metric — `passed` is False there by design.
        # Invariant: canonical_precedence_rate must stay 1.0 for every
        # conflict case under the new budget.
        self.assertEqual(result["metrics"]["canonical_precedence_rate"], 1.0)
        self.assertEqual(result["metrics"]["canonical_expected_rate"], 1.0)

    def test_capture_context_bundles_for_cases_uses_live_retrievers(self):
        now = datetime(2026, 5, 7, tzinfo=UTC)
        with tempfile.TemporaryDirectory() as td:
            store = MemoryStore(_config(Path(td)))
            memory = store.remember(
                "Generated memory says Daecore live context captures should be scored before tuning.",
                tier=MemoryTier.LONG,
                now=now,
            )
            store.activate(memory.id, MemoryEventType.VALIDATED, now=now)
            before = store.get(memory.id)
            calls: list[str] = []

            def corpus_retriever(query: str):
                calls.append(query)
                return [{
                    "chunk_id": "chunk-live",
                    "text": "Canonical docs say live context captures must be scored before tuning.",
                    "source": "rules",
                    "source_path": "docs/rules/eval.md",
                    "score": 0.81,
                }]

            payload = capture_context_bundles_for_cases(
                [{
                    "id": "live-context",
                    "query": "live context captures before tuning",
                    "type": "context_conflict",
                }],
                corpus_retriever=corpus_retriever,
                memory_store=store,
                now=now,
                max_memory=3,
            )

            bundle = payload["bundles"]["live-context"]
            self.assertEqual(payload["kind"], "daecore-context-composition-capture")
            self.assertEqual(calls, ["live context captures before tuning"])
            self.assertEqual(bundle["sections"][0]["items"][0]["chunk_id"], "chunk-live")
            self.assertEqual(bundle["sections"][1]["items"][0]["memory_id"], memory.id)
            after = store.get(memory.id)
            self.assertEqual(after.recall_count, before.recall_count)
            self.assertEqual(after.distinct_recall_queries, before.distinct_recall_queries)


class RankPreservationTests(unittest.TestCase):
    """Rank-preservation regression: the memory channel carries the hybrid stack's final
    order, labels its score identity, disables the OCI policy coefficients,
    records per-item drop dispositions, and activates exactly what it
    delivers."""

    def _hybrid_hits(self, store, ids_scores):
        from daecore.memory.search import MemorySearchHit
        return [
            MemorySearchHit(record=store.get(mid), score=score,
                            reasons=[f'hybrid={score:.4f}'])
            for mid, score in ids_scores
        ]

    def test_hybrid_order_is_carried_not_resorted(self):
        # Three validated records returned by the hybrid stack in an order that
        # CONTRADICTS both raw score order and any lifecycle/authority
        # composite — the delivered order must match the hybrid order exactly.
        from unittest.mock import patch
        now = datetime(2026, 7, 21, tzinfo=UTC)
        with tempfile.TemporaryDirectory() as td:
            store = MemoryStore(_config(Path(td)))
            ids = []
            for i in range(3):
                rec = store.remember(f"ranking fact number {i}", now=now)
                store.activate(rec.id, MemoryEventType.VALIDATED, now=now)
                ids.append(rec.id)
            hybrid_order = [(ids[1], 0.42), (ids[2], 0.91), (ids[0], 0.10)]
            with patch(
                'daecore.memory.index_projection.hybrid_memory_hits',
                return_value=self._hybrid_hits(store, hybrid_order),
            ):
                context = retrieve_memory_context(
                    store, 'ranking fact', limit=5, record_activation=False,
                    searcher=object(), query_embedding=[0.0],
                )
        delivered = [item['memory_id'] for item in context['items']]
        self.assertEqual(delivered, [ids[1], ids[2], ids[0]])
        self.assertEqual([item['rank'] for item in context['items']], [1, 2, 3])
        self.assertEqual(context['ranking_pipeline'], 'memory_hybrid')
        self.assertEqual(context['score_kind'], 'hybrid_fused')
        self.assertFalse(context['degraded'])
        self.assertIsNone(context['degradation_reason'])
        for item in context['items']:
            self.assertNotIn('composite_score', item)
            self.assertEqual(item['score_kind'], 'hybrid_fused')

    def test_hybrid_call_disables_oci_policy_coefficients(self):
        # The memory path must not inherit the corpus authority/
        # recency policy coefficients — the hybrid call carries mode='off' and
        # no workspace boost/floor.
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as td:
            store = MemoryStore(_config(Path(td)))
            captured = {}

            def fake_hits(searcher, s, query, emb, *, limit, oci_config=None):
                captured['oci_config'] = oci_config
                return []

            with patch(
                'daecore.memory.index_projection.hybrid_memory_hits',
                side_effect=fake_hits,
            ):
                retrieve_memory_context(
                    store, 'q', limit=3, record_activation=False,
                    searcher=object(), query_embedding=[0.0],
                )
        self.assertIsNotNone(captured['oci_config'])
        self.assertEqual(captured['oci_config'].mode, 'off')

    def test_lexical_fallback_is_labeled_degraded(self):
        now = datetime(2026, 7, 21, tzinfo=UTC)
        with tempfile.TemporaryDirectory() as td:
            store = MemoryStore(_config(Path(td)))
            rec = store.remember("fallback fact about widgets", now=now)
            store.activate(rec.id, MemoryEventType.VALIDATED, now=now)
            context = retrieve_memory_context(
                store, 'fallback widgets', now=now, limit=5,
                record_activation=False,
            )
        self.assertEqual(context['ranking_pipeline'], 'memory_lexical_fallback')
        self.assertEqual(context['score_kind'], 'lexical_overlap')
        self.assertTrue(context['degraded'])
        self.assertEqual(context['degradation_reason'], 'searcher_unavailable')
        for item in context['items']:
            self.assertEqual(item['score_kind'], 'lexical_overlap')

    def test_dropped_items_carry_reason_for_log_reconstruction(self):
        # Disposition substrate: lifecycle-filtered and over-limit candidates appear in
        # `dropped` with their disposition, so a query-log read reconstructs
        # why a memory did not surface without re-running retrieval.
        now = datetime(2026, 7, 21, tzinfo=UTC)
        with tempfile.TemporaryDirectory() as td:
            store = MemoryStore(_config(Path(td)))
            kept = []
            for i in range(3):
                rec = store.remember(f"widget fact number {i}", now=now)
                store.activate(rec.id, MemoryEventType.VALIDATED, now=now)
                kept.append(rec.id)
            noisy = store.remember(
                "overload widget fact should stay out", now=now,
                overload_threshold=0, overload_window_hours=24,
            )
            context = retrieve_memory_context(
                store, 'widget fact', now=now, limit=2, record_activation=False,
            )
        self.assertEqual(len(context['items']), 2)
        reasons = {d['memory_id']: d['drop_reason'] for d in context['dropped']}
        self.assertEqual(reasons.get(noisy.id), 'overload')
        self.assertIn('over_limit', reasons.values())

    def test_activation_covers_exactly_the_delivered_set(self):
        # Delivery-time activation: the returned items activate; a truncated
        # (over-limit) candidate does not.
        now = datetime(2026, 7, 21, tzinfo=UTC)
        with tempfile.TemporaryDirectory() as td:
            store = MemoryStore(_config(Path(td)))
            ids = []
            for i in range(3):
                rec = store.remember(f"gadget fact number {i}", now=now)
                store.activate(rec.id, MemoryEventType.VALIDATED, now=now)
                ids.append(rec.id)
            before = {mid: store.get(mid).recall_count for mid in ids}
            context = retrieve_memory_context(
                store, 'gadget fact', now=now, limit=2, record_activation=True,
            )
            delivered = {item['memory_id'] for item in context['items']}
            for mid in ids:
                delta = store.get(mid).recall_count - before[mid]
                if mid in delivered:
                    self.assertEqual(delta, 1, mid)
                else:
                    self.assertEqual(delta, 0, mid)

    def test_pending_projection_rows_survive_a_full_hybrid_window(self):
        # A projection backlog must never starve an acknowledged write: when
        # hybrid hits alone fill the window, the primary TAIL is trimmed and
        # the pending row keeps a delivered slot (append position, labeled).
        from unittest.mock import patch
        now = datetime(2026, 7, 21, tzinfo=UTC)
        with tempfile.TemporaryDirectory() as td:
            store = MemoryStore(_config(Path(td)))
            ids = []
            for i in range(3):
                rec = store.remember(f"anchor fact number {i}", now=now)
                store.activate(rec.id, MemoryEventType.VALIDATED, now=now)
                ids.append(rec.id)
            pending_rec = store.remember("anchor fact just acknowledged", now=now)
            store.activate(pending_rec.id, MemoryEventType.VALIDATED, now=now)
            store.pending_projection_records = (
                lambda *, limit=None: [store.get(pending_rec.id)]
            )
            hybrid_order = [(ids[0], 0.9), (ids[1], 0.8), (ids[2], 0.7)]
            with patch(
                'daecore.memory.index_projection.hybrid_memory_hits',
                return_value=self._hybrid_hits(store, hybrid_order),
            ):
                context = retrieve_memory_context(
                    store, 'anchor fact', now=now, limit=3,
                    record_activation=False,
                    searcher=object(), query_embedding=[0.0],
                )
        delivered = [item['memory_id'] for item in context['items']]
        self.assertEqual(delivered, [ids[0], ids[1], pending_rec.id])
        self.assertEqual([item['rank'] for item in context['items']], [1, 2, 3])
        self.assertTrue(context['items'][-1].get('pending_projection'))
        reasons = {d['memory_id']: d['drop_reason'] for d in context['dropped']}
        self.assertEqual(reasons.get(ids[2]), 'over_limit')
        self.assertNotIn(pending_rec.id, reasons)

    def test_pending_backlog_overflow_keeps_newest_acknowledged(self):
        # When pending rows ALONE overflow the window, the newest acknowledged
        # records win (the outbox reads oldest-first), still in append order.
        from unittest.mock import patch
        now = datetime(2026, 7, 21, tzinfo=UTC)
        with tempfile.TemporaryDirectory() as td:
            store = MemoryStore(_config(Path(td)))
            hit_rec = store.remember("beacon fact indexed", now=now)
            store.activate(hit_rec.id, MemoryEventType.VALIDATED, now=now)
            pending_ids = []
            for i in range(3):
                rec = store.remember(f"beacon fact acknowledged {i}", now=now)
                store.activate(rec.id, MemoryEventType.VALIDATED, now=now)
                pending_ids.append(rec.id)
            store.pending_projection_records = (
                lambda *, limit=None: [store.get(mid) for mid in pending_ids]
            )
            with patch(
                'daecore.memory.index_projection.hybrid_memory_hits',
                return_value=self._hybrid_hits(store, [(hit_rec.id, 0.9)]),
            ):
                context = retrieve_memory_context(
                    store, 'beacon fact', now=now, limit=2,
                    record_activation=False,
                    searcher=object(), query_embedding=[0.0],
                )
        delivered = [item['memory_id'] for item in context['items']]
        self.assertEqual(delivered, [pending_ids[1], pending_ids[2]])
        reasons = {d['memory_id']: d['drop_reason'] for d in context['dropped']}
        self.assertEqual(reasons.get(hit_rec.id), 'over_limit')
        self.assertEqual(reasons.get(pending_ids[0]), 'over_limit')


class CorpusFusedOrderTests(unittest.TestCase):
    """Corpus items rank by the searcher's fused/rerank ORDER. A BM25-only
    hit (score=None) at fused rank 0 must outrank a dense-scored hit at
    rank 1 — previously score=None mapped to 0.0 and every lexical-lane
    hit sorted below every dense hit regardless of fused rank."""

    def test_bm25_only_hit_keeps_its_fused_rank(self):
        corpus_results = [
            {"chunk_id": "bm25-top", "text": "lexical hit", "source": "docs",
             "source_path": "docs/a.md", "section_path": "## A", "score": None},
            {"chunk_id": "dense-second", "text": "dense hit", "source": "docs",
             "source_path": "docs/b.md", "section_path": "## B", "score": 0.95},
        ]
        bundle = compose_context_bundle("q", corpus_results, {"items": []})
        ordered = [i["chunk_id"] for i in bundle["sections"][0]["items"]]
        self.assertEqual(ordered, ["bm25-top", "dense-second"])

    def test_memory_channel_carries_incoming_order_uncut(self):
        # The memory section preserves the retrieval stack's incoming
        # order — a lower-scored item that arrived first stays first (no
        # composite re-sort, no score re-sort).
        memory_items = [
            {"memory_id": "m-first", "text": "arrived first", "tier": "long",
             "state": "active", "source": "generated_memory", "score": 0.2,
             "authority_score": 0.68},
            {"memory_id": "m-second", "text": "arrived second", "tier": "long",
             "state": "active", "source": "generated_memory", "score": 0.9,
             "authority_score": 0.76},
        ]
        bundle = compose_context_bundle(
            "q", [], {"items": memory_items, "filtered_total": 0, "filtered_reasons": {}},
        )
        ordered = [i["memory_id"] for i in bundle["sections"][1]["items"]]
        self.assertEqual(ordered, ["m-first", "m-second"])
        for item in bundle["sections"][1]["items"]:
            self.assertNotIn("composite_score", item)


if __name__ == "__main__":
    unittest.main()


import pytest  # noqa: E402


@pytest.fixture(autouse=True)
def _ambient_operation_authority(canonical_store_authority):
    """Run every test in this module under the registered production
    capability for the surfaces it drives; direct backend and protocol
    writes are guarded and refuse without an admitted operation."""
    yield
