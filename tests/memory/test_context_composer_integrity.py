"""Composer duplicate identity and read-your-write integrity tests."""
from __future__ import annotations

import unittest

from daecore.retrieval.context_composer import compose_context_bundle


class ComposerExactDuplicateTests(unittest.TestCase):
    def test_long_corpus_rows_with_only_a_shared_display_prefix_remain_distinct(self):
        prefix = 'x' * 500
        bundle = compose_context_bundle(
            'q',
            [
                {'chunk_id': 'c1', 'text': prefix + ' first', 'source_path': 'a.md'},
                {'chunk_id': 'c2', 'text': prefix + ' second', 'source_path': 'b.md'},
            ],
            {'items': [], 'filtered_total': 0, 'filtered_reasons': {}},
            budget=10,
        )

        self.assertEqual(bundle['duplicates_collapsed'], 0)
        self.assertEqual(
            [item['chunk_id'] for item in bundle['sections'][0]['items']],
            ['c1', 'c2'],
        )
        self.assertTrue(all(len(item['text']) == 500 for item in bundle['items']))
        self.assertTrue(all('_dedup_text' not in item for item in bundle['items']))

    def test_full_identical_long_text_collapses_across_channels(self):
        exact_text = ('same complete passage ' * 40).strip()
        bundle = compose_context_bundle(
            'q',
            [{
                'chunk_id': 'c1',
                'text': exact_text,
                'source_path': 'a.md',
                'fused_rank': 0,
            }],
            {
                'items': [{
                    'memory_id': 'm1',
                    'text': exact_text,
                    'fused_rank': 1,
                }],
                'filtered_total': 0,
                'filtered_reasons': {},
            },
            budget=10,
        )

        self.assertEqual(bundle['duplicates_collapsed'], 1)
        self.assertEqual(len(bundle['items']), 1)
        self.assertEqual(
            bundle['items'][0]['duplicate_provenance'],
            [{'channel': 'generated_memory', 'memory_id': 'm1'}],
        )
        self.assertNotIn('_dedup_text', bundle['items'][0])


class ComposerPendingProjectionTests(unittest.TestCase):
    """Read-your-write must survive composition, not only memory retrieval."""

    def _memory(self):
        return {
            "items": [
                {"channel": "memory", "memory_id": "m-indexed",
                 "text": "already projected", "score": 0.8,
                 "score_kind": "hybrid", "hybrid_rank": 1},
                {"channel": "memory", "memory_id": "m-pending",
                 "text": "acknowledged, not yet projected", "score": 0.5,
                 "score_kind": "lexical_overlap", "pending_projection": True},
            ],
            "filtered_total": 0,
            "filtered_reasons": {},
        }

    def _corpus(self, count):
        return [
            {"chunk_id": f"c{i}", "text": f"corpus row {i}",
             "score": 0.9 - i * 0.01, "source_path": "a.md"}
            for i in range(count)
        ]

    def test_pending_row_is_delivered_when_the_budget_has_headroom(self):
        bundle = compose_context_bundle(
            "q", self._corpus(1), self._memory(), budget=10,
        )
        delivered = [
            item.get("memory_id") or item.get("chunk_id")
            for item in bundle["items"]
        ]
        self.assertIn("m-pending", delivered)
        self.assertEqual(delivered[-1], "m-pending")
        self.assertEqual(bundle["omitted"], [])

    def test_pending_row_keeps_its_slot_under_budget_pressure(self):
        bundle = compose_context_bundle(
            "q", self._corpus(5), self._memory(), budget=3,
        )
        delivered = [
            item.get("memory_id") or item.get("chunk_id")
            for item in bundle["items"]
        ]
        self.assertEqual(len(delivered), 3)
        self.assertEqual(delivered[-1], "m-pending")
        omitted = {
            entry.get("memory_id") or entry.get("chunk_id")
            for entry in bundle["omitted"]
        }
        self.assertNotIn("m-pending", omitted)
        self.assertTrue(omitted)

    def test_guardrail_asserts_conservation_of_every_incoming_atom(self):
        for budget, corpus_count in ((10, 3), (3, 5), (2, 5)):
            with self.subTest(budget=budget):
                corpus = self._corpus(corpus_count)
                memory = self._memory()
                bundle = compose_context_bundle("q", corpus, memory, budget=budget)
                handed_in = len(corpus) + len(memory["items"])
                accounted = (
                    len(bundle["items"])
                    + len(bundle["omitted"])
                    + bundle["duplicates_collapsed"]
                )
                self.assertEqual(accounted, handed_in)
                self.assertIs(bundle["guardrails"]["rank_preserving"], True)

    def test_guardrail_goes_false_when_an_atom_disappears(self):
        corpus = self._corpus(3)
        memory = self._memory()
        bundle = compose_context_bundle("q", corpus, memory, budget=10)
        handed_in = len(corpus) + len(memory["items"])
        starved = (
            len(bundle["items"]) - 1
            + len(bundle["omitted"])
            + bundle["duplicates_collapsed"]
        )
        self.assertNotEqual(starved, handed_in)
