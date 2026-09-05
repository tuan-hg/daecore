"""Composer duplicate identity and read-your-write integrity tests."""
from __future__ import annotations

import unittest
from unittest.mock import patch

from daecore.retrieval import context_composer
from daecore.retrieval.context_composer import compose_context_bundle


class ComposerInspectionHintTests(unittest.TestCase):
    def test_additive_annotations_do_not_claim_a_conflict(self):
        hints = context_composer._inspection_hints([{
            'memory_id': 'mem_' + ('a' * 64),
            'annotations_summary': [{
                'content': 'Related context.',
                'event_id': 'evt_' + ('b' * 64),
            }],
        }])

        self.assertEqual(hints, [])

    def test_correction_lineage_still_requests_inspection(self):
        memory_id = 'mem_' + ('a' * 64)
        hints = context_composer._inspection_hints([{
            'memory_id': memory_id,
            'correction': {'corrected_memory_id': 'mem_' + ('b' * 64)},
        }])

        self.assertEqual(hints, [{
            'memory_id': memory_id,
            'reason': context_composer.HINT_CORRECTION_LINEAGE,
        }])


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
            max_results=10,
        )

        self.assertEqual(bundle['duplicates_collapsed'], 0)
        self.assertEqual(
            [item['chunk_id'] for item in bundle['items']],
            ['c1', 'c2'],
        )
        # Duplicate identity uses the COMPLETE passage, so two rows sharing
        # only a 500-character display prefix stay distinct. The complete text
        # never leaves the composer: the bounded excerpt is what is published,
        # and it is where the shared prefix would have collided.
        self.assertTrue(all('text' not in item for item in bundle['items']))
        self.assertTrue(all('_dedup_text' not in item for item in bundle['items']))
        self.assertEqual(
            len({item['excerpt'] for item in bundle['items']}), 1,
        )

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
            max_results=10,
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

    def test_a_pending_row_is_delivered_and_labelled_as_pending(self):
        bundle = compose_context_bundle(
            "q", self._corpus(1), self._memory(), max_results=10,
        )
        delivered = [item["memory_id"] for item in bundle["items"]]
        self.assertIn("m-pending", delivered)
        self.assertEqual(bundle["omitted"], [])
        pending = next(
            item for item in bundle["items"] if item["memory_id"] == "m-pending"
        )
        # Read-your-write survives composition, and the packet says so rather
        # than presenting an unprojected row as an ordinary indexed hit.
        self.assertIs(pending["pending_projection"], True)

    def test_the_composer_never_reorders_the_ranked_atoms(self):
        """The Composer is retrieval-closed: it labels and packs the returned
        prefix and creates no second relevance order among SCORED atoms.

        A `pending_projection` row is the one bounded exception, and it is not
        a rescoring: it carries no comparable signal at all, so there is no
        rank to respect. It is reserved inside the result window because an
        acknowledged write a relevance-first cut drops every time means a
        caller cannot see its own write in the very next recall. The primary
        tail trims first; the ranked atoms above keep their exact order.
        """
        def _ids(rows):
            return [row.get("memory_id") or row.get("chunk_id") for row in rows]

        # The unconstrained run establishes the one order the Composer has.
        full = compose_context_bundle(
            "q", self._corpus(5), self._memory(), max_results=10,
        )
        order = _ids(full["items"])
        self.assertEqual(full["omitted"], [])

        cut = compose_context_bundle(
            "q", self._corpus(5), self._memory(), max_results=3,
        )

        ranked_order = [row for row in order if row != "m-pending"]
        delivered = _ids(cut["items"])
        # The pending row holds the last slot; everything above it is the
        # unconstrained ranked order, unpermuted, trimmed from the tail.
        self.assertEqual(delivered[-1], "m-pending")
        self.assertEqual(delivered[:-1], ranked_order[:len(delivered) - 1])
        self.assertEqual(
            _ids(cut["omitted"]), ranked_order[len(delivered) - 1:],
        )
        self.assertTrue(
            all(entry["reason"] == "max_results" for entry in cut["omitted"])
        )

    def test_guardrail_asserts_conservation_of_every_incoming_atom(self):
        for budget, corpus_count in ((10, 3), (3, 5), (2, 5)):
            with self.subTest(max_results=budget):
                corpus = self._corpus(corpus_count)
                memory = self._memory()
                bundle = compose_context_bundle("q", corpus, memory, max_results=budget)
                handed_in = len(corpus) + len(memory["items"])
                accounted = (
                    len(bundle["items"])
                    + len(bundle["omitted"])
                    + bundle["duplicates_collapsed"]
                    + bundle["fragments_stitched"]
                )
                self.assertEqual(accounted, handed_in)
                # The falsifiable claim is CONSERVATION: every atom handed in
                # is delivered, omitted, collapsed, or stitched into a keeper.
                self.assertIs(bundle["guardrails"]["conserved"], True)
                self.assertEqual(bundle["guardrails"]["atoms_handed_in"], handed_in)

    def test_guardrail_goes_false_when_an_atom_disappears(self):
        corpus = self._corpus(3)
        memory = self._memory()
        real_pack = context_composer._pack

        def lossy_pack(*args, **kwargs):
            delivered, omitted = real_pack(*args, **kwargs)
            return delivered[:-1], omitted

        with patch.object(context_composer, '_pack', side_effect=lossy_pack):
            with self.assertRaisesRegex(RuntimeError, 'atom conservation'):
                compose_context_bundle("q", corpus, memory, max_results=10)


class ComposerPresentationBudgetTests(unittest.TestCase):
    def test_all_optional_annotations_are_measured_without_evicting_evidence(self):
        memory = {
            'items': [
                {
                    'memory_id': f'm{index}',
                    'text': f'evidence {index}',
                    'hybrid_rank': index,
                    'score_kind': 'hybrid_fused',
                    'facet_posteriors': {
                        'trap': 0.99,
                        'decision': 0.99,
                        'constraint': 0.99,
                        'mechanism': 0.99,
                        'procedure': 0.99,
                    },
                    'classifier_version': 'classifier',
                    'tau_version': 'thresholds',
                    'lifecycle': {
                        'effective_tier': 'long',
                        'attention': 'active',
                        'auto_long_until': '2027-01-01T00:00:00Z',
                        'tier_mode': 'auto',
                    },
                    'correction': {'kind': 'replacement'},
                }
                for index in range(100)
            ],
            'filtered_total': 0,
            'filtered_reasons': {},
        }

        bundle = compose_context_bundle(
            'q' * 4000, [], memory, max_results=100,
        )

        from daecore.retrieval.context_composer import PRESENTATION_BUDGET_CHARS

        self.assertEqual(len(bundle['items']), 100)
        self.assertLessEqual(
            bundle['budget']['presentation_chars_used'], PRESENTATION_BUDGET_CHARS,
        )
        self.assertTrue(bundle['budget']['presentation_omitted'])
        self.assertLessEqual(len(bundle['display_query']), 502)
