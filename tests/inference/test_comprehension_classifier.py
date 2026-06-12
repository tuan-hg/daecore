"""Serving-contract guards for the comprehension classifier (no model load)."""
from __future__ import annotations

import unittest

from daecore.inference.comprehension_classifier import (
    FACETS,
    TAU_CONTRACT,
    TAU_RECALL_LEANING,
    _resolve_entailment_index,
    stamps_from_posteriors,
)


class EntailmentIndexResolutionTests(unittest.TestCase):
    def test_lowercase_label_resolves(self):
        self.assertEqual(
            _resolve_entailment_index({'entailment': 0, 'not_entailment': 1}), 0,
        )

    def test_uppercase_label_resolves_case_insensitively(self):
        self.assertEqual(
            _resolve_entailment_index({'CONTRADICTION': 0, 'ENTAILMENT': 2, 'NEUTRAL': 1}), 2,
        )

    def test_swapped_label_order_resolves_by_name_not_position(self):
        # index 0 is commonly the contradiction class on NLI heads — a
        # positional default would invert every posterior.
        self.assertEqual(
            _resolve_entailment_index({'not_entailment': 0, 'entailment': 1}), 1,
        )

    def test_missing_entailment_label_fails_closed(self):
        with self.assertRaises(ValueError):
            _resolve_entailment_index({'positive': 0, 'negative': 1})

    def test_empty_or_none_label_map_fails_closed(self):
        with self.assertRaises(ValueError):
            _resolve_entailment_index({})
        with self.assertRaises(ValueError):
            _resolve_entailment_index(None)


class StampThresholdingTests(unittest.TestCase):
    def test_facets_clearing_tau_become_the_stamp_set(self):
        s = stamps_from_posteriors(
            {'trap': 0.9, 'decision': 0.3, 'rule': 0.1, 'design': 0.99},
            tau=TAU_RECALL_LEANING, classifier_version='v', tau_version='t',
        )
        self.assertEqual(s.content_types, ('design', 'trap'))
        self.assertEqual(set(s.posteriors), set(FACETS))

    def test_nothing_clearing_tau_yields_observation_residual(self):
        s = stamps_from_posteriors(
            {f: 0.0 for f in FACETS},
            tau=TAU_CONTRACT, classifier_version='v', tau_version='t',
        )
        self.assertEqual(s.content_types, ('observation',))


if __name__ == '__main__':
    unittest.main()
