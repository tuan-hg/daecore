"""Serving-contract guards for the comprehension classifier (no model load)."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from daecore.inference.comprehension_classifier import (
    FACET_HYPOTHESES,
    FACETS,
    TAU_CONTRACT,
    TAU_RECALL_LEANING,
    TAU_VERSION_CONTRACT,
    TAU_VERSION_RECALL_LEANING,
    ComprehensionClassifier,
    _detect_backend,
    _resolve_entailment_index,
    stamps_from_posteriors,
)


class InstrumentContractTests(unittest.TestCase):
    """Pin the training-instrument constants byte-for-byte. The τ tables were
    calibrated against EXACTLY these hypothesis strings; a drifted word
    silently invalidates every threshold, so the contract is asserted here."""

    def test_facet_set_and_order(self):
        self.assertEqual(
            FACETS, ('trap', 'decision', 'constraint', 'mechanism', 'procedure'),
        )

    def test_hypotheses_are_byte_identical_to_the_calibrated_instrument(self):
        self.assertEqual(FACET_HYPOTHESES, {
            'trap': 'This text warns about a specific bug, mistake, or pitfall.',
            'decision': 'This text records a decision that chooses one option over alternatives, with a reason.',
            'constraint': 'This text states a rule, constraint, policy, convention, or invariant that must be followed.',
            'mechanism': 'This text explains how a system, component, schema, API, or mechanism is structured, connected, or works.',
            'procedure': 'This text gives sequenced actions, commands, or checklist steps for carrying out a task, runbook, operation, or migration.',
        })

    def test_tau_tables_match_the_calibration(self):
        self.assertEqual(TAU_RECALL_LEANING, {
            'trap': 0.6419, 'decision': 0.4152, 'constraint': 0.7226,
            'mechanism': 0.7077, 'procedure': 0.0602,
        })
        self.assertEqual(TAU_CONTRACT, {
            'trap': 0.8315, 'decision': 0.5773, 'constraint': 0.8878,
            'mechanism': 0.7077, 'procedure': 0.2870,
        })
        self.assertEqual(TAU_VERSION_RECALL_LEANING, 'mb5-v0-interim-recall')
        self.assertEqual(TAU_VERSION_CONTRACT, 'mb5-v0-interim-contract')

    def test_every_facet_has_a_hypothesis_and_both_taus(self):
        for facet in FACETS:
            self.assertIn(facet, FACET_HYPOTHESES)
            self.assertIn(facet, TAU_RECALL_LEANING)
            self.assertIn(facet, TAU_CONTRACT)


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
            {'trap': 0.9, 'decision': 0.3, 'constraint': 0.1,
             'mechanism': 0.99, 'procedure': 0.01},
            tau=TAU_RECALL_LEANING, classifier_version='v', tau_version='t',
        )
        self.assertEqual(s.content_types, ('mechanism', 'trap'))
        self.assertEqual(set(s.posteriors), set(FACETS))

    def test_nothing_clearing_tau_yields_observation_residual(self):
        s = stamps_from_posteriors(
            {f: 0.0 for f in FACETS},
            tau=TAU_CONTRACT, classifier_version='v', tau_version='t',
        )
        self.assertEqual(s.content_types, ('observation',))


class BackendSelectionTests(unittest.TestCase):
    """ONNX is the preferred engine; torch is the fallback for unexported
    checkpoints. Detection is file-shape only."""

    def test_onnx_bundle_detected(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            (d / 'model.onnx').write_bytes(b'x')
            (d / 'tokenizer.json').write_text('{}', encoding='utf-8')
            self.assertEqual(_detect_backend(d), 'onnx')

    def test_onnx_without_tokenizer_falls_back_to_torch(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            (d / 'model.onnx').write_bytes(b'x')
            self.assertEqual(_detect_backend(d), 'torch')

    def test_plain_checkpoint_uses_torch(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(_detect_backend(Path(tmp)), 'torch')

    def test_explicit_backend_pins_engine(self):
        clf = ComprehensionClassifier('C:/nonexistent', backend='torch')
        self.assertEqual(clf._backend, 'torch')

    def test_unknown_backend_rejected(self):
        with self.assertRaises(ValueError):
            ComprehensionClassifier('C:/nonexistent', backend='tensorflow')


class VersionIdentityTests(unittest.TestCase):
    def test_version_prefers_safetensors_hash(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            (d / 'model.safetensors').write_bytes(b'weights')
            (d / 'model.onnx').write_bytes(b'engine')
            v1 = ComprehensionClassifier(d).version
            (d / 'model.onnx').write_bytes(b'engine-reexported')
            v2 = ComprehensionClassifier(d).version
        # Re-exporting the engine must not change the instrument identity.
        self.assertEqual(v1, v2)
        self.assertIn('@', v1)

    def test_version_falls_back_to_onnx_hash_without_safetensors(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            (d / 'model.onnx').write_bytes(b'engine')
            v = ComprehensionClassifier(d).version
        self.assertIn('@', v)


if __name__ == '__main__':
    unittest.main()
