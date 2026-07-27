"""``load_default`` / ``available`` resolution precedence + warm fail-soft.

Precedence (no network on the load path):
  1. ``DAECORE_COMPREHENSION_CLASSIFIER_DIR`` env override wins.
  2. the staged bundle dir when ``_classifier_staged_ok``.
  3. None — degrade to deterministic/observation stamping, never raise.

The conftest pops ``DAECORE_COMPREHENSION_CLASSIFIER_DIR`` for hermetic runs,
so the "no env" branch is the default unless a test sets it.
"""
from __future__ import annotations

import json
import unittest
from pathlib import Path
from unittest import mock

from daecore.inference import comprehension_classifier as C


def _fake_onnx_bundle(d: Path) -> None:
    """Lay down the file-shape `_detect_backend` reads as 'onnx' so resolution
    does not depend on torch/transformers being importable."""
    d.mkdir(parents=True, exist_ok=True)
    (d / 'model.onnx').write_bytes(b'x')
    (d / 'tokenizer.json').write_text('{}', encoding='utf-8')
    (d / 'config.json').write_text(
        '{"label2id":{"entailment":0,"not_entailment":1}}',
        encoding='utf-8',
    )


class ResolutionPrecedenceTests(unittest.TestCase):
    def setUp(self):
        import tempfile
        self.tmp = Path(tempfile.mkdtemp(prefix='clf-resolve-'))

    def tearDown(self):
        import shutil
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_env_override_wins(self):
        env_dir = self.tmp / 'env-bundle'
        _fake_onnx_bundle(env_dir)
        staged_dir = self.tmp / 'staged-bundle'
        _fake_onnx_bundle(staged_dir)
        with mock.patch.object(C.envconf, 'get', return_value=str(env_dir)), \
                mock.patch.object(C, '_classifier_bundle_dir', return_value=staged_dir), \
                mock.patch.object(C, '_classifier_staged_ok', return_value=True):
            resolved = C._resolve_model_dir()
        # Env override wins even when a staged bundle is also present.
        self.assertEqual(resolved, env_dir)

    def test_env_override_pointing_at_missing_dir_resolves_none(self):
        with mock.patch.object(C.envconf, 'get', return_value=str(self.tmp / 'nope')):
            self.assertIsNone(C._resolve_model_dir())

    def test_staged_dir_resolves_when_env_unset(self):
        staged_dir = self.tmp / 'staged-bundle'
        _fake_onnx_bundle(staged_dir)
        with mock.patch.object(C.envconf, 'get', return_value=None), \
                mock.patch.object(C, '_classifier_bundle_dir', return_value=staged_dir), \
                mock.patch.object(C, '_classifier_staged_ok', return_value=True):
            self.assertEqual(C._resolve_model_dir(), staged_dir)

    def test_none_when_neither_env_nor_staged(self):
        staged_dir = self.tmp / 'staged-bundle'  # never created
        with mock.patch.object(C.envconf, 'get', return_value=None), \
                mock.patch.object(C, '_classifier_bundle_dir', return_value=staged_dir), \
                mock.patch.object(C, '_classifier_staged_ok', return_value=False):
            self.assertIsNone(C._resolve_model_dir())

    def test_load_default_returns_none_fail_soft_when_nothing_staged(self):
        # The headline fail-soft guarantee: no env + no staged bundle -> None,
        # NEVER an exception. Callers degrade to deterministic stamping.
        staged_dir = self.tmp / 'staged-bundle'
        with mock.patch.object(C.envconf, 'get', return_value=None), \
                mock.patch.object(C, '_classifier_bundle_dir', return_value=staged_dir), \
                mock.patch.object(C, '_classifier_staged_ok', return_value=False):
            self.assertIsNone(C.load_default())
            self.assertFalse(C.available())

    def test_load_default_constructs_classifier_from_staged_dir(self):
        staged_dir = self.tmp / 'staged-bundle'
        _fake_onnx_bundle(staged_dir)
        with mock.patch.object(C.envconf, 'get', return_value=None), \
                mock.patch.object(C, '_classifier_bundle_dir', return_value=staged_dir), \
                mock.patch.object(C, '_classifier_staged_ok', return_value=True):
            clf = C.load_default()
        self.assertIsInstance(clf, C.ComprehensionClassifier)
        self.assertEqual(clf.model_dir, staged_dir)

    def test_unresolved_architecture_is_unavailable_and_loads_fail_soft(self):
        incomplete = self.tmp / 'incomplete'
        incomplete.mkdir()
        (incomplete / 'model.onnx').write_bytes(b'x')
        (incomplete / 'tokenizer.json').write_text('{}', encoding='utf-8')
        with mock.patch.object(C, '_resolve_model_dir', return_value=incomplete):
            self.assertFalse(C.available())
            self.assertIsNone(C.load_default())

    def test_direct_config_conflict_is_unavailable_before_model_load(self):
        direct = self.tmp / 'direct'
        direct.mkdir()
        (direct / 'model.onnx').write_bytes(b'x')
        (direct / 'tokenizer.json').write_text('{}', encoding='utf-8')
        (direct / 'config.json').write_text(
            json.dumps({
                'id2label': {
                    str(index): facet
                    for index, facet in enumerate(reversed(C.FACETS))
                },
                'num_labels': len(C.FACETS),
            }),
            encoding='utf-8',
        )
        (direct / 'classifier-metadata.json').write_text(
            json.dumps({
                'architecture': C.ARCHITECTURE_DIRECT_MULTILABEL,
                'facet_order': list(C.FACETS),
                'schema_version': C.ARTIFACT_METADATA_SCHEMA_VERSION,
                'tau': {facet: 0.5 for facet in C.FACETS},
                'tau_version': 'direct-calibration-v1',
            }),
            encoding='utf-8',
        )
        with mock.patch.object(C, '_resolve_model_dir', return_value=direct):
            self.assertFalse(C.available())
            self.assertIsNone(C.load_default())


class WarmFailSoftTests(unittest.TestCase):
    """`warm_classifier` (and thus `warm_models`) must never raise out of a
    staging failure — the classifier is opt-in/fail-soft."""

    def test_warm_classifier_swallows_staging_error(self):
        from daecore.inference import warm

        def boom():
            raise RuntimeError('network down')

        with mock.patch(
            'daecore.inference.comprehension_classifier._ensure_classifier_staged',
            side_effect=boom,
        ):
            # Must not raise.
            warm.warm_classifier(config=object())

    def test_warm_models_calls_classifier_after_embedder_and_reranker(self):
        from daecore.inference import warm

        calls: list[str] = []
        cfg = mock.Mock(embedder_model='emb', reranker_model='rer')
        with mock.patch.object(warm, 'warm_embedder', lambda m: calls.append('embedder')), \
                mock.patch.object(warm, 'warm_reranker', lambda m: calls.append('reranker')), \
                mock.patch.object(warm, 'warm_classifier', lambda c: calls.append('classifier')), \
                mock.patch('daecore.storage._check_model_allowed', lambda *a, **k: None):
            warm.warm_models(cfg)
        self.assertEqual(calls, ['embedder', 'reranker', 'classifier'])


if __name__ == '__main__':
    unittest.main()
