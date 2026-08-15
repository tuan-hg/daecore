"""Model-versioning warm-skip: cached models must not cold-load every run."""
from __future__ import annotations

import argparse
import contextlib
import io
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from daecore.inference import warm


class ModelCacheProbeTests(unittest.TestCase):
    def test_candidates_cover_both_cache_roots(self):
        cands = warm.model_cache_candidates('BAAI/bge-base-en-v1.5')
        self.assertEqual(len(cands), 6)
        self.assertTrue(
            any('models--BAAI--bge-base-en-v1.5' == p.name for p in cands), cands,
        )

    def test_lora_present_requires_resolved_bundle_files(self):
        # A daecore/ LoRA model is "present" only when the resolved bundle dir
        # actually holds the loader's anchor file — a stale marker must not skip
        # warm after the bundle is deleted/moved.
        with tempfile.TemporaryDirectory() as tmp:
            bundle = Path(tmp) / 'bge-base-lora'
            self.assertFalse(warm._model_present('daecore/x', lora_dir=bundle))  # no dir
            bundle.mkdir()
            self.assertFalse(warm._model_present('daecore/x', lora_dir=bundle))  # dir, no anchor
            (bundle / 'tokenizer.json').write_text('{}', encoding='utf-8')
            self.assertTrue(warm._model_present('daecore/x', lora_dir=bundle))   # anchor present
            self.assertFalse(warm._model_present('daecore/x', lora_dir=None))    # unresolved -> absent

    def test_non_lora_present_only_when_a_cache_dir_exists(self):
        with tempfile.TemporaryDirectory() as tmp:
            missing = Path(tmp) / 'absent'
            with mock.patch.object(warm, 'model_cache_candidates', return_value=[missing]):
                self.assertFalse(warm._model_present('BAAI/x'))
            present = Path(tmp) / 'present'
            present.mkdir()
            with mock.patch.object(warm, 'model_cache_candidates', return_value=[present]):
                self.assertTrue(warm._model_present('BAAI/x'))

    def test_registered_reranker_requires_current_stage_identity(self):
        with tempfile.TemporaryDirectory() as tmp:
            bundle = Path(tmp)
            (bundle / 'tokenizer.json').write_text('{}', encoding='utf-8')
            with mock.patch(
                'daecore.inference.lora_reranker._bundle_staged_ok',
                return_value=False,
            ):
                self.assertFalse(
                    warm._reranker_present(
                        'daecore/gte-reranker-modernbert',
                        bundle,
                    )
                )

    def test_registered_reranker_accepts_the_active_directml_realization(self):
        with tempfile.TemporaryDirectory() as tmp:
            bundle = Path(tmp)
            with mock.patch(
                'daecore.inference.providers.rerank_providers',
                return_value=['DmlExecutionProvider', 'CPUExecutionProvider'],
            ), mock.patch(
                'daecore.inference.lora_reranker._bundle_staged_ok',
                side_effect=lambda _dest, spec: (
                    spec.required_provider == 'DmlExecutionProvider'
                ),
            ):
                self.assertTrue(
                    warm._reranker_present(
                        'daecore/gte-reranker-modernbert',
                        bundle,
                    )
                )

    def test_registered_embedder_requires_current_stage_identity(self):
        with mock.patch(
            'daecore.inference.model_registry._staged_ok',
            return_value=False,
        ):
            self.assertFalse(
                warm._embedder_present('Alibaba-NLP/gte-modernbert-base')
            )

    def test_registered_warm_executes_the_serving_batch(self):
        calls = []

        class _Reranker:
            batch_size = 4

            @staticmethod
            def warmup_inputs(batch_size):
                return 'query', ['passage'] * batch_size

            @staticmethod
            def rerank(query, passages, batch_size):
                calls.append((query, list(passages), batch_size))
                return [0.5] * batch_size

        with mock.patch(
            'daecore.inference.lora_reranker.make_reranker',
            return_value=_Reranker(),
        ), mock.patch(
            'daecore.inference.providers.rerank_providers',
            return_value=['CUDAExecutionProvider', 'CPUExecutionProvider'],
        ):
            warm.warm_reranker('daecore/gte-reranker-modernbert')

        self.assertEqual(calls, [('query', ['passage'] * 4, 4)])


class WarmMarkerTests(unittest.TestCase):
    def test_record_then_skip_on_exact_match(self):
        with tempfile.TemporaryDirectory() as tmp:
            marker = Path(tmp) / 'warm-state.json'
            with mock.patch.object(warm, '_warm_marker_path', return_value=marker), \
                 mock.patch.object(warm, '_model_present', return_value=True):
                self.assertFalse(warm.models_already_warm('e', 'r'))  # no marker yet
                warm.record_warm('e', 'r')
                self.assertTrue(warm.models_already_warm('e', 'r'))
                # The recorded ids are the version key: a model change re-warms.
                self.assertFalse(warm.models_already_warm('e2', 'r'))
                self.assertFalse(warm.models_already_warm('e', 'r2'))

    def test_missing_cache_blocks_skip_even_with_matching_marker(self):
        with tempfile.TemporaryDirectory() as tmp:
            marker = Path(tmp) / 'warm-state.json'
            with mock.patch.object(warm, '_warm_marker_path', return_value=marker):
                warm.record_warm('e', 'r')
                with mock.patch.object(warm, '_model_present', return_value=False):
                    self.assertFalse(warm.models_already_warm('e', 'r'))

    def test_corrupt_marker_reads_as_empty(self):
        with tempfile.TemporaryDirectory() as tmp:
            marker = Path(tmp) / 'warm-state.json'
            marker.write_text('{ not json', encoding='utf-8')
            with mock.patch.object(warm, '_warm_marker_path', return_value=marker):
                self.assertEqual(warm._read_warm_marker(), {})

    def test_bundle_directory_change_forces_a_new_warm(self):
        with tempfile.TemporaryDirectory() as tmp:
            marker = Path(tmp) / 'warm-state.json'

            def old_identity(_name, role):
                return f'C:/models/old-{role}'

            def new_identity(_name, role):
                return f'C:/models/new-{role}'

            with mock.patch.object(warm, '_warm_marker_path', return_value=marker), \
                 mock.patch.object(warm, '_bundle_marker_identity', side_effect=old_identity):
                warm.record_warm('daecore/embed', 'daecore/rerank')
            with mock.patch.object(warm, '_warm_marker_path', return_value=marker), \
                 mock.patch.object(warm, '_bundle_marker_identity', side_effect=new_identity), \
                 mock.patch.object(warm, '_embedder_present', return_value=True), \
                 mock.patch.object(warm, '_reranker_present', return_value=True):
                self.assertFalse(
                    warm.models_already_warm('daecore/embed', 'daecore/rerank')
                )


class CmdWarmSkipTests(unittest.TestCase):
    """cmd_warm must not cold-load models when they were already warmed."""

    def _config(self):
        cfg = mock.Mock()
        cfg.embedder_model = 'BAAI/bge-base-en-v1.5'
        cfg.reranker_model = 'jinaai/jina-reranker-v1-turbo-en'
        return cfg

    def test_cmd_warm_skips_loads_when_already_warm(self):
        from daecore.cli import retrieval_commands as retrieval
        with mock.patch.object(retrieval, '_load_config', return_value=self._config()), \
             mock.patch('daecore.storage._check_model_allowed'), \
             mock.patch('daecore.inference.warm.models_already_warm', return_value=True), \
             mock.patch('daecore.inference.warm.warm_embedder') as we, \
             mock.patch('daecore.inference.warm.warm_reranker') as wr, \
             mock.patch('daecore.inference.warm.warm_classifier'):
            rc = retrieval.cmd_warm(argparse.Namespace(config=None))
        self.assertEqual(rc, 0)
        we.assert_not_called()   # no cold embedder load
        wr.assert_not_called()   # no cold reranker load

    def test_cmd_warm_loads_and_records_when_not_warm(self):
        from daecore.cli import retrieval_commands as retrieval
        # warm_classifier is stubbed alongside the other two: unmocked it
        # reaches the real hub, which makes this unit test download a model.
        with mock.patch.object(retrieval, '_load_config', return_value=self._config()), \
             mock.patch('daecore.storage._check_model_allowed'), \
             mock.patch('daecore.inference.warm.models_already_warm', return_value=False), \
             mock.patch('daecore.inference.warm.warm_embedder') as we, \
             mock.patch('daecore.inference.warm.warm_reranker') as wr, \
             mock.patch('daecore.inference.warm.warm_classifier') as wc, \
             mock.patch('daecore.inference.warm.record_warm') as record:
            rc = retrieval.cmd_warm(argparse.Namespace(config=None))
        self.assertEqual(rc, 0)
        we.assert_called_once()
        wr.assert_called_once()
        wc.assert_called_once()
        record.assert_called_once()  # marker written so the NEXT run can skip

    def test_cmd_warm_warns_and_does_not_mark_cuda_reranker_warm(self):
        from daecore.cli import retrieval_commands as retrieval
        from daecore.inference.lora_reranker import RerankerProviderUnavailable

        cfg = self._config()
        cfg.reranker_model = 'daecore/gte-reranker-modernbert'
        output = io.StringIO()
        with mock.patch.object(retrieval, '_load_config', return_value=cfg), \
             mock.patch('daecore.storage._check_model_allowed'), \
             mock.patch(
                 'daecore.inference.warm.models_already_warm',
                 return_value=False,
             ), \
             mock.patch('daecore.inference.warm.warm_embedder'), \
             mock.patch(
                 'daecore.inference.warm.warm_reranker',
                 side_effect=RerankerProviderUnavailable(
                     'CUDAExecutionProvider is unavailable'
                 ),
             ), \
             mock.patch('daecore.inference.warm.warm_classifier'), \
             mock.patch('daecore.inference.warm.record_warm') as record, \
             mock.patch(
                 'daecore.inference.classifier._classifier_staged_ok',
                 return_value=True,
             ):
            with contextlib.redirect_stdout(output):
                rc = retrieval.cmd_warm(argparse.Namespace(config=None))

        self.assertEqual(rc, 0)
        record.assert_not_called()
        self.assertIn('CUDAExecutionProvider is unavailable', output.getvalue())
        self.assertIn('fusion-only', output.getvalue())


if __name__ == '__main__':
    unittest.main()
