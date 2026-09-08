"""Resident ONNX session options — the idle-CPU-burn regression guard.

Resident sessions once used default SessionOptions: one spinning intra-op
worker per core left an idle daemon holding about 12 of 20 logical cores.
These tests pin the centralized options and every session-construction site.
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / 'src'
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from daecore.inference.providers import (  # noqa: E402
    resident_intra_op_threads,
    resident_session_options,
)


class ResidentIntraOpThreadsTests(unittest.TestCase):
    def test_auto_cap_is_bounded_and_positive(self) -> None:
        n = resident_intra_op_threads()
        self.assertGreaterEqual(n, 1)
        self.assertLessEqual(n, 4)

    def test_env_override_wins(self) -> None:
        with mock.patch('daecore.envconf.get', return_value=9):
            self.assertEqual(resident_intra_op_threads(), 9)

    def test_zero_and_garbage_fall_back_to_auto(self) -> None:
        for raw in (0, None, 'not-a-number'):
            with mock.patch('daecore.envconf.get', return_value=raw):
                n = resident_intra_op_threads()
            self.assertGreaterEqual(n, 1)
            self.assertLessEqual(n, 4)

class ResidentSessionOptionsTests(unittest.TestCase):
    def test_caps_pools_and_disables_spinning(self) -> None:
        so = resident_session_options()
        self.assertEqual(so.intra_op_num_threads, resident_intra_op_threads())
        self.assertEqual(so.inter_op_num_threads, 1)
        # Both spinning flags OFF — the load-bearing part of the fix. ORT
        # exposes read-back for session config entries.
        self.assertEqual(
            so.get_session_config_entry('session.intra_op.allow_spinning'), '0')
        self.assertEqual(
            so.get_session_config_entry('session.inter_op.allow_spinning'), '0')

    def test_log_severity_passthrough(self) -> None:
        self.assertEqual(resident_session_options(log_severity_level=3).log_severity_level, 3)
        # Default untouched (ORT default is 2/WARNING) — only opt-in quieting.
        self.assertNotEqual(resident_session_options().log_severity_level, 3)

class SessionSitesUseResidentOptionsTests(unittest.TestCase):
    """Resident embedder construction keeps bounded execution options."""

    def test_fastembed_gets_thread_cap(self) -> None:
        from daecore.retrieval import indexer

        captured = {}
        sentinel = object()

        class _FakeTextEmbedding:
            def __new__(cls, model_id, **kwargs):
                captured['model_id'] = model_id.model_id
                captured.update(kwargs)
                return sentinel

        with (
            mock.patch('daecore.inference.embedding.ManagedTextEmbedding', _FakeTextEmbedding),
            mock.patch(
                'daecore.inference.model.registry.register_embed_model',
                return_value='managed-bundle',
            ),
            mock.patch(
                'daecore.inference.providers.resident_intra_op_threads',
                return_value=3,
            ),
            mock.patch.object(indexer.storage, '_check_model_allowed'),
            mock.patch.object(
                indexer,
                '_maybe_cap_dml_batch',
                side_effect=lambda value, *_args, **_kwargs: value,
            ),
            mock.patch.object(
                indexer,
                '_maybe_cap_cpu_batch',
                side_effect=lambda value, *_args, **_kwargs: value,
            ),
        ):
            result = indexer.make_embedder(
                providers=['CPUExecutionProvider'],
                model_id='Alibaba-NLP/gte-modernbert-base',
            )

        self.assertIs(result, sentinel)
        self.assertEqual(captured['threads'], 3)
        self.assertEqual(captured['specific_model_path'], 'managed-bundle')

    def test_fastembed_directml_uses_the_isolated_constructor(self) -> None:
        from daecore.inference import directml_worker
        from daecore.retrieval import indexer

        captured = {}
        sentinel = object()

        def create(model_id, **kwargs):
            captured['model_id'] = model_id
            captured.update(kwargs)
            return sentinel

        with (
            mock.patch(
                'daecore.inference.model.registry.register_embed_model',
                return_value='managed-bundle',
            ),
            mock.patch.object(
                directml_worker,
                'create_embedder',
                side_effect=create,
            ),
            mock.patch.object(indexer.storage, '_check_model_allowed'),
            mock.patch.object(
                indexer,
                '_maybe_cap_dml_batch',
                side_effect=lambda value, *_args, **_kwargs: value,
            ),
            mock.patch.object(
                indexer,
                '_maybe_cap_cpu_batch',
                side_effect=lambda value, *_args, **_kwargs: value,
            ),
        ):
            result = indexer.make_embedder(
                providers=['DmlExecutionProvider', 'CPUExecutionProvider'],
                model_id='Alibaba-NLP/gte-modernbert-base',
            )

        self.assertIs(result, sentinel)
        self.assertEqual(captured['providers'], [
            'DmlExecutionProvider',
            'CPUExecutionProvider',
        ])
        self.assertEqual(captured['specific_model_path'], 'managed-bundle')

    def test_no_bare_session_options_remain_in_inference(self) -> None:
        inference_dir = SRC / 'daecore' / 'inference'
        offenders = []
        for path in inference_dir.glob('*.py'):
            if path.name == 'providers.py':
                continue
            text = path.read_text(encoding='utf-8')
            # accelerator.py contains two isolated, short-lived subprocess
            # probes. Resident in-process sessions must still use the shared
            # bounded options helper.
            expected = 2 if path.name == 'accelerator.py' else 0
            if text.count('SessionOptions()') != expected:
                offenders.append(path.name)
        self.assertEqual(offenders, [])


if __name__ == '__main__':  # pragma: no cover
    unittest.main()
