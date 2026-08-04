"""Tests for ``daecore.inference.providers`` — ONNX execution-provider selection.

Covers the ``DAECORE_USE_GPU`` env contract for ``_embedder_providers``
and ``rerank_providers``, the always-CPU ``query_path_providers`` rule,
and the auto-detect path's CPU fallback when ``onnxruntime`` isn't
importable.
"""
from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from daecore.inference.providers import (  # noqa: E402
    _detect_best_providers,
    _detect_best_rerank_providers,
    _embedder_providers,
    query_path_providers,
    rerank_providers,
)


class RerankProvidersTests(unittest.TestCase):
    def test_auto_prefers_cuda_when_cuda_and_directml_are_both_available(self):
        runtime = mock.Mock()
        runtime.get_available_providers.return_value = [
            "DmlExecutionProvider",
            "CUDAExecutionProvider",
            "CPUExecutionProvider",
        ]
        with mock.patch.dict(sys.modules, {"onnxruntime": runtime}):
            self.assertEqual(
                _detect_best_rerank_providers(),
                ["CUDAExecutionProvider", "CPUExecutionProvider"],
            )

    def test_cpu_only_when_gpu_disabled(self):
        with mock.patch.dict(os.environ, {"DAECORE_USE_GPU": "0"}, clear=False):
            self.assertEqual(rerank_providers(), ["CPUExecutionProvider"])

    def test_explicit_cpu_string(self):
        with mock.patch.dict(os.environ, {"DAECORE_USE_GPU": "cpu"}, clear=False):
            self.assertEqual(rerank_providers(), ["CPUExecutionProvider"])

    def test_dml_forced_when_requested(self):
        with mock.patch.dict(os.environ, {"DAECORE_USE_GPU": "dml"}, clear=False):
            providers = rerank_providers()
            self.assertEqual(providers, ["DmlExecutionProvider", "CPUExecutionProvider"])

    def test_cuda_forced_when_requested(self):
        with mock.patch.dict(os.environ, {"DAECORE_USE_GPU": "cuda"}, clear=False):
            providers = rerank_providers()
            self.assertEqual(providers, ["CUDAExecutionProvider", "CPUExecutionProvider"])


class EmbedderProvidersTests(unittest.TestCase):
    def test_cpu_only_when_gpu_disabled(self):
        with mock.patch.dict(os.environ, {"DAECORE_USE_GPU": "off"}, clear=False):
            self.assertEqual(_embedder_providers(), ["CPUExecutionProvider"])

    def test_dml_forced_when_requested(self):
        with mock.patch.dict(os.environ, {"DAECORE_USE_GPU": "directml"}, clear=False):
            self.assertEqual(
                _embedder_providers(),
                ["DmlExecutionProvider", "CPUExecutionProvider"],
            )


class QueryPathProvidersTests(unittest.TestCase):
    def test_always_returns_cpu(self):
        for value in ("", "1", "cuda", "dml", "off"):
            with mock.patch.dict(os.environ, {"DAECORE_USE_GPU": value}, clear=False):
                self.assertEqual(query_path_providers(), ["CPUExecutionProvider"])


class DetectBestProvidersTests(unittest.TestCase):
    def test_falls_back_to_cpu_when_onnxruntime_missing(self):
        # Simulate import failure by clearing the onnxruntime entry from
        # sys.modules and patching the importer to raise ImportError.
        with mock.patch.dict(sys.modules, {}, clear=False):
            sys.modules.pop("onnxruntime", None)

            def _fake_import(name, *a, **kw):
                if name == "onnxruntime":
                    raise ImportError("simulated absent module")
                return _real_import(name, *a, **kw)

            import builtins
            _real_import = builtins.__import__
            with mock.patch.object(builtins, "__import__", side_effect=_fake_import):
                self.assertEqual(_detect_best_providers(), ["CPUExecutionProvider"])


if __name__ == "__main__":
    unittest.main()
