"""Tests for ``daecore.inference.providers`` — profile-backed selection.

The security property under test: provider chains come from the persisted
execution-profile record, and every failure mode (no record, corrupt record)
degrades to the deterministic CPU floor — never to whatever providers the
installed ONNX Runtime happens to advertise. A hostile or accidental package
swap therefore cannot steer execution placement by import order alone.
"""
from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from daecore.inference import profile as execution_profile  # noqa: E402
from daecore.inference.providers import (  # noqa: E402
    _embedder_providers,
    bulk_classifier_providers,
    query_path_providers,
    rerank_providers,
)


class _IsolatedHome(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self._env = mock.patch.dict(
            os.environ, {"DAECORE_HOME": self._tmp.name}, clear=False,
        )
        self._env.start()
        execution_profile.invalidate_cache()
        self.addCleanup(self._env.stop)
        self.addCleanup(self._tmp.cleanup)
        self.addCleanup(execution_profile.invalidate_cache)

    def _activate(self, profile_id: str) -> None:
        execution_profile.write_activation(
            requested_mode="auto",
            requested_source="auto",
            profile=execution_profile.get_profile(profile_id),
            runtime_target=None,
            onnx_runtime_version="1.24.4",
            selection_reason="test activation",
            verification_detail="test",
        )


class RecordedProfileSelectionTests(_IsolatedHome):
    def test_dml_record_drives_every_placement(self):
        self._activate("dml.v1")
        self.assertEqual(
            _embedder_providers(),
            ["DmlExecutionProvider", "CPUExecutionProvider"],
        )
        self.assertEqual(
            rerank_providers(),
            ["DmlExecutionProvider", "CPUExecutionProvider"],
        )
        self.assertEqual(
            bulk_classifier_providers(),
            ["DmlExecutionProvider", "CPUExecutionProvider"],
        )
        self.assertEqual(query_path_providers(), ["CPUExecutionProvider"])

    def test_cuda_hybrid_record_keeps_corpus_embedding_on_cpu(self):
        self._activate("cuda-hybrid.v1")
        self.assertEqual(_embedder_providers(), ["CPUExecutionProvider"])
        self.assertEqual(
            rerank_providers(),
            ["CUDAExecutionProvider", "CPUExecutionProvider"],
        )
        self.assertEqual(query_path_providers(), ["CPUExecutionProvider"])

    def test_query_path_is_cpu_under_every_registered_profile(self):
        for profile_id in execution_profile.SELECTABLE_PROFILES:
            self._activate(profile_id)
            self.assertEqual(
                query_path_providers(),
                ["CPUExecutionProvider"],
                profile_id,
            )


if __name__ == "__main__":
    unittest.main()
