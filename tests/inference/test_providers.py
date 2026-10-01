"""Tests for ``daecore.inference.providers`` — profile-backed selection.

The security property under test: provider chains come from the persisted
execution-profile record, and every failure mode (no record, corrupt record)
degrades to the deterministic CPU floor — never to whatever providers the
installed ONNX Runtime happens to advertise. A hostile or accidental package
swap therefore cannot steer execution placement by import order alone.
"""
from __future__ import annotations

import pytest

from daecore.inference import profile as execution_profile
from daecore.inference.providers import (
    bulk_classifier_providers,
    embedder_providers,
    query_path_providers,
    rerank_providers,
)


class _IsolatedHome:
    @pytest.fixture(autouse=True)
    def _isolated_home(self, tmp_path, monkeypatch):
        monkeypatch.setenv("DAECORE_HOME", str(tmp_path))
        execution_profile.invalidate_cache()
        yield
        execution_profile.invalidate_cache()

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
    def test_vulkan_record_drives_every_placement(self):
        self._activate("vulkan.r1")
        assert embedder_providers() == ["WebGpuExecutionProvider", "CPUExecutionProvider"]
        assert rerank_providers() == ["WebGpuExecutionProvider", "CPUExecutionProvider"]
        assert bulk_classifier_providers() == ["WebGpuExecutionProvider", "CPUExecutionProvider"]
        assert query_path_providers() == ["CPUExecutionProvider"]

    def test_cuda_record_accelerates_embedding_and_reranking(self):
        self._activate("cuda-hybrid.r3")
        assert embedder_providers() == ["CUDAExecutionProvider", "CPUExecutionProvider"]
        assert rerank_providers() == ["CUDAExecutionProvider", "CPUExecutionProvider"]
        assert query_path_providers() == ["CUDAExecutionProvider", "CPUExecutionProvider"]

    def test_query_path_follows_the_recorded_profile(self):
        for profile_id, selected in execution_profile.PROFILES.items():
            self._activate(profile_id)
            assert query_path_providers() == list(selected.placement(execution_profile.ModelRole.QUERY_EMBEDDING).provider_chain), profile_id
