import os
from unittest import mock

import pytest

from daecore.retrieval import embedders, workspace_resolution
from daecore.retrieval.build import facets, global_build
from daecore.retrieval.build import residency as build_residency
from daecore.workspace.registry import load_registry
from tests.indexing.test_residency_build import (
    _MID,
    _ROOMY,
    _register_one,
    _StubEmbedder,
)

pytestmark = pytest.mark.usefixtures('controlled_embedder_assets')


@pytest.fixture(autouse=True)
def _authority(index_and_store_write_authority):
    yield


def _run_with_forced_admission_embed(cfg, monkeypatch, *, snapshot):
    constructs = []
    lifetime_events = []

    def _fake_make(providers=None, model_id=None, **_options):
        provider_tuple = tuple(providers or ())
        constructs.append(provider_tuple)
        if provider_tuple == ("CPUExecutionProvider",):
            lifetime_events.append("admission_construct")
        else:
            lifetime_events.append("dense_construct")
            assert "admission_release" in lifetime_events
        return _StubEmbedder()

    original_release = embedders._BuildEmbedderLease.release_admission

    def _record_admission_release(self):
        lifetime_events.append("admission_release")
        return original_release(self)

    monkeypatch.setattr(embedders, "make_embedder", _fake_make)
    monkeypatch.setattr(
        embedders._BuildEmbedderLease,
        "release_admission",
        _record_admission_release,
    )
    monkeypatch.setattr(embedders, "_embedder_providers", lambda: ["CUDAExecutionProvider", "CPUExecutionProvider"])
    monkeypatch.setattr(build_residency, "probe_memory_snapshot", lambda **_key: snapshot)
    monkeypatch.setattr(
        facets,
        "_load_ingest_classifier",
        lambda config, providers=None: None,
    )

    original_resolve = workspace_resolution._resolve_workspace_config

    def _resolve_with_admission(entry, *, embed_lease=None, **kwargs):
        if embed_lease is not None:
            list(embed_lease.embed_admission(["probe knowledge text"]))
        return original_resolve(entry, embed_lease=embed_lease, **kwargs)

    monkeypatch.setattr(workspace_resolution, "_resolve_workspace_config", _resolve_with_admission)
    with mock.patch.dict(os.environ):
        os.environ.pop("DAECORE_CLASSIFIER_DIR", None)
        result = global_build.build_global_index(cfg, load_registry())

    assert result["chunk_count"] >= 1
    assert lifetime_events == [
        "admission_construct",
        "admission_release",
        "dense_construct",
    ]
    return constructs


@pytest.mark.parametrize("snapshot", [_ROOMY, _MID])
def test_admission_session_is_released_before_dense_session(
    tmp_path, monkeypatch, snapshot,
) -> None:
    cfg = _register_one(tmp_path)

    constructs = _run_with_forced_admission_embed(
        cfg,
        monkeypatch,
        snapshot=snapshot,
    )

    assert constructs == [
        ("CPUExecutionProvider",),
        ("CUDAExecutionProvider", "CPUExecutionProvider"),
    ]
