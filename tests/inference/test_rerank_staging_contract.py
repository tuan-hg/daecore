"""Reranker staging contracts: serving identity, exact re-verification,
in-process memoization, sentinel trust, and identity stamping."""
import dataclasses
import json
import sys
from pathlib import Path
from unittest import mock

import pytest

from daecore.inference.model import assets as ma
from daecore.inference.roles import lora_reranker as reranker
from tests._helpers.rerank_staging import (
    _COMPANIONS,
    _content,
    _fixture_realization,
    _fixture_spec,
)


def _download(_repo, filename, *, local_dir=None, **_kwargs):
    target = Path(local_dir) / Path(filename)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(_content(filename))
    return str(target)


@pytest.fixture
def model_home(monkeypatch, tmp_path):
    monkeypatch.setenv("DAECORE_HOME", str(tmp_path / "home"))
    monkeypatch.delenv("DAECORE_MODELS_HOME", raising=False)
    monkeypatch.delenv("DAECORE_MODELS_READ_ONLY", raising=False)
    return tmp_path / "home"


def test_cpu_fallback_policy_changes_the_serving_identity() -> None:
    realization = _fixture_realization(
        required_provider="WebGpuExecutionProvider",
        include_cpu_control_provider=False,
    )
    strict = dataclasses.replace(_fixture_spec(), realizations=(realization,))
    explicit_fallback = dataclasses.replace(
        strict, realizations=(dataclasses.replace(realization, include_cpu_control_provider=True),),
    )

    strict_identity = strict.serving_identity(strict.realizations[0])
    fallback_identity = explicit_fallback.serving_identity(explicit_fallback.realizations[0])

    assert strict_identity["include_cpu_control_provider"] is False
    assert fallback_identity["include_cpu_control_provider"] is True
    assert strict_identity["sha256"] != fallback_identity["sha256"]


def test_ready_bundle_rechecks_the_exact_registered_bytes(
    model_home, monkeypatch,
) -> None:
    spec = _fixture_spec()
    monkeypatch.setattr("huggingface_hub.hf_hub_download", _download)
    destination = reranker._stage_rerank_bundle(spec)
    assert reranker.rerank_bundle_ready(spec) is True

    # A same-length rewrite of the graph must fail exact verification — the
    # sentinel alone can never carry readiness.
    graph = destination / spec.realizations[0].local_onnx_file
    original = graph.read_bytes()
    graph.write_bytes(b"X" * len(original))
    ma._VERIFIED_MEMO.clear()
    assert reranker.rerank_bundle_ready(spec) is False


def test_verified_bundle_fast_path_does_not_rehash_unchanged_bytes(
    model_home, monkeypatch,
) -> None:
    spec = _fixture_spec()
    monkeypatch.setattr("huggingface_hub.hf_hub_download", _download)
    reranker._stage_rerank_bundle(spec)
    ma._VERIFIED_MEMO.clear()

    real_sha256 = ma.file_sha256
    hashes = mock.Mock(side_effect=real_sha256)
    monkeypatch.setattr(ma, "file_sha256", hashes)

    assert reranker.rerank_bundle_ready(spec) is True
    first = hashes.call_count
    assert first == 0, 'publication already sealed the unchanged stat identity'
    assert reranker.rerank_bundle_ready(spec) is True
    assert hashes.call_count == first, (
        "an unchanged verified bundle must revalidate through the stat memo, "
        "not by rehashing every artifact per probe"
    )


def test_alien_sentinel_is_never_trusted(model_home, monkeypatch) -> None:
    # A sentinel whose recorded identity does not match the registered bundle
    # (wrong schema, wrong revision, hand-edited) must read as unstaged, and a
    # read-only home must refuse to stage without touching the network.
    spec = _fixture_spec()
    destination = spec.managed_bundle().dir()
    destination.mkdir(parents=True)
    for source in ("onnx/model_int8.onnx", *_COMPANIONS):
        (destination / Path(source).name).write_bytes(_content(source))
    alien = {**spec.managed_bundle().sentinel_payload(), "schema": "daecore.other.v0"}
    (destination / ma.BUNDLE_SENTINEL).write_text(
        json.dumps(alien), encoding="utf-8",
    )
    download = mock.Mock()
    monkeypatch.setattr("huggingface_hub.hf_hub_download", download)

    assert reranker.rerank_bundle_ready(spec) is False
    monkeypatch.setenv("DAECORE_MODELS_READ_ONLY", "1")
    with pytest.raises(RuntimeError, match="read-only model home"):
        reranker._stage_rerank_bundle(spec)

    download.assert_not_called()
    assert json.loads(
        (destination / ma.BUNDLE_SENTINEL).read_text(encoding="utf-8"),
    ) == alien


def test_pair_template_drift_is_not_marked_ready(model_home, monkeypatch) -> None:
    spec = _fixture_spec(pair_template_sha256="a" * 64)
    monkeypatch.setattr("huggingface_hub.hf_hub_download", _download)
    monkeypatch.setattr(
        reranker,
        "tokenizer_post_processor_fingerprint",
        lambda _path: "b" * 64,
    )

    with pytest.raises(RuntimeError, match="pair template does not match"):
        reranker._stage_rerank_bundle(spec)
    assert not (spec.managed_bundle().dir() / ma.BUNDLE_SENTINEL).is_file()


def test_make_reranker_stamps_contract_and_realization_identity(
    tmp_path: Path, monkeypatch,
) -> None:
    runtime = mock.Mock()
    runtime.__version__ = "1.24.4"
    monkeypatch.setitem(sys.modules, "onnxruntime", runtime)

    class _Session:
        @staticmethod
        def get_providers():
            return ["CUDAExecutionProvider", "CPUExecutionProvider"]

    class _FakeReranker:
        def __init__(self, **_kwargs):
            self.session = _Session()

    monkeypatch.setattr(reranker, "LoraOnnxReranker", _FakeReranker)
    monkeypatch.setattr(
        reranker,
        "_stage_rerank_bundle",
        lambda _spec, **_kwargs: tmp_path,
    )
    monkeypatch.setattr("daecore.inference.model.cache.record_runtime_bundle", lambda _b, **_k: None)
    result = reranker.make_reranker(
        providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
        model_id="daecore/ettin-150m-memory-reranker-ft-v1",
    )
    spec = reranker.RERANK_BUNDLE_SPECS["daecore/ettin-150m-memory-reranker-ft-v1"]
    assert result.ranking_contract_sha256 == spec.ranking_contract_identity()["sha256"]
    assert result.serving_realization_sha256 == spec.serving_identity(spec.realizations[0])["sha256"]
