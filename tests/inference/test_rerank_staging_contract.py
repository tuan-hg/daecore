import dataclasses
import hashlib
import json
import sys
from pathlib import Path
from unittest import mock

import pytest

from daecore import storage
from daecore.inference import lora_reranker as reranker


def _write_bundle_files(destination: Path, spec) -> None:
    destination.mkdir()
    for filename in (spec.local_onnx_file, *spec.files):
        (destination / filename).write_text("existing", encoding="utf-8")


def test_cpu_fallback_policy_changes_the_serving_identity() -> None:
    strict = reranker.RerankBundleSpec(
        bundle_id="daecore/test-rr",
        hf_repo="org/test-rr",
        onnx_file="onnx/model.onnx",
        revision="0123abcd",
        required_provider="DmlExecutionProvider",
        include_cpu_control_provider=False,
    )
    explicit_fallback = dataclasses.replace(
        strict, include_cpu_control_provider=True,
    )

    strict_identity = strict.serving_identity()
    fallback_identity = explicit_fallback.serving_identity()

    assert strict_identity["include_cpu_control_provider"] is False
    assert fallback_identity["include_cpu_control_provider"] is True
    assert strict_identity["sha256"] != fallback_identity["sha256"]


def test_current_sentinel_rechecks_the_current_bundle_bytes(
    tmp_path: Path,
    monkeypatch,
) -> None:
    base = reranker.RerankBundleSpec(
        bundle_id="daecore/test-rr",
        hf_repo="org/test-rr",
        onnx_file="onnx/model_int8.onnx",
        revision="0123abcd",
    )
    spec = dataclasses.replace(
        base,
        sequence_profile=reranker.PRODUCTION_RERANK_SEQUENCE_PROFILE,
        artifact_sha256=hashlib.sha256(b"existing").hexdigest(),
        content_tokenizer_sha256="a" * 64,
        pair_template_sha256="b" * 64,
    )
    destination = tmp_path / "bundle"
    _write_bundle_files(destination, spec)
    (destination / ".staged-ok").write_text(
        json.dumps(reranker._bundle_stage_identity(spec)),
        encoding="utf-8",
    )
    monkeypatch.setattr(
        reranker,
        "tokenizer_identity_fingerprints",
        lambda _path: ("a" * 64, "b" * 64),
    )

    assert reranker._bundle_staged_ok(destination, spec) is True

    (destination / spec.local_onnx_file).write_text("changed", encoding="utf-8")
    assert reranker._bundle_staged_ok(destination, spec) is False


def test_verified_bundle_fast_path_does_not_rehash_unchanged_bytes(
    tmp_path: Path,
    monkeypatch,
) -> None:
    spec = dataclasses.replace(
        reranker.RerankBundleSpec(
            bundle_id="daecore/test-rr",
            hf_repo="org/test-rr",
            onnx_file="onnx/model.onnx",
            revision="0123abcd",
        ),
        artifact_sha256=hashlib.sha256(b"existing").hexdigest(),
        content_tokenizer_sha256="a" * 64,
        pair_template_sha256="b" * 64,
    )
    destination = tmp_path / "bundle"
    _write_bundle_files(destination, spec)
    (destination / ".staged-ok").write_text(
        json.dumps(reranker._bundle_stage_identity(spec)),
        encoding="utf-8",
    )
    getattr(reranker, "_RERANK_BUNDLE_VERIFICATION_CACHE", {}).clear()
    real_sha256 = reranker._sha256
    hashes = mock.Mock(side_effect=real_sha256)
    tokenizer_fingerprints = mock.Mock(return_value=("a" * 64, "b" * 64))
    monkeypatch.setattr(reranker, "_sha256", hashes)
    monkeypatch.setattr(
        reranker,
        "tokenizer_identity_fingerprints",
        tokenizer_fingerprints,
        raising=False,
    )

    assert reranker._bundle_staged_ok(destination, spec) is True
    assert reranker._bundle_staged_ok(destination, spec) is True

    assert hashes.call_count == 1
    assert tokenizer_fingerprints.call_count == 1


def test_legacy_v3_sentinel_requires_restage(tmp_path: Path, monkeypatch) -> None:
    spec = reranker.RERANK_BUNDLE_SPECS[storage.DEFAULT_RERANKER_MODEL]
    destination = tmp_path / "bundle"
    _write_bundle_files(destination, spec)
    sentinel = destination / ".staged-ok"
    legacy = {
        **reranker._bundle_stage_identity(spec),
        "schema": "daecore.rerank-bundle-stage.v3",
    }
    sentinel.write_text(json.dumps(legacy), encoding="utf-8")
    monkeypatch.setenv("DAECORE_MODELS_READ_ONLY", "1")
    download = mock.Mock()
    monkeypatch.setattr("huggingface_hub.hf_hub_download", download)

    assert reranker._bundle_staged_ok(destination, spec) is False
    with pytest.raises(RuntimeError, match="read-only model home"):
        reranker._stage_rerank_bundle(spec, destination)

    download.assert_not_called()
    assert json.loads(sentinel.read_text(encoding="utf-8")) == legacy


def test_pair_template_drift_is_not_marked_ready(
    tmp_path: Path, monkeypatch,
) -> None:
    spec = dataclasses.replace(
        reranker.RerankBundleSpec(
            bundle_id="daecore/test-rr",
            hf_repo="org/test-rr",
            onnx_file="onnx/model_int8.onnx",
            revision="0123abcd",
        ),
        pair_template_sha256="a" * 64,
    )
    source = tmp_path / "source"
    source.mkdir()
    destination = tmp_path / "bundle"

    def _download(_repo, filename, **_kwargs):
        path = source / Path(filename).name
        path.write_text(f"content-of-{filename}", encoding="utf-8")
        return str(path)

    monkeypatch.setattr("huggingface_hub.hf_hub_download", _download)
    monkeypatch.setattr(
        reranker,
        "tokenizer_post_processor_fingerprint",
        lambda _path: "b" * 64,
    )

    with pytest.raises(RuntimeError, match="pair template does not match"):
        reranker._stage_rerank_bundle(spec, destination)
    assert not (destination / ".staged-ok").is_file()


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
        lambda _spec, _destination: tmp_path,
    )

    result = reranker.make_reranker(
        providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
        model_id="daecore/gte-reranker-modernbert",
    )
    spec = reranker.RERANK_BUNDLE_SPECS["daecore/gte-reranker-modernbert"]
    assert result.ranking_contract_sha256 == spec.ranking_contract_identity()["sha256"]
    assert result.serving_realization_sha256 == spec.serving_identity()["sha256"]
