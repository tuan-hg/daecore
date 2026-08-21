"""Failure boundaries added by the managed-model cache hardening pass."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest

from daecore._exclusive_lock import LockHeldError
from daecore.inference.model import cache as cache_mod
from daecore.inference.model import prepare as prepare_mod
from daecore.inference.model._locking import retry_exclusive
from daecore.inference.model.assets import ArtifactFile, ManagedBundle, stage_managed_bundle
from daecore.inference.model.cache import collect_model_cache, record_runtime_lease
from daecore.inference.model.prepare import PREPARE_DEGRADED, prepare_models

_REV_A = "a" * 40
_REV_B = "b" * 40


@pytest.fixture
def model_home(monkeypatch, tmp_path):
    root = tmp_path / "home"
    monkeypatch.setenv("DAECORE_HOME", str(root))
    monkeypatch.delenv("DAECORE_MODELS_HOME", raising=False)
    monkeypatch.delenv("DAECORE_MODELS_READ_ONLY", raising=False)
    return root / "models"


def _bundle(name: str, revision: str, content: bytes) -> ManagedBundle:
    return ManagedBundle(
        bundle=name,
        hf_repo="example/repo",
        revision=revision,
        artifacts=(ArtifactFile(
            "model.onnx",
            "model.onnx",
            hashlib.sha256(content).hexdigest(),
            len(content),
        ),),
    )


def _download(content: bytes):
    def download(_repo, filename, *, local_dir=None, **_kwargs):
        target = Path(local_dir) / filename
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(content)
        return str(target)

    return download


def test_tampered_lease_fails_closed_and_the_owner_can_repair_it(
    model_home, monkeypatch, tmp_path,
) -> None:
    bundle = _bundle("role", _REV_A, b"payload")
    monkeypatch.setattr("huggingface_hub.hf_hub_download", _download(b"payload"))
    stage_managed_bundle(bundle, quiet=True)
    runtime = tmp_path / "runtime"
    runtime.mkdir()
    lease = record_runtime_lease((bundle,), runtime_path=runtime)
    payload = json.loads(lease.read_text(encoding="utf-8"))
    payload["bundles"] = []
    lease.write_text(json.dumps(payload), encoding="utf-8")
    monkeypatch.setattr(
        cache_mod, "_protected_runtime_paths", lambda: (runtime.resolve(),),
    )

    report = collect_model_cache(now=10_000.0, grace_seconds=0)
    assert report.deleted_bundles == 0
    assert any(str(lease) in blocker for blocker in report.blockers)
    assert any("models prepare" in blocker for blocker in report.blockers)

    record_runtime_lease((bundle,), runtime_path=runtime)
    repaired = collect_model_cache(now=10_000.0, grace_seconds=0)
    assert not any(str(lease) in blocker for blocker in repaired.blockers)


def test_bundle_inventory_accepts_a_lexically_unresolved_models_home(
    model_home, monkeypatch,
) -> None:
    bundle = _bundle("role", _REV_A, b"payload")
    monkeypatch.setattr("huggingface_hub.hf_hub_download", _download(b"payload"))
    stage_managed_bundle(bundle, quiet=True)
    aliased = model_home / "unused-component" / ".."
    monkeypatch.setattr(cache_mod, "models_home", lambda: aliased)

    paths = cache_mod._bundle_dirs()
    assert len(paths) == 1
    assert cache_mod._bundle_record(paths[0]) is not None


def test_degraded_lease_write_preserves_prior_valid_bundles(
    model_home, monkeypatch, tmp_path,
) -> None:
    first = _bundle("embedder", _REV_A, b"embedder")
    second = _bundle("reranker", _REV_B, b"reranker")
    for bundle, content in ((first, b"embedder"), (second, b"reranker")):
        monkeypatch.setattr("huggingface_hub.hf_hub_download", _download(content))
        stage_managed_bundle(bundle, quiet=True)
    runtime = tmp_path / "runtime"
    runtime.mkdir()
    record_runtime_lease((first, second), runtime_path=runtime)

    record_runtime_lease((first,), runtime_path=runtime, preserve_existing=True)

    parsed = cache_mod._parse_lease(cache_mod._lease_path(runtime.resolve()))
    assert parsed is not None
    assert {path for path, _manifest in parsed[1]} == {
        first.dir().resolve(), second.dir().resolve(),
    }


def test_degraded_prepare_never_replaces_an_invalid_prior_lease(
    model_home, tmp_path,
) -> None:
    runtime = tmp_path / "runtime"
    runtime.mkdir()
    target = cache_mod._lease_path(runtime.resolve())
    target.parent.mkdir(parents=True)
    target.write_text("{torn", encoding="utf-8")

    with pytest.raises(RuntimeError, match="invalid prior model runtime lease"):
        record_runtime_lease((), runtime_path=runtime, preserve_existing=True)

    assert target.read_text(encoding="utf-8") == "{torn"


def test_prepare_marks_a_supported_degradation_as_lease_preserving(
    model_home, monkeypatch,
) -> None:
    from daecore.inference.lora_reranker import RerankerProviderUnavailable

    config = SimpleNamespace(
        embedder_model="Alibaba-NLP/gte-modernbert-base",
        reranker_model="daecore/gte-reranker-modernbert",
    )
    monkeypatch.setattr(prepare_mod, "prepare_embedder", lambda _model: None)
    monkeypatch.setattr(
        prepare_mod,
        "prepare_reranker",
        lambda _model: (_ for _ in ()).throw(
            RerankerProviderUnavailable("provider temporarily unavailable")
        ),
    )
    monkeypatch.setattr(prepare_mod, "prepare_classifier", lambda: None)
    calls = []
    monkeypatch.setattr(
        cache_mod,
        "record_runtime_lease",
        lambda bundles, **kwargs: calls.append((tuple(bundles), kwargs)),
    )
    monkeypatch.setattr(
        cache_mod, "collect_model_cache", lambda: cache_mod.CacheCollectionReport(),
    )

    result = prepare_models(config)

    assert result.state == PREPARE_DEGRADED
    assert calls and calls[0][1]["preserve_existing"] is True


def test_unreadable_cache_directory_stops_before_any_deletion(
    model_home, monkeypatch,
) -> None:
    real_children = cache_mod._children

    def unreadable(path):
        if Path(path).name == "managed":
            raise cache_mod.ModelCacheScanError("managed cache denied")
        return real_children(path)

    monkeypatch.setattr(cache_mod, "_children", unreadable)
    report = collect_model_cache(now=10_000.0, grace_seconds=0)
    assert report.deleted == 0
    assert report.blockers == ("managed cache denied",)
    assert report.errors == ("managed cache denied",)


def test_shared_retry_lock_does_not_swallow_a_body_lock_error(tmp_path) -> None:
    local = threading.Lock()
    with pytest.raises(LockHeldError, match="body fault"):
        with retry_exclusive(
            tmp_path / "cache.lock",
            local,
            timeout=1.0,
            poll=0.01,
            contention_message="held",
            timeout_message="timed out",
        ):
            raise LockHeldError("body fault")
    assert local.acquire(blocking=False)
    local.release()


def test_retired_custom_and_parser_enrichment_modules_are_absent() -> None:
    for name in (
        "daecore.inference.lora_embedder",
        "daecore.inference.lora_bundle",
        "daecore.parsers.span_classifier",
        "daecore.parsers.span_postprocess",
        "daecore.parsers.induced_rules",
        "daecore.parsers.inducer",
    ):
        assert importlib.util.find_spec(name) is None
