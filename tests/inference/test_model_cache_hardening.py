"""Failure boundaries added by the managed-model cache hardening pass."""
from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from daecore._exclusive_lock import LockHeldError
from daecore.daemon.runtime import lease_runtime_targets
from daecore.inference import model_preparation as prepare_mod
from daecore.inference.model import cache as cache_mod
from daecore.inference.model.assets import ArtifactFile, ManagedBundle, stage_managed_bundle
from daecore.inference.model.cache import (
    collect_model_cache,
    inspect_model_cache,
    record_runtime_lease,
)
from daecore.inference.model_preparation import PREPARE_DEGRADED, prepare_models
from daecore.relay_support.protocol import MODEL_REPAIR_COMMAND
from tests._helpers.model_cache import protect_runtimes

_REV_A = "a" * 40
_REV_B = "b" * 40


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
    models_home, monkeypatch, tmp_path,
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
    protect_runtimes(monkeypatch, runtime.resolve())

    report = collect_model_cache(runtime_targets=lease_runtime_targets, now=10_000.0, grace_seconds=0)
    assert report.deleted_bundles == 0
    assert any(str(lease) in blocker for blocker in report.blockers)
    assert any(MODEL_REPAIR_COMMAND in blocker for blocker in report.blockers)

    record_runtime_lease((bundle,), runtime_path=runtime)
    repaired = collect_model_cache(runtime_targets=lease_runtime_targets, now=10_000.0, grace_seconds=0)
    assert not any(str(lease) in blocker for blocker in repaired.blockers)


def test_bundle_inventory_accepts_a_lexically_unresolved_models_home(
    models_home, monkeypatch,
) -> None:
    bundle = _bundle("role", _REV_A, b"payload")
    monkeypatch.setattr("huggingface_hub.hf_hub_download", _download(b"payload"))
    stage_managed_bundle(bundle, quiet=True)
    # The component exists: Windows drops "name/.." without looking, and other systems walk it.
    (models_home / "unused-component").mkdir()
    aliased = models_home / "unused-component" / ".."
    monkeypatch.setattr("daecore.paths.models_home", lambda: aliased)

    inventory = inspect_model_cache(runtime_targets=lease_runtime_targets)
    assert inventory.managed_bundles == 1
    assert inventory.partial_bundles == 0
    assert inventory.logical_bundle_bytes == len(b"payload")


def test_degraded_lease_write_preserves_prior_valid_bundles(
    models_home, monkeypatch, tmp_path,
) -> None:
    first = _bundle("embedder", _REV_A, b"embedder")
    second = _bundle("reranker", _REV_B, b"reranker")
    for bundle, content in ((first, b"embedder"), (second, b"reranker")):
        monkeypatch.setattr("huggingface_hub.hf_hub_download", _download(content))
        stage_managed_bundle(bundle, quiet=True)
    runtime = tmp_path / "runtime"
    runtime.mkdir()
    record_runtime_lease((first, second), runtime_path=runtime)

    lease = record_runtime_lease((first,), runtime_path=runtime, preserve_existing=True)
    payload = json.loads(lease.read_text(encoding="utf-8"))
    assert {models_home.joinpath("managed", row["path"]).resolve() for row in payload["bundles"]} == {
        first.dir().resolve(), second.dir().resolve(),
    }
    protect_runtimes(monkeypatch, runtime)
    assert inspect_model_cache(runtime_targets=lease_runtime_targets).protected_bundles == 2


def test_degraded_prepare_replaces_an_invalid_prior_lease(
    models_home, tmp_path, monkeypatch,
) -> None:
    runtime = tmp_path / "runtime"
    runtime.mkdir()
    target = record_runtime_lease((), runtime_path=runtime)
    target.write_text("{torn", encoding="utf-8")

    record_runtime_lease((), runtime_path=runtime, preserve_existing=True)

    payload = json.loads(target.read_text(encoding="utf-8"))
    assert Path(payload["runtime_path"]) == runtime.resolve()
    assert payload["bundles"] == []
    protect_runtimes(monkeypatch, runtime)
    assert collect_model_cache(runtime_targets=lease_runtime_targets).blockers == ()


def test_prepare_marks_a_supported_degradation_as_lease_preserving(
    models_home, monkeypatch, configuration_authority,
) -> None:
    from daecore.inference.roles.lora_reranker import RerankerProviderUnavailable

    config = SimpleNamespace(
        embedder_model="daecore/embeddinggemma-300m-memory-ft-v2",
        reranker_model="daecore/ettin-150m-memory-reranker-ft-v1",
    )
    monkeypatch.setattr("daecore.inference.providers.rerank_providers", lambda: ['CUDAExecutionProvider', 'CPUExecutionProvider'])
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
    result = prepare_models(config, collect=cache_mod.CacheCollectionReport, require_mapping=lambda _reranker: None)

    assert result.state == PREPARE_DEGRADED
    assert calls and calls[0][1]["preserve_existing"] is True


def test_unreadable_cache_directory_stops_before_any_deletion(
    models_home, monkeypatch,
) -> None:
    real_children = Path.iterdir

    def unreadable(path):
        if Path(path).name == "managed":
            raise PermissionError("managed cache denied")
        return real_children(path)

    monkeypatch.setattr(Path, "iterdir", unreadable)
    report = collect_model_cache(runtime_targets=lease_runtime_targets, now=10_000.0, grace_seconds=0)
    assert report.deleted == 0
    assert len(report.blockers) == 1 and "managed cache denied" in report.blockers[0]
    assert report.errors == report.blockers


def test_a_lock_error_inside_the_cache_guard_escapes_and_frees_the_guard(
    models_home, monkeypatch, tmp_path,
) -> None:
    runtime = tmp_path / "runtime"
    runtime.mkdir()

    def held(*_args, **_kwargs):
        raise LockHeldError("body fault")

    with monkeypatch.context() as patch:
        patch.setattr(cache_mod, "atomic_write_bytes", held)
        with pytest.raises(LockHeldError, match="body fault"):
            record_runtime_lease((), runtime_path=runtime, lock_timeout=0)
    # A call that may not wait acquires the guard's thread and process locks at once.
    assert record_runtime_lease((), runtime_path=runtime, lock_timeout=0).is_file()


def test_retired_custom_and_parser_enrichment_modules_are_absent() -> None:
    for name in (
        "daecore.inference.lora_embedder",
        "daecore.inference.lora_bundle",
        "daecore.parsers",
    ):
        assert importlib.util.find_spec(name) is None
