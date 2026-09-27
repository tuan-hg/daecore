"""Content reuse, runtime leases, and rollback-safe model collection."""
from __future__ import annotations

import hashlib
import os
import threading
from pathlib import Path

import pytest

from daecore.inference.model.assets import (
    ArtifactFile,
    ManagedBundle,
    bundle_staging_dir,
    model_stage_lock,
    stage_managed_bundle,
)
from daecore.inference.model.blob_store import blob_path
from daecore.inference.model.cache import (
    collect_model_cache,
    inspect_model_cache,
    record_runtime_lease,
)

_REV_A = "a" * 40
_REV_B = "b" * 40
_REV_C = "c" * 40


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
        artifacts=(
            ArtifactFile(
                "model.onnx",
                "model.onnx",
                hashlib.sha256(content).hexdigest(),
                len(content),
            ),
        ),
    )


def _download(content: bytes, calls: list[str] | None = None):
    def download(_repo, filename, *, local_dir=None, **_kwargs):
        if calls is not None:
            calls.append(filename)
        target = Path(local_dir) / filename
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(content)
        return str(target)

    return download


def _age_tree(path: Path, when: float) -> None:
    for root, dirs, files in os.walk(path):
        for name in (*dirs, *files):
            os.utime(Path(root) / name, (when, when))
    os.utime(path, (when, when))


def test_new_revision_reuses_identical_payload_without_network_or_copy(
    model_home, monkeypatch,
) -> None:
    content = b"shared-model-payload"
    first = _bundle("role", _REV_A, content)
    second = _bundle("role", _REV_B, content)
    calls: list[str] = []
    monkeypatch.setattr(
        "huggingface_hub.hf_hub_download", _download(content, calls)
    )
    stage_managed_bundle(first, quiet=True)
    assert calls == ["model.onnx"]

    monkeypatch.setattr(
        "huggingface_hub.hf_hub_download",
        lambda *_a, **_k: (_ for _ in ()).throw(AssertionError("network used")),
    )
    stage_managed_bundle(second, quiet=True)
    digest = hashlib.sha256(content).hexdigest()
    assert os.path.samefile(first.dir() / "model.onnx", second.dir() / "model.onnx")
    assert os.path.samefile(first.dir() / "model.onnx", blob_path(digest))

    inventory = inspect_model_cache(grace_seconds=10**9)
    assert inventory.logical_bundle_bytes == len(content) * 2
    assert inventory.unique_bundle_bytes == len(content)
    assert inventory.hardlink_savings_bytes == len(content)


def test_filesystem_without_hardlinks_keeps_one_complete_bundle_per_revision(
    model_home, monkeypatch,
) -> None:
    content = b"portable-fallback"
    first = _bundle("role", _REV_A, content)
    second = _bundle("role", _REV_B, content)
    calls: list[str] = []
    monkeypatch.setattr(os, "link", lambda *_a, **_k: (_ for _ in ()).throw(OSError("no links")))
    monkeypatch.setattr(
        "huggingface_hub.hf_hub_download", _download(content, calls)
    )
    stage_managed_bundle(first, quiet=True)
    stage_managed_bundle(second, quiet=True)
    assert calls == ["model.onnx", "model.onnx"]
    assert not blob_path(hashlib.sha256(content).hexdigest()).exists()


def test_collection_keeps_current_and_rollback_leases_only(
    model_home, monkeypatch, tmp_path,
) -> None:
    current = _bundle("role", _REV_A, b"current")
    rollback = _bundle("role", _REV_B, b"rollback")
    obsolete = _bundle("role", _REV_C, b"obsolete")
    for bundle, content in (
        (current, b"current"),
        (rollback, b"rollback"),
        (obsolete, b"obsolete"),
    ):
        monkeypatch.setattr(
            "huggingface_hub.hf_hub_download", _download(content)
        )
        stage_managed_bundle(bundle, quiet=True)

    current_runtime = tmp_path / "runtime-current"
    rollback_runtime = tmp_path / "runtime-rollback"
    current_runtime.mkdir()
    rollback_runtime.mkdir()
    record_runtime_lease((current,), runtime_path=current_runtime)
    record_runtime_lease((rollback,), runtime_path=rollback_runtime)
    monkeypatch.setattr(
        "daecore.inference.model.cache._protected_runtime_paths",
        lambda: (current_runtime.resolve(), rollback_runtime.resolve()),
    )
    old = 1_000.0
    for bundle in (current, rollback, obsolete):
        _age_tree(bundle.dir(), old)

    report = collect_model_cache(now=10_000.0, grace_seconds=1.0)
    assert report.deleted_bundles == 1
    assert current.dir().is_dir()
    assert rollback.dir().is_dir()
    assert not obsolete.dir().exists()
    assert report.deleted_blobs == 1


def test_missing_rollback_lease_blocks_complete_bundle_collection(
    model_home, monkeypatch, tmp_path,
) -> None:
    current = _bundle("role", _REV_A, b"current")
    obsolete = _bundle("role", _REV_B, b"obsolete")
    for bundle, content in ((current, b"current"), (obsolete, b"obsolete")):
        monkeypatch.setattr(
            "huggingface_hub.hf_hub_download", _download(content)
        )
        stage_managed_bundle(bundle, quiet=True)
        _age_tree(bundle.dir(), 1_000.0)
    current_runtime = tmp_path / "runtime-current"
    rollback_runtime = tmp_path / "runtime-old-without-lease"
    current_runtime.mkdir()
    rollback_runtime.mkdir()
    record_runtime_lease((current,), runtime_path=current_runtime)
    monkeypatch.setattr(
        "daecore.inference.model.cache._protected_runtime_paths",
        lambda: (current_runtime.resolve(), rollback_runtime.resolve()),
    )

    report = collect_model_cache(now=10_000.0, grace_seconds=1.0)
    assert report.deleted_bundles == 0
    assert obsolete.dir().exists()
    assert any("older rollback runtime remains protected" in reason for reason in report.blockers)


def test_existing_runtime_in_a_shared_model_home_protects_its_bundle(
    model_home, monkeypatch, tmp_path,
) -> None:
    shared = _bundle("role", _REV_A, b"shared-runtime")
    monkeypatch.setattr(
        "huggingface_hub.hf_hub_download", _download(b"shared-runtime")
    )
    stage_managed_bundle(shared, quiet=True)
    _age_tree(shared.dir(), 1_000.0)
    current_runtime = tmp_path / "runtime-current"
    other_runtime = tmp_path / "runtime-other-installation"
    current_runtime.mkdir()
    other_runtime.mkdir()
    record_runtime_lease((), runtime_path=current_runtime)
    record_runtime_lease((shared,), runtime_path=other_runtime)
    monkeypatch.setattr(
        "daecore.inference.model.cache._protected_runtime_paths",
        lambda: (current_runtime.resolve(),),
    )

    report = collect_model_cache(now=10_000.0, grace_seconds=0)
    assert report.deleted_bundles == 0
    assert shared.dir().is_dir()


def test_lease_is_collected_only_after_its_runtime_is_gone_and_grace_passes(
    model_home, monkeypatch, tmp_path,
) -> None:
    current_runtime = tmp_path / "runtime-current"
    retired_runtime = tmp_path / "runtime-retired"
    current_runtime.mkdir()
    retired_runtime.mkdir()
    record_runtime_lease((), runtime_path=current_runtime)
    retired_lease = record_runtime_lease((), runtime_path=retired_runtime)
    retired_runtime.rmdir()
    monkeypatch.setattr(
        "daecore.inference.model.cache._protected_runtime_paths",
        lambda: (current_runtime.resolve(),),
    )

    first = collect_model_cache(now=10_000.0, grace_seconds=1.0)
    assert first.deleted_leases == 0 and retired_lease.exists()
    report = collect_model_cache(now=10_002.0, grace_seconds=1.0)
    assert report.deleted_leases == 1
    assert report.lease_bytes_removed > 0
    assert not retired_lease.exists()

def test_unreadable_runtime_pointer_state_blocks_collection(
    model_home, monkeypatch,
) -> None:
    bundle = _bundle("role", _REV_A, b"payload")
    monkeypatch.setattr(
        "huggingface_hub.hf_hub_download", _download(b"payload")
    )
    stage_managed_bundle(bundle, quiet=True)
    _age_tree(bundle.dir(), 1_000.0)
    monkeypatch.setattr(
        "daecore.inference.model.cache._protected_runtime_paths",
        lambda: (_ for _ in ()).throw(RuntimeError("pointer unreadable")),
    )

    report = collect_model_cache(now=10_000.0, grace_seconds=0)
    assert report.deleted_bundles == 0
    assert bundle.dir().is_dir()
    assert any("could not be read" in reason for reason in report.blockers)


@pytest.mark.parametrize("contents", [b"", b" \n", b"\x81", b"relative-runtime"])
def test_damaged_rollback_marker_pauses_collection_until_removed(
    model_home, monkeypatch, tmp_path, contents,
) -> None:
    from daecore.daemon import runtime

    bundle = _bundle("role", _REV_A, b"rollback-model")
    monkeypatch.setattr(
        "huggingface_hub.hf_hub_download", _download(b"rollback-model")
    )
    stage_managed_bundle(bundle, quiet=True)
    _age_tree(bundle.dir(), 1_000.0)
    active = tmp_path / "active-runtime"
    active.mkdir()
    record_runtime_lease((), runtime_path=active)
    monkeypatch.setattr("daecore.inference.model.cache._runtime_path", lambda: active)
    marker = model_home.parent / "runtime" / "current.rollback"
    marker.parent.mkdir()
    marker.write_bytes(contents)

    state = runtime.health()
    assert state.rollback_error is not None
    assert not state.has_rollback
    report = collect_model_cache(now=10_000.0, grace_seconds=0)
    assert report.deleted == 0
    assert any("rollback marker" in reason for reason in report.blockers)
    assert bundle.dir().is_dir()
    assert marker.read_bytes() == contents

    # An absent marker is an ordinary installation without a predecessor.
    marker.unlink()
    assert runtime.health().rollback_error is None
    cleared = collect_model_cache(now=10_000.0, grace_seconds=0)
    assert not cleared.blockers
    assert cleared.deleted_bundles == 1
    assert not bundle.dir().exists()


def test_active_stage_is_never_collected(model_home, monkeypatch, tmp_path) -> None:
    destination = model_home / "managed" / "role" / f"{_REV_A[:12]}-{'1' * 12}"
    staging = bundle_staging_dir(destination)
    staging.mkdir(parents=True)
    partial = staging / "partial.incomplete"
    partial.write_bytes(b"partial")
    _age_tree(staging, 1_000.0)

    runtime = tmp_path / "runtime"
    runtime.mkdir()
    record_runtime_lease((), runtime_path=runtime)
    monkeypatch.setattr(
        "daecore.inference.model.cache._protected_runtime_paths",
        lambda: (runtime.resolve(),),
    )
    held = threading.Event()
    release = threading.Event()

    def holder():
        with model_stage_lock(destination):
            held.set()
            release.wait(10)

    thread = threading.Thread(target=holder, daemon=True)
    thread.start()
    assert held.wait(10)
    try:
        report = collect_model_cache(now=10_000.0, grace_seconds=1.0)
    finally:
        release.set()
        thread.join(timeout=10)
    assert report.skipped >= 1
    assert partial.is_file()


def test_read_only_model_home_never_collects(model_home, monkeypatch) -> None:
    monkeypatch.setenv("DAECORE_MODELS_READ_ONLY", "1")
    report = collect_model_cache(now=10_000.0, grace_seconds=0)
    assert report.deleted == 0
    assert report.blockers == ("model home is read-only",)
