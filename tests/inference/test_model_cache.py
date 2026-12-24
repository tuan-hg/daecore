"""Content reuse, runtime leases, and rollback-safe model collection."""
from __future__ import annotations

import hashlib
import json
import os
import threading
from pathlib import Path

import pytest

from daecore.daemon.runtime import lease_runtime_targets
from daecore.inference.model.assets import (
    BUNDLE_SENTINEL,
    ArtifactFile,
    ManagedBundle,
)
from daecore.inference.model.cache import (
    collect_model_cache,
    inspect_model_cache,
    record_runtime_lease,
)
from daecore.inference.model.stage_lock import (
    bundle_staging_dir,
    model_stage_lock,
)
from daecore.inference.model.staging import stage_managed_bundle
from tests._helpers.model_cache import protect_runtimes

_REV_A = "a" * 40
_REV_B = "b" * 40
_REV_C = "c" * 40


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


def _pooled(models_home: Path, sha256: str) -> list[Path]:
    """The pooled copies of one payload: files under the models directory named by its digest."""
    return [path for path in models_home.rglob(sha256) if path.is_file()]


def _age_tree(path: Path, when: float) -> None:
    for root, dirs, files in os.walk(path):
        for name in (*dirs, *files):
            os.utime(Path(root) / name, (when, when))
    os.utime(path, (when, when))


def test_new_revision_reuses_verified_bytes_without_sharing_mutable_files(
    models_home, monkeypatch,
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
    assert not os.path.samefile(first.dir() / "model.onnx", second.dir() / "model.onnx")
    pooled = _pooled(models_home, digest)
    assert len(pooled) == 1 and not os.path.samefile(first.dir() / "model.onnx", pooled[0])
    pooled[0].write_bytes(b'cache writer changed this object')
    assert (first.dir() / 'model.onnx').read_bytes() == content
    assert (second.dir() / 'model.onnx').read_bytes() == content

    inventory = inspect_model_cache(runtime_targets=lease_runtime_targets, grace_seconds=10**9)
    assert inventory.logical_bundle_bytes == len(content) * 2
    assert inventory.unique_bundle_bytes == len(content) * 2
    assert inventory.hardlink_savings_bytes == 0


def test_private_materialization_and_collection_preserve_the_legacy_rollback_bundle(models_home, tmp_path, monkeypatch):
    content = b'legacy model bytes'
    bundle = _bundle('role', _REV_A, content)
    legacy_manifest = {'schema': 'daecore.model-artifact-manifest.v1',
                       'files': [item.identity() for item in bundle.artifacts]}
    legacy_sha = hashlib.sha256(json.dumps(legacy_manifest, ensure_ascii=False,
        sort_keys=True, separators=(',', ':')).encode()).hexdigest()
    legacy = models_home / 'managed/role' / f'{_REV_A[:12]}-{legacy_sha[:12]}'
    legacy.mkdir(parents=True)
    digest = hashlib.sha256(content).hexdigest()
    pooled = models_home / 'blobs/sha256' / digest[:2] / digest
    pooled.parent.mkdir(parents=True)
    pooled.write_bytes(content)
    os.link(pooled, legacy / 'model.onnx')
    sentinel = {**bundle.sentinel_payload(), 'manifest_sha256': legacy_sha}
    sentinel_bytes = json.dumps(sentinel).encode()
    (legacy / BUNDLE_SENTINEL).write_bytes(sentinel_bytes)
    original_inode = (legacy / 'model.onnx').stat().st_ino
    current, rollback = tmp_path / 'runtime-current', tmp_path / 'runtime-rollback'
    current.mkdir()
    rollback.mkdir()
    lease_path = record_runtime_lease((), runtime_path=rollback)
    lease = json.loads(lease_path.read_bytes())
    lease.pop('self_sha256')
    lease['bundles'] = [{'path': legacy.relative_to(models_home / 'managed').as_posix(), 'manifest_sha256': legacy_sha}]
    lease['self_sha256'] = hashlib.sha256(json.dumps(lease, ensure_ascii=False,
        sort_keys=True, separators=(',', ':')).encode()).hexdigest()
    lease_path.write_text(json.dumps(lease), encoding='utf-8')
    monkeypatch.setattr('huggingface_hub.hf_hub_download', lambda *_a, **_kw: pytest.fail('verified legacy bytes were not reused'))
    fresh = stage_managed_bundle(bundle, quiet=True)
    assert fresh != legacy
    assert not os.path.samefile(fresh / 'model.onnx', pooled)
    record_runtime_lease((bundle,), runtime_path=current)
    protect_runtimes(monkeypatch, current.resolve(), rollback.resolve())
    report = collect_model_cache(runtime_targets=lease_runtime_targets, now=10**10, grace_seconds=0)
    assert report.deleted_bundles == 0
    assert (legacy / 'model.onnx').read_bytes() == content
    assert (legacy / 'model.onnx').stat().st_ino == original_inode
    assert (legacy / BUNDLE_SENTINEL).read_bytes() == sentinel_bytes
    assert (fresh / 'model.onnx').read_bytes() == content


def test_filesystem_without_hardlinks_keeps_one_complete_bundle_per_revision(
    models_home, monkeypatch,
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
    assert calls == ["model.onnx"]
    assert len(_pooled(models_home, hashlib.sha256(content).hexdigest())) == 1


@pytest.mark.parametrize('serving', [False, True])
def test_collection_keeps_current_and_rollback_leases_only(
    models_home, monkeypatch, tmp_path, serving,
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
    protect_runtimes(monkeypatch, current_runtime.resolve(), rollback_runtime.resolve())
    old = 1_000.0
    for bundle in (current, rollback, obsolete):
        _age_tree(bundle.dir(), old)

    if serving:
        from daecore.inference.model.assets import (
            ModelAssetsReadOnly,
            enforce_read_only_model_opens,
        )

        enforce_read_only_model_opens()
        with pytest.raises(ModelAssetsReadOnly):
            stage_managed_bundle(_bundle('missing', _REV_A, b'not prepared'), quiet=True)

    report = collect_model_cache(runtime_targets=lease_runtime_targets, now=10_000.0, grace_seconds=1.0)
    assert report.deleted_bundles == 1
    assert current.dir().is_dir()
    assert rollback.dir().is_dir()
    assert not obsolete.dir().exists()
    assert report.deleted_blobs == 3
    assert (current.dir() / 'model.onnx').read_bytes() == b'current'
    assert (rollback.dir() / 'model.onnx').read_bytes() == b'rollback'


def test_missing_rollback_lease_blocks_complete_bundle_collection(
    models_home, monkeypatch, tmp_path,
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
    protect_runtimes(monkeypatch, current_runtime.resolve(), rollback_runtime.resolve())

    report = collect_model_cache(runtime_targets=lease_runtime_targets, now=10_000.0, grace_seconds=1.0)
    assert report.deleted_bundles == 0
    assert obsolete.dir().exists()
    assert any("older rollback runtime remains protected" in reason for reason in report.blockers)


def test_existing_runtime_in_a_shared_model_home_protects_its_bundle(
    models_home, monkeypatch, tmp_path,
) -> None:
    shared = _bundle("role", _REV_A, b"shared-runtime")
    monkeypatch.setattr(
        "huggingface_hub.hf_hub_download", _download(b"shared-runtime")
    )
    stage_managed_bundle(shared, quiet=True)
    current_runtime = tmp_path / "runtime-current"
    other_runtime = tmp_path / "runtime-other-installation"
    current_runtime.mkdir()
    other_runtime.mkdir()
    record_runtime_lease((), runtime_path=current_runtime)
    record_runtime_lease((shared,), runtime_path=other_runtime)
    # Lease verification may refresh the stamp; age the complete published tree.
    _age_tree(shared.dir(), 1_000.0)
    protect_runtimes(monkeypatch, current_runtime.resolve())

    report = collect_model_cache(runtime_targets=lease_runtime_targets, now=10_000.0, grace_seconds=0)
    assert report.deleted_bundles == 0
    assert shared.dir().is_dir()


def test_lease_is_collected_only_after_its_runtime_is_gone_and_grace_passes(
    models_home, monkeypatch, tmp_path,
) -> None:
    current_runtime = tmp_path / "runtime-current"
    retired_runtime = tmp_path / "runtime-retired"
    current_runtime.mkdir()
    retired_runtime.mkdir()
    record_runtime_lease((), runtime_path=current_runtime)
    retired_lease = record_runtime_lease((), runtime_path=retired_runtime)
    retired_runtime.rmdir()
    protect_runtimes(monkeypatch, current_runtime.resolve())

    first = collect_model_cache(runtime_targets=lease_runtime_targets, now=10_000.0, grace_seconds=1.0)
    assert first.deleted_leases == 0 and retired_lease.exists()
    report = collect_model_cache(runtime_targets=lease_runtime_targets, now=10_002.0, grace_seconds=1.0)
    assert report.deleted_leases == 1
    assert report.lease_bytes_removed > 0
    assert not retired_lease.exists()

def test_unreadable_runtime_pointer_state_blocks_collection(
    models_home, monkeypatch,
) -> None:
    bundle = _bundle("role", _REV_A, b"payload")
    monkeypatch.setattr(
        "huggingface_hub.hf_hub_download", _download(b"payload")
    )
    stage_managed_bundle(bundle, quiet=True)
    _age_tree(bundle.dir(), 1_000.0)
    monkeypatch.setattr("daecore.daemon.runtime.health", lambda: (_ for _ in ()).throw(RuntimeError("pointer unreadable")))

    report = collect_model_cache(runtime_targets=lease_runtime_targets, now=10_000.0, grace_seconds=0)
    assert report.deleted_bundles == 0
    assert bundle.dir().is_dir()
    assert any("could not be read" in reason for reason in report.blockers)


@pytest.mark.parametrize("contents", [b"", b" \n", b"\x81", b"relative-runtime"])
def test_damaged_rollback_marker_pauses_collection_until_removed(
    models_home, monkeypatch, contents,
) -> None:
    from daecore.daemon import runtime

    bundle = _bundle("role", _REV_A, b"rollback-model")
    monkeypatch.setattr(
        "huggingface_hub.hf_hub_download", _download(b"rollback-model")
    )
    stage_managed_bundle(bundle, quiet=True)
    _age_tree(bundle.dir(), 1_000.0)
    # Record the actual test interpreter's lease in the isolated model home.
    record_runtime_lease(())
    marker = models_home.parent / "runtime" / "current.rollback"
    marker.parent.mkdir()
    marker.write_bytes(contents)

    state = runtime.health()
    assert state.rollback_error is not None
    assert not state.has_rollback
    report = collect_model_cache(runtime_targets=lease_runtime_targets, now=10_000.0, grace_seconds=0)
    assert report.deleted == 0
    assert any("rollback marker" in reason for reason in report.blockers)
    assert bundle.dir().is_dir()
    assert marker.read_bytes() == contents

    # An absent marker is an ordinary installation without a predecessor.
    marker.unlink()
    assert runtime.health().rollback_error is None
    cleared = collect_model_cache(runtime_targets=lease_runtime_targets, now=10_000.0, grace_seconds=0)
    assert not cleared.blockers
    assert cleared.deleted_bundles == 1
    assert not bundle.dir().exists()


def test_active_stage_is_never_collected(models_home, monkeypatch, tmp_path) -> None:
    destination = models_home / "managed" / "role" / f"{_REV_A[:12]}-{'1' * 12}"
    staging = bundle_staging_dir(destination)
    staging.mkdir(parents=True)
    partial = staging / "partial.incomplete"
    partial.write_bytes(b"partial")
    _age_tree(staging, 1_000.0)

    runtime = tmp_path / "runtime"
    runtime.mkdir()
    record_runtime_lease((), runtime_path=runtime)
    protect_runtimes(monkeypatch, runtime.resolve())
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
        report = collect_model_cache(runtime_targets=lease_runtime_targets, now=10_000.0, grace_seconds=1.0)
    finally:
        release.set()
        thread.join(timeout=10)
    assert report.skipped >= 1
    assert partial.is_file()


def test_read_only_model_home_never_collects(models_home, monkeypatch) -> None:
    monkeypatch.setenv("DAECORE_MODELS_READ_ONLY", "1")
    report = collect_model_cache(runtime_targets=lease_runtime_targets, now=10_000.0, grace_seconds=0)
    assert report.deleted == 0
    assert report.blockers == ("model home is read-only",)
