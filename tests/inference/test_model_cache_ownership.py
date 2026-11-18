"""Runtime ownership and bounded cleanup for managed model bytes."""
from __future__ import annotations

import contextlib
import hashlib
import json
import os
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from daecore._exclusive_lock import LockHeldError
from daecore.daemon.runtime import lease_runtime_targets
from daecore.inference import model_preparation as prepare_mod
from daecore.inference.hardware import ONNX_RUNTIME_VERSION
from daecore.inference.model import _locking, blob_store
from daecore.inference.model import assets as assets_mod
from daecore.inference.model import cache as cache_mod
from daecore.inference.model.assets import ArtifactFile, ManagedBundle, stage_managed_bundle
from daecore.inference.model.blob_store import blob_path
from daecore.inference.model.cache import (
    collect_model_cache,
    inspect_model_cache,
    record_runtime_bundle,
    record_runtime_lease,
)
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


def _age(path: Path, when: float) -> None:
    for root, dirs, files in os.walk(path):
        for name in (*dirs, *files):
            os.utime(Path(root) / name, (when, when))
    os.utime(path, (when, when))


def test_runtime_bundle_claim_is_additive_and_proved_under_the_cache_guard(
    models_home, monkeypatch, tmp_path,
) -> None:
    first = _bundle("embedder", _REV_A, b"embedder")
    second = _bundle("reranker", _REV_B, b"reranker")
    for bundle, content in ((first, b"embedder"), (second, b"reranker")):
        monkeypatch.setattr("huggingface_hub.hf_hub_download", _download(content))
        stage_managed_bundle(bundle, quiet=True)
    runtime = tmp_path / "runtime"
    runtime.mkdir()
    record_runtime_lease((first,), runtime_path=runtime)
    real_ready = assets_mod.bundle_ready

    def guarded_ready(bundle):
        with pytest.raises(TimeoutError, match="model cache lock timed out"):
            record_runtime_lease((), runtime_path=runtime, lock_timeout=0)
        return real_ready(bundle)

    monkeypatch.setattr(assets_mod, "bundle_ready", guarded_ready)
    lease = record_runtime_bundle(second, runtime_path=runtime)
    payload = json.loads(lease.read_text(encoding="utf-8"))
    assert {models_home.joinpath("managed", row["path"]).resolve() for row in payload["bundles"]} == {
        first.dir().resolve(), second.dir().resolve(),
    }
    protect_runtimes(monkeypatch, runtime)
    assert inspect_model_cache(runtime_targets=lease_runtime_targets).protected_bundles == 2


def test_an_unchanged_claim_needs_no_lease_rewrite(
    models_home, monkeypatch, tmp_path,
) -> None:
    bundle = _bundle("embedder", _REV_A, b"embedder")
    monkeypatch.setattr("huggingface_hub.hf_hub_download", _download(b"embedder"))
    stage_managed_bundle(bundle, quiet=True)
    runtime = tmp_path / "runtime"
    runtime.mkdir()
    lease = record_runtime_lease((bundle,), runtime_path=runtime)
    before = lease.read_bytes()
    monkeypatch.setattr(
        cache_mod,
        "atomic_write_bytes",
        lambda *_args: pytest.fail("an unchanged claim must stay read-only"),
    )

    assert record_runtime_bundle(bundle, runtime_path=runtime) == lease
    assert lease.read_bytes() == before


def test_deadline_bound_claim_refuses_a_busy_cache_guard_without_waiting(
    models_home, monkeypatch, tmp_path,
) -> None:
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event

    bundle = _bundle("embedder", _REV_A, b"embedder")
    entered, release = Event(), Event()
    real_write = cache_mod.atomic_write_bytes

    def held_write(*args):
        entered.set()
        assert release.wait(5), 'the competing claim did not finish'
        return real_write(*args)

    monkeypatch.setattr(cache_mod, 'atomic_write_bytes', held_write)
    with ThreadPoolExecutor(max_workers=1) as executor:
        writer = executor.submit(record_runtime_lease, (), runtime_path=tmp_path / 'runtime')
        try:
            assert entered.wait(5), 'the lease writer did not acquire ownership'
            with pytest.raises(TimeoutError, match="model cache lock timed out"):
                record_runtime_bundle(bundle, wait=False)
        finally:
            release.set()
        assert writer.result().is_file()


@pytest.mark.parametrize('cache_wait', [False, True])
def test_reranker_claims_the_selected_realization_after_staging(
    monkeypatch, tmp_path, cache_wait,
) -> None:
    from daecore.inference.roles import lora_reranker as reranker

    class _Session:
        @staticmethod
        def get_providers():
            return ["CUDAExecutionProvider", "CPUExecutionProvider"]

    class _Reranker:
        def __init__(self, **_kwargs):
            self.session = _Session()

    owned, staged = [], []
    monkeypatch.setitem(sys.modules, "onnxruntime", SimpleNamespace(__version__=ONNX_RUNTIME_VERSION))
    monkeypatch.setattr(reranker, "LoraOnnxReranker", _Reranker)
    monkeypatch.setattr(
        reranker, "_stage_rerank_bundle",
        lambda _spec, *, wait: staged.append(wait) or tmp_path,
    )
    monkeypatch.setattr(
        cache_mod, "record_runtime_bundle",
        lambda bundle, *, wait: owned.append((bundle, wait)),
    )

    reranker.make_reranker(
        providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
        model_id="daecore/ettin-150m-memory-reranker-ft-v1",
        wait=False,
        cache_wait=cache_wait,
    )

    primary = reranker.RERANK_BUNDLE_SPECS["daecore/ettin-150m-memory-reranker-ft-v1"]
    assert staged == [False]
    assert owned == [(primary.managed_bundle(), cache_wait)]


def test_failed_ownership_publication_degrades_prepare_and_skips_collection(
    models_home, monkeypatch, configuration_authority,
) -> None:
    config = SimpleNamespace(
        embedder_model="daecore/embeddinggemma-300m-memory-ft-v2",
        reranker_model="daecore/ettin-150m-memory-reranker-ft-v1",
    )
    monkeypatch.setattr(prepare_mod, "prepare_embedder", lambda _model: None)
    monkeypatch.setattr(prepare_mod, "prepare_reranker", lambda _model: None)
    monkeypatch.setattr(prepare_mod, "prepare_classifier", lambda: None)
    monkeypatch.setattr(
        cache_mod,
        "record_runtime_lease",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(OSError("disk full")),
    )
    result = prepare_mod.prepare_models(
        config, collect=lambda: pytest.fail("collection must not run without ownership proof"),
        require_mapping=lambda _reranker: None,
    )

    assert result.state == prepare_mod.PREPARE_DEGRADED
    assert result.roles[-1].role == "model ownership"
    assert "disk full" in result.roles[-1].detail
    assert result.cache is not None and result.cache.blockers


def test_runtime_return_clears_the_old_absence_window(
    models_home, monkeypatch, tmp_path,
) -> None:
    current = tmp_path / "current"
    other = tmp_path / "other"
    current.mkdir()
    other.mkdir()
    record_runtime_lease((), runtime_path=current)
    lease = record_runtime_lease((), runtime_path=other)
    protect_runtimes(monkeypatch, current.resolve())
    other.rmdir()
    assert collect_model_cache(runtime_targets=lease_runtime_targets, now=100.0, grace_seconds=10.0).deleted_leases == 0
    absence = lease.with_suffix(".absent")
    assert absence.is_file()

    other.mkdir()
    collect_model_cache(runtime_targets=lease_runtime_targets, now=200.0, grace_seconds=10.0)
    assert not absence.exists()
    other.rmdir()
    assert collect_model_cache(runtime_targets=lease_runtime_targets, now=300.0, grace_seconds=10.0).deleted_leases == 0
    assert lease.is_file()
    assert collect_model_cache(runtime_targets=lease_runtime_targets, now=311.0, grace_seconds=10.0).deleted_leases == 1


def test_absent_runtime_keeps_its_bundle_until_absence_exceeds_grace(
    models_home, monkeypatch, tmp_path,
) -> None:
    bundle = _bundle("shared", _REV_A, b"shared")
    monkeypatch.setattr("huggingface_hub.hf_hub_download", _download(b"shared"))
    stage_managed_bundle(bundle, quiet=True)
    current = tmp_path / "current"
    other = tmp_path / "other"
    current.mkdir()
    other.mkdir()
    record_runtime_lease((), runtime_path=current)
    record_runtime_lease((bundle,), runtime_path=other)
    _age(bundle.dir(), 1_000.0)
    protect_runtimes(monkeypatch, current.resolve())
    other.rmdir()

    first = collect_model_cache(runtime_targets=lease_runtime_targets, now=10_000.0, grace_seconds=10.0)
    assert first.deleted_bundles == 0 and bundle.dir().is_dir()
    second = collect_model_cache(runtime_targets=lease_runtime_targets, now=10_011.0, grace_seconds=10.0)
    assert second.deleted_leases == 1 and second.deleted_bundles == 1
    assert not bundle.dir().exists()


def _sealed_absence(material: dict) -> str:
    """An absence record sealed the way the cache seals its own."""
    canonical = json.dumps(material, ensure_ascii=False, separators=(",", ":"), sort_keys=True)
    return json.dumps({**material, "self_sha256": hashlib.sha256(canonical.encode("utf-8")).hexdigest()})


@pytest.mark.parametrize('damage', ['torn', 'unexpected-field'])
def test_invalid_absence_evidence_keeps_the_lease_and_bundle(
    models_home, monkeypatch, tmp_path, damage,
) -> None:
    bundle = _bundle("shared", _REV_A, b"shared")
    monkeypatch.setattr("huggingface_hub.hf_hub_download", _download(b"shared"))
    stage_managed_bundle(bundle, quiet=True)
    current = tmp_path / "current"
    other = tmp_path / "other"
    current.mkdir()
    other.mkdir()
    record_runtime_lease((), runtime_path=current)
    lease = record_runtime_lease((bundle,), runtime_path=other)
    _age(bundle.dir(), 1_000.0)
    # This version's record stays refused when torn or carrying a field it never writes.
    lease.with_suffix(".absent").write_text("{torn" if damage == "torn" else _sealed_absence({
        "schema": "daecore.model-runtime-absence.v1", "runtime_path": str(other.resolve()),
        "first_observed_absent": 1.0, "recorded_by": "unknown",
    }), encoding="utf-8")
    protect_runtimes(monkeypatch, current.resolve())
    other.rmdir()

    report = collect_model_cache(runtime_targets=lease_runtime_targets, now=10_000.0, grace_seconds=0)

    assert lease.is_file() and bundle.dir().is_dir()
    assert any("absence evidence is invalid" in blocker for blocker in report.blockers)


@pytest.mark.parametrize('extra', [{}, {'recorded_by': 'another build'}])
def test_another_versions_absence_record_restarts_the_clock(
    models_home, monkeypatch, tmp_path, extra,
) -> None:
    bundle = _bundle("shared", _REV_A, b"shared")
    monkeypatch.setattr("huggingface_hub.hf_hub_download", _download(b"shared"))
    stage_managed_bundle(bundle, quiet=True)
    current = tmp_path / "current"
    other = tmp_path / "other"
    current.mkdir()
    other.mkdir()
    record_runtime_lease((), runtime_path=current)
    lease = record_runtime_lease((bundle,), runtime_path=other)
    _age(bundle.dir(), 1_000.0)
    # Sealed like any absence record, in a format another version writes, which
    # may name other fields. Its long-past start would allow deletion at once if
    # this version trusted it.
    material = {
        "schema": "daecore.model-runtime-absence.v0",
        "runtime_path": str(other.resolve()),
        "first_observed_absent": 1.0,
        **extra,
    }
    lease.with_suffix(".absent").write_text(_sealed_absence(material), encoding="utf-8")
    protect_runtimes(monkeypatch, current.resolve())
    other.rmdir()

    first = collect_model_cache(runtime_targets=lease_runtime_targets, now=10_000.0, grace_seconds=10.0)
    assert lease.is_file() and bundle.dir().is_dir()
    assert not any("absence evidence" in blocker for blocker in first.blockers)
    second = collect_model_cache(runtime_targets=lease_runtime_targets, now=10_011.0, grace_seconds=10.0)
    assert second.deleted_leases == 1 and second.deleted_bundles == 1


def test_unknown_bundle_keeps_pool_dependencies_until_ownership_is_resolved(
    models_home, monkeypatch, tmp_path,
) -> None:
    unknown = models_home / "managed" / "future" / f"{_REV_A[:12]}-{'1' * 12}"
    unknown.mkdir(parents=True)
    (unknown / "opaque-model-file").write_bytes(b"owned by the directory")
    digest = hashlib.sha256(b"unreferenced").hexdigest()
    pooled = blob_path(digest)
    pooled.parent.mkdir(parents=True)
    pooled.write_bytes(b"unreferenced")
    runtime = tmp_path / "runtime"
    runtime.mkdir()
    record_runtime_lease((), runtime_path=runtime)
    protect_runtimes(monkeypatch, runtime.resolve())

    report = collect_model_cache(runtime_targets=lease_runtime_targets, now=10_000.0, grace_seconds=0)

    assert unknown.is_dir()
    assert report.deleted_blobs == 0
    assert pooled.exists()
    assert any(str(unknown) in blocker for blocker in report.blockers)
    # Simulate the explicitly reviewed removal of this fixture's foreign data.
    (unknown / 'opaque-model-file').unlink()
    unknown.rmdir()
    assert collect_model_cache(runtime_targets=lease_runtime_targets, grace_seconds=0).deleted_blobs == 1
    assert not pooled.exists()


def test_pool_crash_residue_is_counted_and_collected(
    models_home, monkeypatch, tmp_path,
) -> None:
    digest = hashlib.sha256(b"orphaned-hard-link").hexdigest()
    residue = blob_path(digest).with_name(f".{digest}.link-{'1' * 32}")
    residue.parent.mkdir(parents=True)
    residue.write_bytes(b"orphaned-hard-link")
    os.utime(residue, (1_000.0, 1_000.0))
    runtime = tmp_path / "runtime"
    runtime.mkdir()
    record_runtime_lease((), runtime_path=runtime)
    protect_runtimes(monkeypatch, runtime.resolve())

    assert inspect_model_cache(runtime_targets=lease_runtime_targets).blob_bytes >= residue.stat().st_size
    report = collect_model_cache(runtime_targets=lease_runtime_targets, now=10_000.0, grace_seconds=0)

    assert report.deleted_blobs == 1
    assert report.blob_bytes_removed == len(b"orphaned-hard-link")
    assert not residue.exists()


def test_blob_collection_does_not_hold_the_global_cache_guard(
    models_home, monkeypatch, tmp_path,
) -> None:
    digest = hashlib.sha256(b"unreferenced").hexdigest()
    pooled = blob_path(digest)
    pooled.parent.mkdir(parents=True)
    pooled.write_bytes(b"unreferenced")
    runtime = tmp_path / "runtime"
    runtime.mkdir()
    record_runtime_lease((), runtime_path=runtime)
    protect_runtimes(monkeypatch, runtime.resolve())

    @contextlib.contextmanager
    def guard(_digest, *, wait):
        assert wait is False
        assert record_runtime_lease((), runtime_path=runtime, lock_timeout=0).is_file()
        yield None

    monkeypatch.setattr(blob_store, "blob_guard", guard)
    assert collect_model_cache(runtime_targets=lease_runtime_targets, now=10_000.0, grace_seconds=0).deleted_blobs == 1


def test_failed_recursive_removal_never_restores_a_partial_serving_bundle(
    models_home, monkeypatch, tmp_path,
) -> None:
    bundle = _bundle("obsolete", _REV_A, b"payload")
    monkeypatch.setattr("huggingface_hub.hf_hub_download", _download(b"payload"))
    stage_managed_bundle(bundle, quiet=True)
    _age(bundle.dir(), 1_000.0)
    runtime = tmp_path / "runtime"
    runtime.mkdir()
    record_runtime_lease((), runtime_path=runtime)
    protect_runtimes(monkeypatch, runtime.resolve())

    def partial_failure(path):
        next(Path(path).rglob("model.onnx")).unlink()
        raise OSError("interrupted recursive delete")

    real_rmtree = shutil.rmtree
    monkeypatch.setattr(shutil, "rmtree", partial_failure)
    report = collect_model_cache(runtime_targets=lease_runtime_targets, now=10_000.0, grace_seconds=0)

    assert not bundle.dir().exists()
    residues = list(bundle.dir().parent.glob(f".{bundle.dir().name}.gc-*"))
    assert residues
    assert any("interrupted recursive delete" in error for error in report.errors)
    monkeypatch.setattr(shutil, "rmtree", real_rmtree)
    _age(residues[0], 1_000.0)
    repaired = collect_model_cache(runtime_targets=lease_runtime_targets, now=10_000.0, grace_seconds=0)
    assert repaired.deleted_staging == 1 and not residues[0].exists()


def test_retry_exclusive_uses_one_total_timeout_budget(monkeypatch, tmp_path) -> None:
    clock = [0.0]

    class _ThreadLock:
        def acquire(self, *, timeout):
            assert timeout == pytest.approx(10.0)
            clock[0] = 6.0
            return True

        def release(self):
            pass

    @contextlib.contextmanager
    def held(*_args, **_kwargs):
        raise LockHeldError("held")
        yield  # pragma: no cover

    monkeypatch.setattr(_locking.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(_locking.time, "sleep", lambda delay: clock.__setitem__(0, clock[0] + delay))
    monkeypatch.setattr(_locking, "acquire_exclusive", held)

    with pytest.raises(TimeoutError):
        with _locking.retry_exclusive(
            tmp_path / "lock", _ThreadLock(), timeout=10.0, poll=3.0,
            contention_message="held", timeout_message="timed out",
        ):
            pass
    assert clock[0] == pytest.approx(10.0)


def test_read_only_model_home_never_reports_an_unprovable_active_stage(
    models_home, monkeypatch,
) -> None:
    destination = models_home / "managed" / "role" / f"{_REV_A[:12]}-{'1' * 12}"
    assets_mod.bundle_staging_dir(destination).mkdir(parents=True)
    monkeypatch.setenv("DAECORE_MODELS_READ_ONLY", "1")
    monkeypatch.setattr(
        assets_mod,
        "exclusive_lock_held",
        lambda _path: pytest.fail("read-only status must not probe a writable lock"),
    )

    assert assets_mod.model_stage_in_progress(destination) is False


@pytest.mark.parametrize('other_owner', ['none', 'rollback', 'another-home'])
def test_classifier_removal_collects_only_unprotected_family(models_home, monkeypatch, tmp_path, other_owner):
    from daecore.inference.model.cache import release_runtime_bundle_family

    classifier = _bundle('classifier', _REV_A, b'classifier')
    core = _bundle('core', _REV_B, b'core')
    unused = _bundle('unrelated', _REV_A, b'unrelated')
    for bundle, content in ((classifier, b'classifier'), (core, b'core'), (unused, b'unrelated')):
        monkeypatch.setattr('huggingface_hub.hf_hub_download', _download(content))
        stage_managed_bundle(bundle, quiet=True)
    current = tmp_path / 'runtime-current'
    current.mkdir()
    record_runtime_lease((classifier, core), runtime_path=current)
    rollback = None
    if other_owner != 'none':
        owner = tmp_path / other_owner
        owner.mkdir()
        record_runtime_lease((classifier,), runtime_path=owner)
        rollback = owner if other_owner == 'rollback' else None
    protect_runtimes(monkeypatch, current, rollback)

    assert release_runtime_bundle_family('classifier', runtime_path=current)
    report = collect_model_cache(runtime_targets=lease_runtime_targets, grace_seconds=0,
                                 only_bundles=frozenset({'classifier'}))
    assert not report.errors and not report.blockers
    assert classifier.dir().exists() is (other_owner != 'none')
    assert core.dir().exists() and unused.dir().exists()
    assert blob_path(hashlib.sha256(b'unrelated').hexdigest()).exists()
    assert blob_path(hashlib.sha256(b'classifier').hexdigest()).exists() is (other_owner != 'none')


@pytest.mark.parametrize('field', ['seal', 'bundle'])
def test_a_lease_that_misspells_a_digest_keeps_what_it_names(models_home, monkeypatch, tmp_path, field):
    from daecore.inference.model.cache import release_runtime_bundle_family

    classifier = _bundle('classifier', _REV_A, b'classifier')
    monkeypatch.setattr('huggingface_hub.hf_hub_download', _download(b'classifier'))
    stage_managed_bundle(classifier, quiet=True)
    current = tmp_path / 'runtime'
    current.mkdir()
    lease = record_runtime_lease((classifier,), runtime_path=current)
    payload = json.loads(lease.read_bytes())
    seal = payload.pop('self_sha256')
    if field == 'bundle':
        payload['bundles'][0]['manifest_sha256'] = payload['bundles'][0]['manifest_sha256'].upper()
        seal = hashlib.sha256(json.dumps(
            payload, ensure_ascii=False, sort_keys=True, separators=(',', ':'),
        ).encode()).hexdigest()
    else:
        seal = seal.upper()
    lease.write_text(json.dumps({**payload, 'self_sha256': seal}), encoding='utf-8')
    protect_runtimes(monkeypatch, current)
    assert not release_runtime_bundle_family('classifier')
    report = collect_model_cache(runtime_targets=lease_runtime_targets, grace_seconds=0,
                                 only_bundles=frozenset({'classifier'}))
    assert report.blockers
    assert classifier.dir().exists()


def test_classifier_removal_cannot_release_an_invalid_runtime_lease(models_home, monkeypatch, tmp_path):
    from daecore.inference.model.cache import release_runtime_bundle_family

    classifier = _bundle('classifier', _REV_A, b'classifier')
    monkeypatch.setattr('huggingface_hub.hf_hub_download', _download(b'classifier'))
    stage_managed_bundle(classifier, quiet=True)
    current = tmp_path / 'runtime'
    current.mkdir()
    lease = record_runtime_lease((classifier,), runtime_path=current)
    lease.write_bytes(b'broken ownership proof')
    protect_runtimes(monkeypatch, current)
    assert not release_runtime_bundle_family('classifier')
    report = collect_model_cache(runtime_targets=lease_runtime_targets, grace_seconds=0,
                                 only_bundles=frozenset({'classifier'}))
    assert report.blockers
    assert classifier.dir().exists()
    assert lease.read_bytes() == b'broken ownership proof'
