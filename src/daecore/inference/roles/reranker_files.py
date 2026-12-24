"""The reranker's files on this device: its tokenizer, which passage sizes are measured with, and its whole bundle."""
from __future__ import annotations

import threading
from pathlib import Path

from daecore.filesystem_walk import physical_path
from daecore.inference.model.assets import (
    ArtifactFile,
    ModelAssetsReadOnly,
    artifact_path,
    artifact_verified,
    read_only_model_opens,
    verified_artifact_stamp,
)
from daecore.inference.model.stage_lock import bundle_staging_dir, model_stage_lock
from daecore.inference.model.staging import (
    _quiet_hub_noise,
    quiet_hub_progress,
    stage_managed_bundle,
)
from daecore.inference.roles.reranker_bundle import RERANK_BUNDLE_SPECS, RerankBundleSpec
from daecore.inference.sequence_budget import (
    content_tokenizer_fingerprint,
    tokenizer_identity_fingerprints,
    tokenizer_post_processor_fingerprint,
)
from daecore.operation_files import replace_file

# Passage sizes ask for the tokenizer often, and fingerprinting a multi-MB JSON each time is avoidable. The file
# identity guards only this process's memory of it: a fresh process always fingerprints once.
_VERIFIED: dict[str, tuple[tuple[object, ...], bool]] = {}
_VERIFIED_LOCK = threading.Lock()
_VERIFIED_CAP = 16


def _tokenizer_artifact(spec: RerankBundleSpec) -> ArtifactFile | None:
    return next((item for item in spec.artifacts if item.local_path == "tokenizer.json"), None)


def _has_registered_identity(path: Path, spec: RerankBundleSpec) -> bool:
    return tokenizer_identity_fingerprints(path) == (spec.content_tokenizer_sha256, spec.pair_template_sha256)


def _tokenizer_verified(dest: Path, spec: RerankBundleSpec) -> bool:
    """Verify the tokenizer's registered bytes and what it does, without requiring the ONNX graph."""
    artifact = _tokenizer_artifact(spec)
    path = dest / "tokenizer.json"
    if artifact is None:
        return False
    try:
        stat = path.stat()
    except OSError:
        return False
    stamp = (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns,
             spec.content_tokenizer_sha256, spec.pair_template_sha256)
    key = str(path.resolve())
    with _VERIFIED_LOCK:
        known = _VERIFIED.get(key)
    if known is not None and known[0] == stamp:
        return known[1]
    try:
        valid = artifact_verified(dest, artifact) and _has_registered_identity(path, spec)
    except (OSError, TypeError, ValueError):
        valid = False
    with _VERIFIED_LOCK:
        if len(_VERIFIED) >= _VERIFIED_CAP:
            _VERIFIED.clear()
        _VERIFIED[key] = (stamp, valid)
    return valid


def resolve_staged_reranker_tokenizer(model_id: str) -> Path | None:
    """Return a verified registered tokenizer already present on this host. Nothing is downloaded.

    Every realization shares the same tokenizer bytes, so none has to be selected."""
    spec = RERANK_BUNDLE_SPECS.get(model_id)
    if spec is None:
        return None
    dest = spec.managed_bundle().dir()
    return dest / "tokenizer.json" if _tokenizer_verified(dest, spec) else None


def stage_reranker(model_id: str) -> Path:
    """Download and verify a registered reranker's whole bundle, every realization included, without loading it."""
    spec = RERANK_BUNDLE_SPECS.get(model_id)
    if spec is None:
        raise ValueError(f"reranker model {model_id!r} is not registered by this Daecore release")
    return stage_rerank_bundle(spec)


def stage_reranker_tokenizer(model_id: str) -> Path | None:
    """Stage only the registered tokenizer, which passage sizes need. It goes into the bundle's folder, so a later
    stage of the whole bundle finds it there."""
    spec = RERANK_BUNDLE_SPECS.get(model_id)
    artifact = _tokenizer_artifact(spec) if spec is not None else None
    if artifact is None:
        return None
    existing = resolve_staged_reranker_tokenizer(model_id)
    if existing is not None:
        return existing
    dest = spec.managed_bundle().dir()
    if read_only_model_opens():
        raise ModelAssetsReadOnly(f"reranker tokenizer is missing or invalid in read-only model home: {dest}")
    with model_stage_lock(dest):
        existing = resolve_staged_reranker_tokenizer(model_id)
        if existing is None:
            _fetch_tokenizer(model_id, spec, artifact)
            existing = resolve_staged_reranker_tokenizer(model_id)
        # The staging folder stays. It is shared with the stage of the whole bundle and may hold a complete graph
        # that was downloaded just before an interruption; that stage removes it once it has published.
        if existing is None:
            raise RuntimeError(f"staging reranker {model_id}: tokenizer verification failed")
        return existing


def _fetch_tokenizer(model_id: str, spec: RerankBundleSpec, artifact: ArtifactFile) -> None:
    try:
        from huggingface_hub import hf_hub_download
    except ImportError as exc:  # pragma: no cover - a base dependency
        raise RuntimeError("huggingface_hub is required to stage the reranker tokenizer") from exc
    # Telemetry/symlink noise off, progress silence SCOPED: a quiet stage must not plant the sticky progress
    # opt-out the interactive policy reads as operator intent (see `quiet_hub_download`).
    _quiet_hub_noise()
    dest = spec.managed_bundle().dir()
    staging = bundle_staging_dir(dest)
    for folder in (dest, staging):
        folder.mkdir(parents=True, exist_ok=True)
    with quiet_hub_progress():
        fetched = Path(hf_hub_download(spec.hf_repo, artifact.source_path, revision=spec.revision,
                                       local_dir=str(physical_path(staging))))
    try:
        if verified_artifact_stamp(fetched, artifact) is None:
            raise RuntimeError(f"staging reranker {model_id}: tokenizer bytes do not match "
                               "the registered source identity")
        if not _has_registered_identity(fetched, spec):
            raise RuntimeError(f"staging reranker {model_id}: tokenizer identity mismatch")
    except Exception:
        fetched.unlink(missing_ok=True)
        raise
    target = artifact_path(dest, artifact.local_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    # Retried: a concurrent verification reader holding the published file open makes a bare os.replace fail with
    # PermissionError on Windows.
    replace_file(fetched, target)


def _verify_tokenizer_identity(spec: RerankBundleSpec, dest: Path) -> None:
    """Registered tokenizer fingerprints, checked after byte verification."""
    path = dest / "tokenizer.json"
    if spec.content_tokenizer_sha256 is not None and content_tokenizer_fingerprint(path) != spec.content_tokenizer_sha256:
        raise RuntimeError(f"staging reranker {spec.bundle_id}: content tokenizer "
                           "does not match the registered profile")
    if spec.pair_template_sha256 is not None and tokenizer_post_processor_fingerprint(path) != spec.pair_template_sha256:
        raise RuntimeError(f"staging reranker {spec.bundle_id}: pair template "
                           "does not match the registered profile")


def stage_rerank_bundle(spec: RerankBundleSpec, *, wait: bool = True) -> Path:
    """Deliver the model's registered files through the shared stage.

    It stays quiet even on an attached terminal: the reranker stages on serving paths whose progress rendering the
    caller owns."""
    return stage_managed_bundle(
        spec.managed_bundle(),
        wait=wait,
        quiet=True,
        verify_extra=lambda dest: _verify_tokenizer_identity(spec, dest),
        label=f"reranker {spec.bundle_id}",
    )


__all__ = ["resolve_staged_reranker_tokenizer", "stage_rerank_bundle", "stage_reranker", "stage_reranker_tokenizer"]
