"""What the model files of a release are, and whether the bytes on disk are those files.

A managed bundle is a named set of files at one immutable Hugging Face revision, each with its exact size and
digest. Its folder is addressed by revision AND manifest identity (``<models>/managed/<bundle>/<rev12>-<manifest12>/``),
so a new revision stages beside the previous one, two runtimes may pin different revisions, reranker realizations
with different graphs cannot overwrite each other, and rollback can serve an older retained bundle offline.

``bundle_state`` answers whether a bundle on disk is ready, ``stage_lock`` keeps one stage of a bundle at a time and
``staging`` delivers it. Staging puts verified bytes on disk; only the daemon loads models into memory.
"""
from __future__ import annotations

import hashlib
import json
import string
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

from daecore import envconf
from daecore.digests import is_sha256
from daecore.file_hash import sha256_file
from daecore.inference.model._file_identity import FileStamp, file_stamp
from daecore.paths import models_home


def _relative_artifact_path(value: str) -> str:
    parsed = PurePosixPath(value) if isinstance(value, str) and value else None
    if parsed is None or parsed.is_absolute() or ".." in parsed.parts or any(char in value for char in "\\:"):
        raise ValueError("model artifacts require a relative model artifact path")
    return parsed.as_posix()


@dataclass(frozen=True, slots=True)
class ArtifactFile:
    """One registered file: where the pinned revision serves it, where the bundle keeps it, and its exact bytes."""

    source_path: str
    local_path: str
    source_sha256: str
    download_bytes: int

    def __post_init__(self) -> None:
        object.__setattr__(self, "source_path", _relative_artifact_path(self.source_path))
        object.__setattr__(self, "local_path", _relative_artifact_path(self.local_path))
        if not is_sha256(self.source_sha256):
            raise ValueError("model artifact sha256 must contain 64 hexadecimal characters")
        if type(self.download_bytes) is not int or self.download_bytes <= 0:
            raise ValueError("model artifact download_bytes must be a positive integer")

    @property
    def local_sha256(self) -> str:
        return self.source_sha256

    @property
    def local_bytes(self) -> int:
        return self.download_bytes

    def identity(self) -> dict[str, object]:
        # A manifest once told downloaded bytes from bytes Daecore rewrote. Its digest names the bundle's
        # folder on every device, so both pairs of keys stay.
        return {
            "source_path": self.source_path,
            "local_path": self.local_path,
            "source_sha256": self.source_sha256,
            "download_bytes": self.download_bytes,
            "installed_sha256": self.local_sha256,
            "installed_bytes": self.local_bytes,
        }


def _validated_artifacts(files: Iterable[ArtifactFile]) -> tuple[ArtifactFile, ...]:
    material = tuple(files)
    local_paths = [item.local_path for item in material]
    source_paths = [item.source_path for item in material]
    if len(local_paths) != len(set(local_paths)):
        raise ValueError("model artifact manifest contains duplicate local paths")
    if len(source_paths) != len(set(source_paths)):
        raise ValueError("model artifact manifest contains duplicate source paths")
    return material


def artifact_manifest_identity(files: Iterable[ArtifactFile]) -> dict[str, object]:
    material = _validated_artifacts(files)
    rows = [item.identity() for item in sorted(material, key=lambda item: item.local_path)]
    payload: dict[str, object] = {
        "schema": "daecore.model-artifact-manifest.v1",
        "files": rows,
    }
    encoded = json.dumps(
        payload,
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")
    return {**payload, "sha256": hashlib.sha256(encoded).hexdigest()}


def expected_download_bytes(files: Iterable[ArtifactFile]) -> int:
    return sum(item.download_bytes for item in _validated_artifacts(files))


def expected_installed_bytes(files: Iterable[ArtifactFile]) -> int:
    return sum(item.local_bytes for item in _validated_artifacts(files))


def artifact_path(root: Path, relative: str) -> Path:
    parsed = PurePosixPath(_relative_artifact_path(relative))
    return Path(root).joinpath(*parsed.parts)


def verified_artifact_stamp(path: Path, item: ArtifactFile) -> FileStamp | None:
    """Hash one stable file and return the exact identity that was proved to hold ``item``'s bytes.

    A size/hash pass followed by a separate stat can accidentally carry the
    proof onto bytes replaced in the gap.  Sampling the full identity before
    and after the stream closes that race for every cooperative writer and
    for ordinary filesystem replacement.  A changing file is simply not
    verified and will be retried through the normal staging path.
    """

    before = file_stamp(path)
    if before is None or before[2] != item.local_bytes:
        return None
    try:
        digest = sha256_file(path)
    except OSError:
        return None
    after = file_stamp(path)
    return after if after == before and digest == item.local_sha256 else None


def proofs_unchanged(root: Path, artifacts: Iterable[ArtifactFile], proofs: dict[str, FileStamp]) -> bool:
    """Whether every file still has the identity its proof was taken from."""
    material = _validated_artifacts(artifacts)
    if set(proofs) != {item.local_path for item in material}:
        return False
    return all(
        proofs[item.local_path] == file_stamp(artifact_path(root, item.local_path))
        and proofs[item.local_path][2] == item.local_bytes
        for item in material
    )


def artifact_verified(root: Path, item: ArtifactFile) -> bool:
    """Exact per-file verification: registered byte count AND streamed digest."""
    return verified_artifact_stamp(artifact_path(root, item.local_path), item) is not None


def verify_artifacts(root: Path, files: Iterable[ArtifactFile]) -> bool:
    """Verify every required artifact against its exact registered bytes.

    File timestamps are intentionally not accepted as a verification cache.
    On Windows a same-sized rewrite can retain the same observable timestamp,
    which would let changed model bytes inherit an earlier successful result.
    """

    material = _validated_artifacts(files)
    if not material:
        return False
    return all(artifact_verified(root, item) for item in material)


def missing_and_corrupt(
    root: Path, files: Iterable[ArtifactFile]
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Exact evidence for status reporting: absent files vs wrong bytes."""
    missing: list[str] = []
    corrupt: list[str] = []
    for item in _validated_artifacts(files):
        path = artifact_path(root, item.local_path)
        if not path.is_file():
            missing.append(item.local_path)
        elif not artifact_verified(root, item):
            corrupt.append(item.local_path)
    return tuple(missing), tuple(corrupt)


BUNDLE_SENTINEL = ".daecore-bundle.json"
BUNDLE_SENTINEL_SCHEMA = "daecore.model-bundle.v2"


def _is_plain_text(value: object) -> bool:
    return isinstance(value, str) and value != "" and value == value.strip() and "\x00" not in value


def _names_one_directory(value: object) -> bool:
    return _is_plain_text(value) and value not in {".", ".."} and not any(char in value for char in "/\\:")


@dataclass(frozen=True, slots=True)
class ManagedBundle:
    """One managed bundle: a named artifact set at an immutable revision.

    A reranker realization that selects a different graph is a different
    ``ManagedBundle`` (same ``bundle`` name, different manifest), so its
    directory is distinct by construction and realizations coexist on disk.
    """

    bundle: str
    hf_repo: str
    revision: str
    artifacts: tuple[ArtifactFile, ...]

    def __post_init__(self) -> None:
        if not _names_one_directory(self.bundle):
            raise ValueError("managed bundle name must be a bare directory name")
        if not _is_plain_text(self.hf_repo):
            raise ValueError("managed bundle requires a Hugging Face repository id")
        if not isinstance(self.revision, str) or len(self.revision) != 40 or not set(self.revision) <= set(string.hexdigits):
            raise ValueError("managed bundle revision must be a full commit hash")
        object.__setattr__(self, "artifacts", _validated_artifacts(self.artifacts))
        if not self.artifacts:
            raise ValueError("managed bundle requires a non-empty artifact manifest")

    @property
    def manifest_sha256(self) -> str:
        return str(artifact_manifest_identity(self.artifacts)["sha256"])

    def dir(self) -> Path:
        # Materialization changes storage ownership, not model bytes or their
        # measured calibration identity. Keep older hardlinked bundles intact.
        return (
            managed_bundle_root()
            / self.bundle
            / f"{self.revision[:12]}-{self.manifest_sha256[:12]}-private"
        )

    def sentinel_payload(self) -> dict[str, object]:
        return {
            "schema": BUNDLE_SENTINEL_SCHEMA,
            "bundle": self.bundle,
            "hf_repo": self.hf_repo,
            "revision": self.revision,
            "manifest_sha256": self.manifest_sha256,
            # The collector must be able to prove which immutable blobs a
            # retained runtime bundle references without importing that
            # runtime's Python package.  This is the installed identity (the
            # bytes actually served), not merely the upstream download.
            "artifacts": [
                {
                    "path": item.local_path,
                    "sha256": item.local_sha256,
                    "bytes": item.local_bytes,
                }
                for item in sorted(self.artifacts, key=lambda row: row.local_path)
            ],
        }


def managed_bundle_root() -> Path:
    return models_home() / "managed"


class ModelAssetsReadOnly(RuntimeError):
    """A staging path was reached while model assets are read-only.

    Raised instead of downloading. The daemon session arms process-level
    enforcement at boot: session startup may open verified installed bundles
    but never downloads, stages, or repairs them — preparation belongs to
    setup and update.
    """


_process_read_only_model_opens = False


def enforce_read_only_model_opens() -> None:
    """Forbid serving-time preparation without disabling admitted maintenance."""
    global _process_read_only_model_opens
    _process_read_only_model_opens = True


def reset_read_only_model_opens_for_tests() -> None:
    """Disarm the process-wide flag. Test isolation only: an in-process test
    that drives the daemon boot path must not poison staging for every later
    test in the same worker."""
    global _process_read_only_model_opens
    _process_read_only_model_opens = False


def read_only_model_home() -> bool:
    """The explicit home policy also prevents automatic artifact retirement."""
    return bool(envconf.get("DAECORE_MODELS_READ_ONLY"))


def read_only_model_opens() -> bool:
    """Serving can verify prepared bytes, but only setup/update can prepare."""
    return _process_read_only_model_opens or read_only_model_home()


__all__ = [
    "BUNDLE_SENTINEL",
    "BUNDLE_SENTINEL_SCHEMA",
    "ArtifactFile",
    "ManagedBundle",
    "ModelAssetsReadOnly",
    "artifact_manifest_identity",
    "artifact_path",
    "artifact_verified",
    "enforce_read_only_model_opens",
    "expected_download_bytes",
    "expected_installed_bytes",
    "managed_bundle_root",
    "missing_and_corrupt",
    "proofs_unchanged",
    "read_only_model_home",
    "read_only_model_opens",
    "verified_artifact_stamp",
    "verify_artifacts",
]
