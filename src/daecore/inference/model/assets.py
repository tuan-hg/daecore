"""Shared managed-artifact authority for the three model roles.

One layer owns how a managed model bundle is located, delivered, verified,
and reported: immutable Hugging Face revisions, a complete per-file artifact
manifest with exact byte counts and digests, resumable staging through a
stable sibling directory, atomic per-file publication, cross-process
locking, and a sentinel written only after the whole manifest verifies.

Bundle directories are addressed by revision AND manifest identity
(``<models>/managed/<bundle>/<rev12>-<manifest12>/``), so a new revision
stages beside the previous one, two runtimes may pin different revisions,
provider-specific reranker realizations with different graphs cannot
overwrite each other, and rollback can serve an older retained bundle
offline. Nothing here prunes another bundle's directory.

The distinction this module never blurs: staging puts verified bytes on
disk; only the daemon loads models into memory. No function here claims a
model is resident anywhere.
"""
from __future__ import annotations

import contextlib
import hashlib
import importlib
import json
import logging
import os
import shutil
import sys
import threading
import time
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import IO

from daecore import envconf
from daecore._atomic_file import atomic_write_bytes
from daecore._exclusive_lock import (
    LockHeldError,
    acquire_exclusive,
    exclusive_lock_held,
)
from daecore.digests import is_sha256
from daecore.file_hash import sha256_file
from daecore.filesystem_walk import physical_path
from daecore.inference.model._file_identity import FileStamp
from daecore.inference.model._file_identity import file_stamp as _artifact_stamp
from daecore.operation_files import replace_file
from daecore.paths import models_home


def _relative_artifact_path(value: str) -> str:
    if not isinstance(value, str) or not value or "\\" in value or ":" in value:
        raise ValueError("model artifacts require a relative model artifact path")
    parsed = PurePosixPath(value)
    if parsed.is_absolute() or any(part in {"", ".", ".."} for part in parsed.parts):
        raise ValueError("model artifacts require a relative model artifact path")
    return parsed.as_posix()


def _sha256_value(value: str) -> str:
    if not is_sha256(value):
        raise ValueError("model artifact sha256 must contain 64 hexadecimal characters")
    return value


def _positive_bytes(value: object, field: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"model artifact {field} must be a positive integer")
    return value


@dataclass(frozen=True, slots=True)
class ArtifactFile:
    """One registered file: its remote identity and the exact bytes kept locally.

    ``source_sha256``/``download_bytes`` describe the immutable file the pinned
    revision serves. ``installed_sha256``/``installed_bytes`` are set ONLY when
    Daecore transforms the file before serving it; both identities are then
    real and both are verified — the source identity against the download, the
    installed identity against the published bundle. An untransformed file has
    one identity and leaves the installed fields ``None``.
    """

    source_path: str
    local_path: str
    source_sha256: str
    download_bytes: int
    installed_sha256: str | None = None
    installed_bytes: int | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "source_path", _relative_artifact_path(self.source_path))
        object.__setattr__(self, "local_path", _relative_artifact_path(self.local_path))
        object.__setattr__(self, "source_sha256", _sha256_value(self.source_sha256))
        _positive_bytes(self.download_bytes, "download_bytes")
        if (self.installed_sha256 is None) != (self.installed_bytes is None):
            raise ValueError(
                "a transformed model artifact must record installed_sha256 and "
                "installed_bytes together"
            )
        if self.installed_sha256 is not None:
            object.__setattr__(
                self, "installed_sha256", _sha256_value(self.installed_sha256)
            )
            _positive_bytes(self.installed_bytes, "installed_bytes")

    @property
    def local_sha256(self) -> str:
        return self.installed_sha256 or self.source_sha256

    @property
    def local_bytes(self) -> int:
        return self.installed_bytes or self.download_bytes

    def identity(self) -> dict[str, object]:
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


def _verified_artifact_stamp(
    path: Path,
    *,
    expected_bytes: int,
    expected_sha256: str,
) -> FileStamp | None:
    """Hash one stable file and return the exact identity that was proved.

    A size/hash pass followed by a separate stat can accidentally carry the
    proof onto bytes replaced in the gap.  Sampling the full identity before
    and after the stream closes that race for every cooperative writer and
    for ordinary filesystem replacement.  A changing file is simply not
    verified and will be retried through the normal staging path.
    """

    before = _artifact_stamp(path)
    if before is None or before[2] != expected_bytes:
        return None
    try:
        digest = sha256_file(path)
    except OSError:
        return None
    after = _artifact_stamp(path)
    if after != before or digest != expected_sha256:
        return None
    return after


def _proofs_unchanged(
    root: Path,
    artifacts: Iterable[ArtifactFile],
    proofs: dict[str, FileStamp],
) -> bool:
    material = _validated_artifacts(artifacts)
    if set(proofs) != {item.local_path for item in material}:
        return False
    return all(
        proofs[item.local_path] == _artifact_stamp(artifact_path(root, item.local_path))
        and proofs[item.local_path][2] == item.local_bytes
        for item in material
    )


def artifact_verified(root: Path, item: ArtifactFile) -> bool:
    """Exact per-file verification: registered byte count AND streamed digest."""
    return _verified_artifact_stamp(
        artifact_path(root, item.local_path),
        expected_bytes=item.local_bytes,
        expected_sha256=item.local_sha256,
    ) is not None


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


# === Managed bundle identity and layout ===

BUNDLE_SENTINEL = ".daecore-bundle.json"
BUNDLE_SENTINEL_SCHEMA = "daecore.model-bundle.v2"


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
        if (
            not isinstance(self.bundle, str)
            or not self.bundle
            or self.bundle != self.bundle.strip()
            or self.bundle in {'.', '..'}
            or any(value in self.bundle for value in ('/', '\\', ':', '\x00'))
        ):
            raise ValueError("managed bundle name must be a bare directory name")
        if (
            not isinstance(self.hf_repo, str)
            or not self.hf_repo
            or self.hf_repo != self.hf_repo.strip()
            or '\x00' in self.hf_repo
        ):
            raise ValueError("managed bundle requires a Hugging Face repository id")
        if not isinstance(self.revision, str) or len(self.revision) != 40:
            raise ValueError("managed bundle revision must be a full commit hash")
        try:
            int(self.revision, 16)
        except ValueError as exc:
            raise ValueError(
                "managed bundle revision must be a full commit hash"
            ) from exc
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


def write_bundle_sentinel(bundle: ManagedBundle) -> None:
    """Publish the sentinel atomically — a torn sentinel would make a fully
    verified bundle read as incomplete with zero broken files to name."""
    payload = json.dumps(
        bundle.sentinel_payload(),
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")
    if not atomic_write_bytes(bundle.dir() / BUNDLE_SENTINEL, payload):
        raise RuntimeError(
            f"could not publish the bundle sentinel for {bundle.bundle}: "
            f"{bundle.dir() / BUNDLE_SENTINEL}"
        )


_SENTINEL_CURRENT = "current"
_SENTINEL_ABSENT = "absent"
_SENTINEL_INVALID = "invalid"


def _sentinel_state(bundle: ManagedBundle) -> str:
    """Classify the one current bundle sentinel used by every runtime path."""

    sentinel = bundle.dir() / BUNDLE_SENTINEL
    try:
        recorded = json.loads(sentinel.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return _SENTINEL_ABSENT
    except (OSError, ValueError):
        return _SENTINEL_INVALID
    if recorded == bundle.sentinel_payload():
        return _SENTINEL_CURRENT
    return _SENTINEL_INVALID


# Verified caches, both keyed on the stable file-identity stamp (dev/ino/size/
# mtime_ns per file plus the manifest identity). The in-process memo
# spares a long-lived process from re-streaming digests every probe; the
# persisted stamp beside the sentinel spares a FRESH process the same ~600 MB
# stream when nothing about the files changed since a full hash last passed.
# Both are caches keyed on identity, never verification claims: any metadata
# drift forces the full re-hash, and surfaces that must re-prove bytes (the
# status authority, the staging engine's ready checks) hash for themselves.
_VERIFIED_MEMO: dict[str, tuple[object, ...]] = {}
_VERIFIED_MEMO_LOCK = threading.Lock()
_VERIFIED_MEMO_CAP = 16
_VERIFIED_STAMP = ".daecore-verified.json"


def _bundle_stamp(bundle: ManagedBundle) -> tuple[object, ...] | None:
    root = bundle.dir()
    rows: list[tuple[object, ...]] = [("manifest", bundle.manifest_sha256)]
    try:
        for name in (BUNDLE_SENTINEL, *(item.local_path for item in bundle.artifacts)):
            stamp = _artifact_stamp(artifact_path(root, name))
            if stamp is None:
                return None
            rows.append((name, *stamp))
    except OSError:
        return None
    return tuple(rows)


def _memo_verified(bundle: ManagedBundle, stamp: tuple[object, ...] | None) -> None:
    """Record a bundle as verified under ``stamp``.

    Callers MUST pass the exact stamp they revalidated after hashing — taking
    a fresh stamp here would memoize whatever bytes landed between the
    revalidation and this call, so a file replaced in that window would be
    remembered as verified without ever being hashed. ``None`` (no coherent
    identity could be read) records nothing."""
    if stamp is None:
        return
    with _VERIFIED_MEMO_LOCK:
        if len(_VERIFIED_MEMO) >= _VERIFIED_MEMO_CAP:
            _VERIFIED_MEMO.clear()
        _VERIFIED_MEMO[str(bundle.dir())] = stamp


def _stamp_payload(stamp: tuple[object, ...]) -> bytes:
    return json.dumps(
        {
            "schema": "daecore.model-bundle-verified.v2",
            "stamp": [list(row) for row in stamp],
        },
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")


def _persist_verified_stamp(bundle: ManagedBundle, stamp: tuple[object, ...]) -> None:
    """Best-effort: losing the write only costs the next process one re-hash."""
    if read_only_model_opens():
        return
    with contextlib.suppress(OSError):
        atomic_write_bytes(bundle.dir() / _VERIFIED_STAMP, _stamp_payload(stamp))


def _persisted_stamp_matches(
    bundle: ManagedBundle, stamp: tuple[object, ...]
) -> bool:
    try:
        recorded = (bundle.dir() / _VERIFIED_STAMP).read_bytes()
    except OSError:
        return False
    return recorded == _stamp_payload(stamp)


def _memo_hit(bundle: ManagedBundle, stamp: tuple[object, ...] | None) -> bool:
    """True when THIS process hashed the bundle under exactly ``stamp``."""
    if stamp is None:
        return False
    with _VERIFIED_MEMO_LOCK:
        return _VERIFIED_MEMO.get(str(bundle.dir())) == stamp


def _verify_bundle_now(
    bundle: ManagedBundle, stamp: tuple[object, ...] | None
) -> bool:
    """Full exact verification; a pass records ``stamp`` in both caches."""
    if _sentinel_state(bundle) != _SENTINEL_CURRENT:
        return False
    if not verify_artifacts(bundle.dir(), bundle.artifacts):
        return False
    if stamp is None or _bundle_stamp(bundle) != stamp:
        # The files changed (or never had a coherent identity) while hashing:
        # nothing cacheable was proven, and readiness cannot be claimed for
        # bytes that are not the ones just verified.
        return False
    _memo_verified(bundle, stamp)
    _persist_verified_stamp(bundle, stamp)
    return True


def _bundle_hash_verified(bundle: ManagedBundle) -> bool:
    """Exact evidence only: a hash THIS process streamed (memoized) or a fresh
    one. Never consults the persisted stamp — the engine's under-lock double
    check uses this to decide what to fetch after the stamp-aware fast path
    declined, so it must re-prove the bytes rather than trust a prior
    process's record."""
    if _sentinel_state(bundle) != _SENTINEL_CURRENT:
        return False
    stamp = _bundle_stamp(bundle)
    return _memo_hit(bundle, stamp) or _verify_bundle_now(bundle, stamp)


def bundle_quick_state(bundle: ManagedBundle) -> str:
    """Stat-bounded bundle classification that NEVER hashes an artifact.

    The probe for surfaces that must stay quick (the one-shot status
    summary). The publication sentinel dominates: it is written only after a
    stage fully verified its bytes, and staging builds beside the published
    bundle, so a current sentinel means servable bytes are published no
    matter what else is in flight. ``ready`` when the sentinel is current and
    a prior full hash's persisted stamp (or this process's memo) still
    vouches for the exact file identities; ``unverified`` when the sentinel
    is current but no cheap evidence re-vouches for today's bytes — for
    example a read-only model home whose stamp can never be written, or a
    bundle published by a runtime predating the stamp. ``unverified`` is not
    "broken": the bundle was verified at publication, and the deeper owners
    (Doctor's model checks, preparation, the load paths) establish the exact
    byte evidence. Without a current sentinel nothing servable was ever
    published here: ``staging`` while a stage is in progress, ``missing``
    otherwise.
    """
    if _sentinel_state(bundle) != _SENTINEL_CURRENT:
        if model_stage_in_progress(bundle.dir()):
            return "staging"
        return "missing"
    stamp = _bundle_stamp(bundle)
    if stamp is not None and (
        _memo_hit(bundle, stamp) or _persisted_stamp_matches(bundle, stamp)
    ):
        return "ready"
    return "unverified"


def bundle_ready(bundle: ManagedBundle) -> bool:
    """True when the bundle's sentinel and every registered byte verify.

    The serving-path readiness gate: short-lived processes resolve models
    through this on every invocation, so an unchanged bundle answers from the
    persisted file-identity stamp (written after a prior full hash) instead
    of re-streaming hundreds of megabytes per process. Any metadata drift —
    size, mtime, inode — forces the full re-hash; only a rewrite that leaves
    every stat field intact slips past (bit rot, or a deliberately
    timestamp-preserving replacement inside a home that is trusted ground
    anyway), and the functional probes and load paths own that residue. The
    stamp-trusted answer is never
    promoted into the in-process memo: the memo is exact evidence for the
    status authority and the staging engine, which must not inherit another
    process's record.
    """
    stamp = _bundle_stamp(bundle)
    if _memo_hit(bundle, stamp):
        return True
    if stamp is not None and _persisted_stamp_matches(bundle, stamp):
        return True
    return _verify_bundle_now(bundle, stamp)


@dataclass(frozen=True, slots=True)
class BundleStatus:
    """Read-only evidence about one managed bundle's on-disk state."""

    # `unstable` means the files changed while exact verification was reading
    # them. It is deliberately distinct from `corrupt`: no stable wrong-byte
    # claim was established.
    state: str  # verified | staging | unstable | incomplete | corrupt | missing
    missing: tuple[str, ...]
    corrupt: tuple[str, ...]

    @property
    def verified(self) -> bool:
        return self.state == "verified"


def managed_bundle_status(
    bundle: ManagedBundle, *, trust_persisted_stamp: bool = False,
) -> BundleStatus:
    """Exact offline status; downloads nothing.

    The first probe per process hashes every present artifact; later probes
    reuse the in-process verified memo behind the exact file-identity stamp —
    the same evidence discipline as :func:`bundle_ready`, so a monitoring
    caller does not re-stream gigabytes on every cycle. Any file change
    invalidates the stamp and forces a full re-hash.

    ``trust_persisted_stamp`` accepts a prior process's persisted
    verification stamp exactly the way the serving gate (:func:`bundle_ready`)
    does — the preparation PLAN reads through this so disclosing owed
    transfers on a healthy install does not re-stream every bundle before a
    single byte moves. Like the serving gate, a stamp-trusted answer is
    never promoted into the in-process memo; the default keeps Doctor's
    evidence path hash-exact."""
    root = bundle.dir()
    before = _bundle_stamp(bundle)
    if _memo_hit(bundle, before):
        return BundleStatus("verified", (), ())
    if (
        trust_persisted_stamp
        and before is not None
        and _persisted_stamp_matches(bundle, before)
    ):
        return BundleStatus("verified", (), ())
    missing, corrupt = missing_and_corrupt(root, bundle.artifacts)
    if not missing and not corrupt and _sentinel_state(bundle) == _SENTINEL_CURRENT:
        after = _bundle_stamp(bundle)
        if before is not None and after == before:
            _memo_verified(bundle, before)
            return BundleStatus("verified", (), ())
        if model_stage_in_progress(root):
            return BundleStatus("staging", (), ())
        return BundleStatus("unstable", (), ())
    if model_stage_in_progress(root):
        return BundleStatus("staging", missing, corrupt)
    if corrupt:
        return BundleStatus("corrupt", missing, corrupt)
    if len(missing) == len(bundle.artifacts):
        return BundleStatus("missing", missing, corrupt)
    return BundleStatus("incomplete", missing, corrupt)


# === Cross-process staging lock ===

# A connection that cannot be opened is tried again this many times, this
# far apart, before the download counts as failed.
_FETCH_ATTEMPTS = 3
_FETCH_RETRY_SECONDS = 5.0


def _fetch_artifact(download, repo: str, source_path: str, **options) -> Path:
    """Download one file, trying again when the network drops for a moment.

    The hub library resumes a transfer that breaks part-way by itself. What
    it does not cover is a connection that cannot be opened at all, which it
    reports as a file it could find neither online nor on disk; that report
    is the only fault tried again here. Files already downloaded are kept, so
    each try continues from them.
    """
    from huggingface_hub.errors import LocalEntryNotFoundError

    for attempt in range(1, _FETCH_ATTEMPTS + 1):
        try:
            return Path(download(repo, source_path, **options))
        except LocalEntryNotFoundError:
            if attempt == _FETCH_ATTEMPTS:
                raise
            time.sleep(_FETCH_RETRY_SECONDS)
    raise AssertionError('unreachable')


class ModelStageBusy(RuntimeError):
    """Another process or thread is already staging the same bundle."""


_THREAD_LOCKS: dict[str, threading.Lock] = {}
_THREAD_LOCKS_GUARD = threading.Lock()


def _thread_lock(dest: Path) -> threading.Lock:
    key = str(Path(dest).resolve())
    with _THREAD_LOCKS_GUARD:
        return _THREAD_LOCKS.setdefault(key, threading.Lock())


def _stage_lock_path(dest: Path) -> Path:
    path = Path(dest)
    return path.with_name(path.name + ".stage.lock")


# A waiter parks behind a running stage, but never forever: on Windows a
# filesystem that refuses byte-range locks surfaces as permanent contention,
# and an unbounded 10 Hz spin would hang model preparation silently. The bound
# is generous because the legitimate wait is another process's full download.
_STAGE_WAIT_TIMEOUT = 4 * 3600.0
# `model_stage_in_progress` briefly holds the REAL lock (there is no test-only
# probe on either platform), so a non-waiting acquisition can lose to a probe
# that will release within microseconds. A few short retries separate that
# blip from a genuine stager, which holds the lock for a download's length.
_NOWAIT_ATTEMPTS = 3
_NOWAIT_RETRY_DELAY = 0.05


@contextlib.contextmanager
def model_stage_lock(dest: Path, *, wait: bool = True) -> Iterator[IO]:
    """Serialize one bundle stage across both threads and processes.

    ``wait=True`` queues behind a running stage up to ``_STAGE_WAIT_TIMEOUT``
    and then raises :class:`ModelStageBusy` naming the lock file, so a lock
    that can never be acquired (a stalled holder, a filesystem without
    byte-range locking) diagnoses itself instead of hanging. ``wait=False``
    refuses to queue: it retries only long enough to ride out a status
    probe's momentary hold, then raises :class:`ModelStageBusy`."""

    from daecore.inference.model.blob_store import pool_guard

    busy = f"model bundle is already being staged or its cache is being collected: {dest}"
    deadline = time.monotonic() + _STAGE_WAIT_TIMEOUT
    attempts = 0
    local = _thread_lock(dest)
    while True:
        if local.acquire(blocking=False):
            stack = contextlib.ExitStack()
            try:
                stack.enter_context(pool_guard(exclusive=False))
                handle = stack.enter_context(acquire_exclusive(
                    _stage_lock_path(dest), contention_message=busy,
                ))
            except LockHeldError:
                stack.close()
                local.release()
            except BaseException:
                # A non-contention fault (unwritable lock file, a filesystem
                # refusing byte-range locks) must release the thread lock on
                # the way out — leaking it would make every later probe read
                # "staging" and every waiter spin the full timeout, forever.
                stack.close()
                local.release()
                raise
            else:
                try:
                    with stack:
                        yield handle
                finally:
                    local.release()
                return
        attempts += 1
        if not wait:
            if attempts >= _NOWAIT_ATTEMPTS:
                raise ModelStageBusy(busy)
            time.sleep(_NOWAIT_RETRY_DELAY)
            continue
        if time.monotonic() >= deadline:
            raise ModelStageBusy(
                f"{busy} — the stage lock was not released within "
                f"{int(_STAGE_WAIT_TIMEOUT)}s (lock file: "
                f"{_stage_lock_path(dest)}); another stager may be stalled, "
                "or this filesystem may not support byte-range locks"
            )
        time.sleep(0.1)


def model_stage_in_progress(dest: Path) -> bool:
    """Return whether a thread or process holds this bundle's stage lock.

    A probe for read-only status surfaces: it creates nothing and writes
    nothing — a missing lock file simply means no stage is running. Without
    the staging sibling on disk there is nothing to be staging, so the probe
    answers from that alone; this matters because testing the OS lock means
    briefly HOLDING it, and a polled probe (the MCP staging report) would
    otherwise plant a blip per poll that a non-waiting stager must retry
    past (see ``model_stage_lock``). A stager creates the sibling only after
    taking the lock and re-proving what to fetch, so a probe can read "not
    staging" for the length of that under-lock re-verification — a snapshot
    miss on a state in motion, never a false positive. A configured read-only
    home also answers false: this runtime cannot own a stage, and an unwritable
    lock file must not read as a stage that runs forever."""

    if read_only_model_opens() or not bundle_staging_dir(dest).exists():
        return False
    local = _thread_lock(dest)
    if not local.acquire(blocking=False):
        return True
    try:
        return exclusive_lock_held(_stage_lock_path(dest))
    finally:
        local.release()


# === Staging scratch ===

def bundle_staging_dir(dest: Path) -> Path:
    """Stable sibling download directory retained after failure for resume.

    Stable — never pid-scoped — so a retry can reuse completed downloads.
    The hub owns whether unfinished transfers can resume. The cross-process
    stage lock keeps two stagers out of this directory simultaneously.
    """

    path = Path(dest)
    return path.with_name(path.name + ".staging")


def cleanup_bundle_staging(dest: Path) -> None:
    """Drop transfer scratch after the verified bundle is durable."""

    staging = physical_path(bundle_staging_dir(dest))
    if staging.exists():
        shutil.rmtree(staging, ignore_errors=True)


def bundle_staging_bytes(dest: Path) -> int:
    """Bytes currently sitting in the bundle's staging directory."""

    total = 0
    try:
        for root, _dirs, files in os.walk(physical_path(bundle_staging_dir(dest))):
            for name in files:
                with contextlib.suppress(OSError):
                    total += (Path(root) / name).stat().st_size
    except OSError:
        return total
    return total


# === Hub output posture ===
#
# True once a server boot path arms `suppress_staging_progress`. Module-level
# rather than an env probe so an in-process server and a CLI run in the same
# interpreter cannot be confused for one another.
_SERVER_CONTEXT = False


def suppress_staging_progress() -> None:
    """Mark this process as a server, so staging never draws progress.

    A server's stderr is an undrained pipe: a progress bar written to it fills
    the OS buffer and blocks the daemon's bind path, so a download there must
    stay silent no matter what the stream claims about itself."""
    global _SERVER_CONTEXT
    _SERVER_CONTEXT = True


def staging_progress_allowed() -> bool:
    """True when a staging download may draw hub progress on stderr."""
    if _SERVER_CONTEXT:
        return False
    try:
        return bool(sys.stderr.isatty())
    except Exception:  # noqa: BLE001 — a stream without isatty is non-interactive
        return False


def _quiet_hub_noise() -> None:
    """Silence hub telemetry + symlink chatter. ``setdefault`` keeps any
    explicit operator override; nothing reads either variable as intent, so
    both are safe to leave set for the process."""
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    logging.getLogger("huggingface_hub").setLevel(logging.ERROR)


def _hub_switch(name: str):
    """The hub's progress switch ``name``, or None for a hub version without it:
    the one absence quieting steps around. A hub that cannot be imported fails
    here with its own error. Swallowing it only postpones the failure to the
    download, where a half-imported module can raise something unrelated, such
    as a missing name inside asyncio, instead of the cause."""
    return getattr(importlib.import_module("huggingface_hub.utils"), name, None)


def quiet_hub_download() -> None:
    """Suppress huggingface_hub's stderr chatter (telemetry, symlink and
    unauthenticated-request warnings, and — outside an attached terminal —
    progress bars). Staging can run on a daemon thread whose stderr is an
    undrained pipe; unbounded chatter fills the OS buffer and blocks the bind
    path. setdefault preserves any explicit operator override.

    The progress branch is STICKY by design for interactive-policy stages
    (the embedder path): a present ``HF_HUB_DISABLE_PROGRESS_BARS`` reads as
    operator intent later. Quiet stages must not call this — they scope their
    silence through :func:`quiet_hub_progress` so nothing outlives them."""
    _quiet_hub_noise()
    if not staging_progress_allowed():
        os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
        disable = _hub_switch("disable_progress_bars")
        if disable is not None:
            disable()
        return
    if "HF_HUB_DISABLE_PROGRESS_BARS" in os.environ:
        return  # explicit operator opt-out outranks the terminal
    # The hub's progress switch is process-global and sticky: an earlier
    # non-interactive stage in this process would otherwise keep bars off
    # for the terminal-attached one that follows.
    enable = _hub_switch("enable_progress_bars")
    if enable is not None:
        enable()


@contextlib.contextmanager
def quiet_hub_progress():
    """Keep ONE staging download's hub progress quiet, and only that one.

    For stages that render their own progress (or none). Two properties matter
    more than the silence:

    - It leaves no ``HF_HUB_DISABLE_PROGRESS_BARS`` behind. That variable is
      read as *operator intent* — `quiet_hub_download` lets a present value
      outrank an attached terminal — so a stage that plants it permanently
      makes every later stage in the process look opted out.
    - It drives the hub's programmatic switch, not the environment. The hub
      binds ``HF_HUB_DISABLE_PROGRESS_BARS`` into a module constant at import,
      so writing it after import quiets nothing in this process.

    An explicitly set variable is honoured either way (``1`` already disables
    bars hub-side; ``0`` is an operator asking to see them) and so is a
    suppression already in force, which is left exactly as found."""
    revert = None
    if "HF_HUB_DISABLE_PROGRESS_BARS" not in os.environ:
        disabled, disable, enable = (_hub_switch(name) for name in (
            "are_progress_bars_disabled", "disable_progress_bars", "enable_progress_bars"))
        if None not in (disabled, disable, enable) and not disabled():
            disable()
            revert = enable
    try:
        yield
    finally:
        # Restored in `finally`: the checksum/completeness refusals raise out
        # of the download, and a suppression left behind there silences the
        # next stage exactly as a process-wide one would.
        if revert is not None:
            revert()


def _staging_output_guard():
    """Step an active CLI flow aside while the hub draws its progress bar.

    The bar is a third-party direct write to the same terminal: without this
    the flow repaints over it and leaves stale rows behind. Inert when
    progress is suppressed, and never a hard dependency — if the renderer
    cannot be reached there is no flow to suspend."""
    if not staging_progress_allowed():
        return contextlib.nullcontext()
    try:
        from daecore import live_output
        return live_output.suspended()
    except Exception:  # noqa: BLE001 — cosmetic guard, never fail staging
        return contextlib.nullcontext()


# === Staging engine ===

def stage_managed_bundle(
    bundle: ManagedBundle,
    *,
    wait: bool = True,
    transform: Callable[[ArtifactFile, Path], None] | None = None,
    verify_extra: Callable[[Path], None] | None = None,
    quiet: bool = False,
    label: str | None = None,
) -> Path:
    """Deliver, verify, and atomically publish one managed bundle.

    An already-verified artifact is never re-fetched. On failure the stable
    staging sibling is retained for retry from any process; the hub controls
    reuse of an unfinished transfer. The sentinel is written last, after the
    WHOLE manifest verifies, so a partial bundle can never present as ready.

    ``transform`` rewrites a downloaded file before publication and runs only
    for artifacts that register an installed identity (which is verified
    after it runs); untransformed artifacts publish their already-verified
    source bytes with no further proof owed. ``quiet``
    suppresses hub progress even on an attached terminal — for callers that
    render their own progress. ``wait=False`` refuses to queue behind another
    stager and raises :class:`ModelStageBusy` instead.
    """

    name = label or bundle.bundle
    dest = bundle.dir()
    # The stamp-aware serving gate: model construction runs through this on
    # every process (there is no separate serving path), so an unchanged
    # bundle must not re-stream its full digest per invocation. Anything the
    # stamp cannot vouch for falls into the locked path below, whose
    # double-check re-proves the bytes by hash before deciding what to fetch;
    # digest-exact evidence on demand stays with the status authority
    # (`inference.model_status`) that Doctor's model checks read.
    if _sentinel_state(bundle) == _SENTINEL_CURRENT and bundle_ready(bundle):
        # Current-format fast path, no lock and no cleanup side effect.
        return dest
    if read_only_model_opens():
        if bundle_ready(bundle):
            return dest
        raise ModelAssetsReadOnly(
            f"{name} bundle is missing or incomplete in read-only model home: {dest}"
        )
    with model_stage_lock(dest, wait=wait):
        if _bundle_hash_verified(bundle):  # double-checked under the lock
            cleanup_bundle_staging(dest)
            return dest
        hf_hub_download = None
        if quiet:
            # Scoped silence: the reranker/classifier stages must not plant
            # the sticky progress opt-out that the interactive policy reads
            # as operator intent (it would mute a later watched stage).
            _quiet_hub_noise()
            progress = quiet_hub_progress()
        else:
            quiet_hub_download()
            progress = _staging_output_guard()
        dest.mkdir(parents=True, exist_ok=True)
        staging = bundle_staging_dir(dest)
        staging.mkdir(parents=True, exist_ok=True)
        from daecore.inference.model.blob_store import (
            materialize_verified_blob,
            remember_verified_artifact,
        )

        # Every entry binds verified bytes to their identity after publication.
        # Final stamp checks avoid another whole-bundle read. Optional cache
        # adoption separately copies and verifies its own independent bytes.
        proofs: dict[str, FileStamp] = {}
        import warnings
        with progress, warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for item in bundle.artifacts:
                target = artifact_path(dest, item.local_path)
                stamp = _verified_artifact_stamp(
                    target,
                    expected_bytes=item.local_bytes,
                    expected_sha256=item.local_sha256,
                )
                if stamp is not None:
                    proofs[item.local_path] = stamp
                    # Preserve completed artifacts as independent retry input
                    # until the entire preparation has published successfully.
                    remember_verified_artifact(
                        target,
                        item.local_sha256,
                        item.local_bytes,
                        stamp,
                    )
                    continue
                if materialize_verified_blob(
                    item.local_sha256, item.local_bytes, target
                ):
                    stamp = _artifact_stamp(target)
                    if stamp is None:
                        raise RuntimeError(
                            f"staging {name}: shared artifact disappeared: "
                            f"{item.local_path}"
                        )
                    proofs[item.local_path] = stamp
                    continue
                if hf_hub_download is None:
                    try:
                        from huggingface_hub import hf_hub_download as _download
                    except ImportError as exc:  # pragma: no cover - base dependency
                        raise RuntimeError(
                            "huggingface_hub is required to stage managed model bundles"
                        ) from exc
                    hf_hub_download = _download
                fetched = _fetch_artifact(
                    hf_hub_download,
                    bundle.hf_repo,
                    item.source_path,
                    revision=bundle.revision,
                    # The hub adds names after its own length checks. Pass a
                    # Windows-safe root before any temporary child is derived.
                    local_dir=str(physical_path(staging)),
                )
                prepared = fetched
                published = False
                try:
                    if transform is not None and item.installed_sha256 is not None:
                        # Transform a COPY, never the hub-tracked download:
                        # the hub's local-dir metadata describes the pristine
                        # bytes and hands the file back without re-hashing, so
                        # an in-place rewrite interrupted before publication
                        # would resurface on the next run as a false
                        # source-identity failure. Artifacts without a
                        # registered installed identity are never transformed:
                        # their published bytes must equal the source identity,
                        # which is verified once from the final serving path.
                        # Skipping the transform also skips a redundant full
                        # re-hash of an unchanged file.
                        source_proof = _verified_artifact_stamp(
                            fetched,
                            expected_bytes=item.download_bytes,
                            expected_sha256=item.source_sha256,
                        )
                        if source_proof is None:
                            raise RuntimeError(
                                f"staging {name}: downloaded bytes do not match the "
                                f"registered source identity of {item.source_path}"
                            )
                        prepared = fetched.with_name(
                            fetched.name + ".daecore-prepared"
                        )
                        shutil.copyfile(fetched, prepared)
                        transform(item, prepared)
                    target.parent.mkdir(parents=True, exist_ok=True)
                    # Publish first, then stream the bytes from their serving
                    # path.  This keeps the one-read fast path while binding
                    # the hash proof to the exact inode the bundle exposes.
                    replace_file(prepared, target)
                    published = True
                    stamp = _verified_artifact_stamp(
                        target,
                        expected_bytes=item.local_bytes,
                        expected_sha256=item.local_sha256,
                    )
                    if stamp is None:
                        raise RuntimeError(
                            f"staging {name}: published bytes do not match the "
                            f"registered installed identity of {item.local_path}"
                        )
                    proofs[item.local_path] = stamp
                    remember_verified_artifact(
                        target,
                        item.local_sha256,
                        item.local_bytes,
                        stamp,
                    )
                except Exception:
                    # Wrong published bytes cannot remain eligible for a
                    # later per-artifact skip. Hub metadata will restore a
                    # moved/deleted source on the next attempt.
                    if published:
                        target.unlink(missing_ok=True)
                    if prepared != fetched:
                        prepared.unlink(missing_ok=True)
                    fetched.unlink(missing_ok=True)
                    raise
        if not _proofs_unchanged(dest, bundle.artifacts, proofs):
            raise RuntimeError(
                f"staging {name}: staged files changed during publication"
            )
        if verify_extra is not None:
            try:
                verify_extra(dest)
            except Exception as exc:
                # Every artifact already byte-verified against the registered
                # manifest, so what the extra check rejects is the SPEC's own
                # consistency (a fingerprint that disagrees with the pinned
                # bytes), not a transfer fault. Re-downloading the same bytes
                # cannot fix that, so the published files are kept for
                # diagnosis; the sentinel is never written, so the bundle
                # never reads as ready.
                raise RuntimeError(
                    f"staging {name}: registered artifacts verified but an "
                    f"extra registration check failed ({exc}); this is a "
                    "model registration inconsistency, not a transfer fault"
                ) from exc
        if not _proofs_unchanged(dest, bundle.artifacts, proofs):
            raise RuntimeError(
                f"staging {name}: staged files changed during final verification"
            )
        write_bundle_sentinel(bundle)
        # The artifacts are still the exact stat identities proven above and
        # the sentinel is deterministic bytes just written atomically.  This
        # coherent final stamp can therefore be memoized without another
        # payload hash; any later metadata drift invalidates it normally.
        final_stamp = _bundle_stamp(bundle)
        if (
            final_stamp is None
            or _sentinel_state(bundle) != _SENTINEL_CURRENT
            or not _proofs_unchanged(dest, bundle.artifacts, proofs)
        ):
            raise RuntimeError(
                f"staging {name}: bundle changed while publishing readiness"
            )
        _memo_verified(bundle, final_stamp)
        _persist_verified_stamp(bundle, final_stamp)
        cleanup_bundle_staging(dest)
    return dest


__all__ = [
    "ArtifactFile",
    "BUNDLE_SENTINEL",
    "BUNDLE_SENTINEL_SCHEMA",
    "BundleStatus",
    "ManagedBundle",
    "ModelStageBusy",
    "artifact_path",
    "artifact_verified",
    "bundle_quick_state",
    "bundle_ready",
    "bundle_staging_bytes",
    "bundle_staging_dir",
    "cleanup_bundle_staging",
    "expected_download_bytes",
    "expected_installed_bytes",
    "managed_bundle_status",
    "model_stage_in_progress",
    "model_stage_lock",
    "ModelAssetsReadOnly",
    "enforce_read_only_model_opens",
    "quiet_hub_download",
    "quiet_hub_progress",
    "read_only_model_home",
    "read_only_model_opens",
    "stage_managed_bundle",
    "suppress_staging_progress",
]
