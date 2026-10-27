"""Managed-model cache ownership, runtime leases, inventory, and collection.

The serving interface remains a complete revision-addressed bundle directory.
This module owns everything around its lifetime:

* each runtime records the exact bundle manifests it can serve;
* every live runtime sharing the model home contributes to the protected set;
* collection removes only old Daecore-owned bundles outside that set;
* optional blobs can retire after independent serving bytes and their pinned
  repair source are proved, once active and unfinished preparation end; and
* read-only inventory reports logical bytes, hard-link reuse, resume scratch,
  and why collection is blocked.

A live runtime with no valid lease blocks bundle collection. Every runtime
that shares the model home must publish exact ownership before collection can
prove a complete bundle is unused.
"""
from __future__ import annotations

import contextlib
import hashlib
import json
import math
import os
import re
import shutil
import stat
import sys
import threading
import time
import uuid
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import NamedTuple

from daecore import exception_text, file_probe
from daecore._atomic_file import atomic_write_bytes
from daecore.inference.model._locking import retry_exclusive
from daecore.paths import home, models_home
from daecore.relay_support.protocol import MODEL_REPAIR_COMMAND

_LEASE_SCHEMA = "daecore.model-runtime-lease.v1"
_ABSENCE_SCHEMA = "daecore.model-runtime-absence.v1"
_CACHE_LOCK_TIMEOUT = 60.0
_CACHE_LOCK_POLL = 0.05
MODEL_CACHE_GRACE_SECONDS = 7 * 86400.0
_ADDRESSED_BUNDLE_RE = re.compile(r"^[0-9a-f]{12}-[0-9a-f]{12}(?:-private)?$")

_CACHE_THREAD_LOCK = threading.Lock()
_UNREAD_METADATA = object()

# The selected and rollback runtimes, whose leases collection must honour.
# Runtime custody owns that answer, so callers pass its reader in; an
# exception from it blocks deletion like any other ambiguity.
RuntimeTargets = Callable[[], Iterable[Path]]
RemovalRecorder = Callable[[str, Path, int, str], None]


class ModelCacheScanError(RuntimeError):
    """A cache directory could not be enumerated safely."""


@dataclass(frozen=True, slots=True)
class BundleArtifact:
    path: str
    sha256: str
    bytes: int


@dataclass(frozen=True, slots=True)
class BundleRecord:
    path: Path
    bundle: str
    revision: str
    manifest_sha256: str
    artifacts: tuple[BundleArtifact, ...]
    source: str | None


@dataclass(frozen=True, slots=True)
class CacheInventory:
    managed_bundles: int
    protected_bundles: int
    partial_bundles: int
    logical_bundle_bytes: int
    unique_bundle_bytes: int
    hardlink_savings_bytes: int
    blob_bytes: int
    staging_bytes: int
    eligible_bundle_bytes: int
    blockers: tuple[str, ...]

    def as_dict(self) -> dict[str, object]:
        return {
            "managed_bundles": self.managed_bundles,
            "protected_bundles": self.protected_bundles,
            "partial_bundles": self.partial_bundles,
            "logical_bundle_bytes": self.logical_bundle_bytes,
            "unique_bundle_bytes": self.unique_bundle_bytes,
            "hardlink_savings_bytes": self.hardlink_savings_bytes,
            "blob_bytes": self.blob_bytes,
            "staging_bytes": self.staging_bytes,
            "eligible_bundle_bytes": self.eligible_bundle_bytes,
            "collection_blockers": list(self.blockers),
        }


@dataclass(frozen=True, slots=True)
class CacheCollectionReport:
    """Removed names and addressed logical bytes, not reclaimed allocation."""
    deleted_bundles: int = 0
    deleted_staging: int = 0
    deleted_blobs: int = 0
    deleted_leases: int = 0
    skipped: int = 0
    bundle_bytes_removed: int = 0
    staging_bytes_removed: int = 0
    blob_bytes_removed: int = 0
    lease_bytes_removed: int = 0
    blockers: tuple[str, ...] = ()
    errors: tuple[str, ...] = ()

    @property
    def deleted(self) -> int:
        return (
            self.deleted_bundles
            + self.deleted_staging
            + self.deleted_blobs
            + self.deleted_leases
        )

    @property
    def bytes_removed(self) -> int:
        return (
            self.bundle_bytes_removed
            + self.staging_bytes_removed
            + self.blob_bytes_removed
            + self.lease_bytes_removed
        )

    def as_dict(self) -> dict[str, object]:
        return {
            "deleted": self.deleted,
            "deleted_bundles": self.deleted_bundles,
            "deleted_staging": self.deleted_staging,
            "deleted_blobs": self.deleted_blobs,
            "deleted_leases": self.deleted_leases,
            "skipped": self.skipped,
            "bundle_bytes_removed": self.bundle_bytes_removed,
            "staging_bytes_removed": self.staging_bytes_removed,
            "blob_bytes_removed": self.blob_bytes_removed,
            "lease_bytes_removed": self.lease_bytes_removed,
            "bytes_removed": self.bytes_removed,
            "blockers": list(self.blockers),
            "errors": list(self.errors),
        }


def cache_lock_path(*, root: Path | None = None) -> Path:
    """The mutable coordination record, distinct from model payload authority."""
    return (models_home() if root is None else root) / '.model-cache.lock'


@contextlib.contextmanager
def _cache_guard(*, timeout: float | None = None):
    wait = _CACHE_LOCK_TIMEOUT if timeout is None else max(0.0, float(timeout))
    timeout_message = f"model cache lock timed out: {cache_lock_path()}"
    with retry_exclusive(
        cache_lock_path(),
        _CACHE_THREAD_LOCK,
        timeout=wait,
        poll=_CACHE_LOCK_POLL,
        contention_message="model cache maintenance is already running",
        timeout_message=timeout_message,
    ) as handle:
        yield handle


def _canonical_bytes(payload: dict[str, object]) -> bytes:
    return json.dumps(
        payload,
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")


def _self_seal(payload: dict[str, object]) -> dict[str, object]:
    material = dict(payload)
    material["self_sha256"] = hashlib.sha256(_canonical_bytes(payload)).hexdigest()
    return material


def _verify_self_seal(payload: object) -> dict[str, object] | None:
    if not isinstance(payload, dict):
        return None
    sealed = dict(payload)
    digest = sealed.pop("self_sha256", None)
    if not isinstance(digest, str) or len(digest) != 64:
        return None
    if hashlib.sha256(_canonical_bytes(sealed)).hexdigest() != digest.lower():
        return None
    return sealed


def _runtime_path(path: Path | str | None = None) -> Path:
    return Path(path if path is not None else sys.prefix).resolve()


def _runtime_key(path: Path) -> str:
    normalized = os.path.normcase(str(Path(path).resolve()))
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def _lease_path(runtime_path: Path) -> Path:
    return models_home() / "leases" / f"{_runtime_key(runtime_path)}.json"


def _absence_path(lease_path: Path) -> Path:
    return Path(lease_path).with_suffix(".absent")


def _read_absence(path: Path, runtime_path: Path) -> float:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    material = _verify_self_seal(payload)
    if material is None or set(material) != {
        "schema", "runtime_path", "first_observed_absent",
    }:
        raise ValueError("invalid model-runtime absence record")
    observed = material.get("first_observed_absent")
    if (
        material.get("schema") != _ABSENCE_SCHEMA
        or material.get("runtime_path") != str(runtime_path.resolve())
        or isinstance(observed, bool)
        or not isinstance(observed, int | float)
        or not math.isfinite(float(observed))
    ):
        raise ValueError("invalid model-runtime absence record")
    return float(observed)


def _write_absence(path: Path, runtime_path: Path, observed_at: float) -> None:
    payload = _self_seal({
        "schema": _ABSENCE_SCHEMA,
        "runtime_path": str(runtime_path.resolve()),
        "first_observed_absent": float(observed_at),
    })
    if not atomic_write_bytes(path, _canonical_bytes(payload)):
        raise RuntimeError(f"could not publish model-runtime absence record: {path}")


def _children(path: Path) -> tuple[Path, ...]:
    """List one cache directory, distinguishing absence from unreadability."""

    try:
        return tuple(sorted(Path(path).iterdir()))
    except FileNotFoundError:
        return ()
    except OSError as exc:
        raise ModelCacheScanError(
            f"model cache directory could not be read: {path} ({exc})"
        ) from exc


def _lease_files() -> tuple[Path, ...]:
    root = models_home() / "leases"
    return tuple(
        path
        for path in _children(root)
        if file_probe.path_is_file(path) and not file_probe.path_is_symlink(path) and path.suffix == ".json"
    )


def _managed_relative(path: Path) -> str:
    root = (models_home() / "managed").resolve()
    resolved = Path(path).resolve()
    try:
        relative = resolved.relative_to(root)
    except ValueError as exc:
        raise ValueError(f"model bundle is outside the managed root: {path}") from exc
    if len(relative.parts) != 2:
        raise ValueError(f"model bundle has an invalid managed path: {path}")
    return PurePosixPath(*relative.parts).as_posix()


def _absolute_bundle(relative: str) -> Path:
    parsed = PurePosixPath(relative)
    if (
        parsed.is_absolute()
        or len(parsed.parts) != 2
        or any(part in {"", ".", ".."} for part in parsed.parts)
    ):
        raise ValueError("runtime lease contains an invalid bundle path")
    root = (models_home() / "managed").resolve()
    candidate = root.joinpath(*parsed.parts)
    try:
        resolved = candidate.resolve()
        resolved.relative_to(root)
    except (OSError, ValueError) as exc:
        raise ValueError("runtime lease bundle escapes the managed root") from exc
    return resolved


def _bundle_record(path: Path, *, metadata=_UNREAD_METADATA) -> BundleRecord | None:
    from daecore.inference.model.assets import (
        BUNDLE_SENTINEL,
        BUNDLE_SENTINEL_SCHEMA,
    )

    root = (models_home() / "managed").resolve()
    candidate = Path(path)
    try:
        resolved = candidate.resolve()
        relative = resolved.relative_to(root)
    except (OSError, ValueError):
        return None
    if len(relative.parts) != 2:
        return None
    try:
        payload = (json.loads((resolved / BUNDLE_SENTINEL).read_text(encoding="utf-8"))
                   if metadata is _UNREAD_METADATA else metadata)
    except (OSError, ValueError):
        return None
    if not isinstance(payload, dict):
        return None
    common = {
        "bundle": payload.get("bundle"),
        "revision": payload.get("revision"),
        "manifest": payload.get("manifest_sha256"),
    }
    if (
        not isinstance(common["bundle"], str)
        or common["bundle"] != relative.parts[0]
        or not isinstance(common["revision"], str)
        or len(common["revision"]) != 40
        or not isinstance(common["manifest"], str)
        or len(common["manifest"]) != 64
    ):
        return None
    if payload.get("schema") != BUNDLE_SENTINEL_SCHEMA:
        return None
    rows = payload.get("artifacts")
    if not isinstance(rows, list) or not rows:
        return None
    artifacts: list[BundleArtifact] = []
    seen: set[str] = set()
    for row in rows:
        if not isinstance(row, dict) or set(row) != {"path", "sha256", "bytes"}:
            return None
        local = row.get("path")
        digest = row.get("sha256")
        size = row.get("bytes")
        if not isinstance(local, str) or local in seen:
            return None
        parsed = PurePosixPath(local)
        if (
            parsed.is_absolute()
            or not parsed.parts
            or any(part in {"", ".", ".."} for part in parsed.parts)
        ):
            return None
        if not isinstance(digest, str) or len(digest) != 64:
            return None
        try:
            int(digest, 16)
        except ValueError:
            return None
        if isinstance(size, bool) or not isinstance(size, int) or size <= 0:
            return None
        target = resolved.joinpath(*parsed.parts)
        try:
            target.resolve().relative_to(resolved)
        except (OSError, ValueError):
            return None
        seen.add(local)
        artifacts.append(BundleArtifact(local, digest.lower(), size))
    return BundleRecord(
        resolved,
        common["bundle"],
        common["revision"],
        common["manifest"],
        tuple(artifacts),
        payload['hf_repo'] if isinstance(payload.get('hf_repo'), str)
        and payload['hf_repo'].strip() and '\x00' not in payload['hf_repo']
        and re.fullmatch('[0-9a-fA-F]{40}', common['revision']) else None,
    )


def _bundle_dirs() -> list[Path]:
    root = models_home() / "managed"
    result: list[Path] = []
    for family in _children(root):
        if not file_probe.path_is_dir(family) or file_probe.path_is_symlink(family):
            continue
        for child in _children(family):
            if (
                file_probe.path_is_dir(child)
                and not child.name.endswith(".staging")
                and not (child.name.startswith(".") and ".gc-" in child.name)
            ):
                result.append(child)
    return result


def _gc_dirs() -> list[Path]:
    root = models_home() / "managed"
    result: list[Path] = []
    for family in _children(root):
        if not file_probe.path_is_dir(family) or file_probe.path_is_symlink(family):
            continue
        for child in _children(family):
            if file_probe.path_is_dir(child) and child.name.startswith(".") and ".gc-" in child.name:
                result.append(child)
    return result


def _owned_partial_bundle(path: Path) -> bool:
    """Ownership proof for a sentinel-less interrupted managed stage."""
    candidate = Path(path)
    if not _ADDRESSED_BUNDLE_RE.fullmatch(candidate.name):
        return False
    return (
        file_probe.path_is_file(candidate.with_name(candidate.name + ".stage.lock"))
        or file_probe.path_is_dir(candidate.with_name(candidate.name + ".staging"))
    )


def _staging_dirs() -> list[tuple[Path, Path]]:
    """Return ``(staging, destination)`` pairs under the managed root."""
    root = models_home() / "managed"
    result: list[tuple[Path, Path]] = []
    for family in _children(root):
        if not file_probe.path_is_dir(family) or file_probe.path_is_symlink(family):
            continue
        for child in _children(family):
            if file_probe.path_is_dir(child) and child.name.endswith(".staging"):
                result.append((child, child.with_name(child.name.removesuffix(".staging"))))
    return result


def _protected_runtime_paths(runtime_targets: RuntimeTargets) -> tuple[Path, ...]:
    paths = {_runtime_path(), *(Path(target).resolve() for target in runtime_targets())}
    return tuple(sorted(paths, key=lambda value: os.path.normcase(str(value))))


class ParsedLease(NamedTuple):
    runtime_path: Path
    bundles: tuple[tuple[Path, str], ...]
    recorded_at: float


def _parse_lease(
    path: Path, *, metadata=_UNREAD_METADATA,
) -> ParsedLease | None:
    try:
        payload = json.loads(path.read_text(encoding="utf-8")) if metadata is _UNREAD_METADATA else metadata
    except (OSError, ValueError):
        return None
    material = _verify_self_seal(payload)
    if material is None or set(material) != {
        "schema",
        "runtime_path",
        "runtime_version",
        "recorded_at",
        "bundles",
    }:
        return None
    if material.get("schema") != _LEASE_SCHEMA:
        return None
    runtime_raw = material.get("runtime_path")
    runtime_version = material.get("runtime_version")
    recorded_at = material.get("recorded_at")
    if not isinstance(runtime_raw, str) or not Path(runtime_raw).is_absolute():
        return None
    if not isinstance(runtime_version, str) or not runtime_version:
        return None
    if (
        isinstance(recorded_at, bool)
        or not isinstance(recorded_at, int | float)
        or not math.isfinite(float(recorded_at))
    ):
        return None
    runtime_path = Path(runtime_raw).resolve()
    if path.name != f"{_runtime_key(runtime_path)}.json":
        return None
    bundles = material.get("bundles")
    if not isinstance(bundles, list):
        return None
    records: list[tuple[Path, str]] = []
    seen: set[Path] = set()
    for row in bundles:
        if not isinstance(row, dict) or set(row) != {"path", "manifest_sha256"}:
            return None
        relative = row.get("path")
        manifest = row.get("manifest_sha256")
        if not isinstance(relative, str) or not isinstance(manifest, str) or len(manifest) != 64:
            return None
        try:
            int(manifest, 16)
            absolute = _absolute_bundle(relative)
        except ValueError:
            return None
        if absolute in seen:
            return None
        seen.add(absolute)
        records.append((absolute, manifest.lower()))
    return ParsedLease(runtime_path, tuple(records), float(recorded_at))


# A load renews its environment's lease at most this often; the renewal keeps
# an environment outside the managed runtime folder from lapsing while in use.
_LEASE_RENEWAL_SECONDS = 86400.0


def _lease_lapsed(lease: ParsedLease, *, mandatory: set[Path], now: float, grace: float) -> bool:
    """Whether an unmanaged environment's lease stopped protecting bundles.

    Managed runtimes keep their leases while they exist, and the selected and
    rollback runtimes always do. Another environment, such as a development
    checkout, keeps its lease only while it loads models: it lapses once no
    load has renewed it for the full grace period."""
    from daecore import runtime_use

    return (lease.runtime_path not in mandatory
            and not runtime_use.is_managed_runtime_location(lease.runtime_path)
            and now - lease.recorded_at >= grace)


def _read_lease(runtime_path: Path) -> tuple[tuple[Path, str], ...] | None:
    parsed = _parse_lease(_lease_path(runtime_path))
    if parsed is None or parsed[0] != runtime_path.resolve():
        return None
    return parsed[1]


def _runtime_path_posture(path: Path) -> bool | None:
    """True when present, False when absent, None when unreadable."""
    try:
        path.stat()
    except FileNotFoundError:
        return False
    except OSError:
        return None
    return True


def _protection_state(runtime_targets: RuntimeTargets, *, now: float,
                      grace: float) -> tuple[set[Path], tuple[str, ...]]:
    protected: set[Path] = set()
    blockers: list[str] = []
    try:
        runtime_paths = _protected_runtime_paths(runtime_targets)
    except Exception as exc:  # noqa: BLE001 - ambiguity must block deletion
        return set(), (
            "runtime current/rollback state could not be read; model collection "
            f"is blocked ({exception_text.reason(exc)})",
        )
    mandatory = set(runtime_paths)
    for runtime_path in runtime_paths:
        lease = _read_lease(runtime_path)
        if lease is None:
            blockers.append(
                f"runtime {runtime_path} has no valid model lease; collection stays "
                f"paused. Run `{MODEL_REPAIR_COMMAND}` if this is the active "
                "runtime; an older rollback runtime remains protected until it "
                "is replaced"
            )
            continue
        for bundle_path, manifest in lease:
            record = _bundle_record(bundle_path)
            if record is None or record.manifest_sha256.lower() != manifest:
                blockers.append(
                    f"runtime {runtime_path} references a missing or changed model bundle"
                )
                continue
            protected.add(bundle_path.resolve())

    # A relocated model home may be shared by multiple Daecore installations.
    # Every still-existing runtime with a valid lease therefore protects its
    # bundles, even when it is not named by this installation's pointers.
    try:
        lease_files = _lease_files()
    except ModelCacheScanError as exc:
        blockers.append(str(exc))
        return protected, tuple(blockers)
    for lease_path in lease_files:
        parsed = _parse_lease(lease_path)
        if parsed is None:
            blockers.append(
                f"model lease is invalid or unreadable: {lease_path}; run "
                f"`{MODEL_REPAIR_COMMAND}` from each runtime sharing this model "
                "home, then remove this file only after confirming no installed "
                "runtime owns it"
            )
            continue
        runtime_path, lease = parsed.runtime_path, parsed.bundles
        if runtime_path in mandatory or _lease_lapsed(parsed, mandatory=mandatory, now=now, grace=grace):
            continue
        posture = _runtime_path_posture(runtime_path)
        if posture is None:
            blockers.append(
                f"leased runtime path could not be inspected: {runtime_path}"
            )
            continue
        # A valid lease remains ownership proof during a transiently absent
        # runtime. Collection records the first absence separately and removes
        # the lease only after absence itself survives the grace period.
        for bundle_path, manifest in lease:
            record = _bundle_record(bundle_path)
            if record is None or record.manifest_sha256.lower() != manifest:
                blockers.append(
                    f"runtime {runtime_path} references a missing or changed model bundle"
                )
                continue
            protected.add(bundle_path.resolve())
    return protected, tuple(blockers)


def _clear_lease_absence(target: Path) -> None:
    absence = _absence_path(target)
    try:
        absence.unlink(missing_ok=True)
    except OSError as exc:
        raise RuntimeError(f'could not clear stale model-runtime absence record: {absence}') from exc


def _publish_runtime_lease(subject: Path, rows: list[dict[str, str]]) -> Path:
    """Publish under the cache guard shared by lease changes and collection."""
    from daecore import __version__

    target = _lease_path(subject)
    payload = _self_seal({
        'schema': _LEASE_SCHEMA, 'runtime_path': str(subject),
        'runtime_version': str(__version__), 'recorded_at': time.time(), 'bundles': rows,
    })
    target.parent.mkdir(parents=True, exist_ok=True)
    _clear_lease_absence(target)
    if not atomic_write_bytes(target, _canonical_bytes(payload)):
        raise RuntimeError(f'could not publish model runtime lease: {target}')
    return target


def plan_runtime_lease_copies(copy, target: Path, runtimes: Iterable[Path]) -> tuple[dict, ...]:
    """Describe new leases for copied runtimes without dropping their old users.

    The relocation journal binds these exact new files before publication.
    No existing destination lease is overwritten, including another owner's
    record for a path that happens to be unused at this moment.
    """
    from daecore import runtime_use
    from daecore.file_read import read_bounded_regular

    source = copy.source
    if not file_probe.path_exists(models_home() / 'leases'):
        return ()
    result = []
    with _cache_guard():
        for runtime in runtimes:
            original = _lease_path(runtime)
            if not file_probe.path_exists(original):
                continue  # Missing ownership remains missing; relocation invents no readiness.
            raw = read_bounded_regular(original, max_bytes=1024 * 1024)
            parsed = _parse_lease(original, metadata=json.loads(raw))
            if parsed is None or parsed[0] != runtime.resolve():
                raise ModelCacheScanError(f'runtime model ownership is unreadable: {original}')
            destination_runtime = target / runtime.relative_to(source)
            staged = copy.destination / runtime.relative_to(source)
            copy.copied_identity((runtime.relative_to(source) / runtime_use.RUNTIME_USE_RECORD).as_posix())
            enrollment = runtime_use.runtime_use_record(staged)
            destination = _lease_path(destination_runtime)
            if file_probe.path_exists(destination, follow_symlinks=False):
                raise ModelCacheScanError(f'the relocated runtime already has model ownership: {destination}')
            material = _verify_self_seal(json.loads(raw))
            body = _canonical_bytes(_self_seal({**material, 'runtime_path': str(destination_runtime.resolve())}))
            result.append({'runtime': str(destination_runtime), 'path': str(destination),
                           'body': body.decode('utf-8'), 'runtime_id': enrollment['id'],
                           'runtime_identity': list(runtime_use.runtime_directory_identity(staged))})
    return tuple(result)


def apply_runtime_lease_copies(records: Iterable[dict], *, target: Path) -> None:
    """Publish journal-bound external leases for exact copied runtime owners.

    Rollback preserves these leases while the retained runtimes may be in use.
    The runtime retirement owner eventually releases them under exclusive use.
    """
    from daecore import runtime_use
    from daecore._atomic_file import publish_bytes
    from daecore.file_read import read_bounded_regular

    with _cache_guard():
        planned = []
        for record in records:
            if not isinstance(record, dict) or set(record) != {'runtime', 'path', 'body', 'runtime_id', 'runtime_identity'}:
                raise ModelCacheScanError('relocation model ownership record is invalid')
            runtime, path = Path(record['runtime']), Path(record['path'])
            if (runtime.parent != target / 'runtime' or not runtime.name.startswith('daecore-')
                    or path != _lease_path(runtime)):
                raise ModelCacheScanError('relocation model ownership is outside its exact owner')
            enrollment = runtime_use.runtime_use_record(runtime)
            if (list(runtime_use.runtime_directory_identity(runtime)) != record['runtime_identity']
                    or enrollment is None or enrollment['id'] != record['runtime_id']):
                raise ModelCacheScanError('the relocated runtime was replaced before model ownership publication')
            raw = record['body'].encode('utf-8')
            parsed = _parse_lease(path, metadata=json.loads(raw))
            if parsed is None or parsed[0] != runtime.resolve():
                raise ModelCacheScanError('relocation model ownership payload is invalid')
            try:
                current = read_bounded_regular(path, max_bytes=1024 * 1024)
            except FileNotFoundError:
                planned.append((path, raw))
            else:
                if current != raw:
                    raise ModelCacheScanError(f'relocated model ownership changed: {path}')
        for path, raw in planned:
            path.parent.mkdir(parents=True, exist_ok=True)
            if not publish_bytes(path, raw, overwrite=False):
                raise ModelCacheScanError(f'relocated model ownership was not published: {path}') from None


def release_runtime_bundle_family(bundle: str, *, runtime_path: Path | str | None = None) -> bool:
    """Release only this runtime's selected model family, preserving all other owners."""
    subject = _runtime_path(runtime_path)
    with _cache_guard():
        existing = _read_lease(subject)
        if existing is None:
            return False
        retained = [{'path': _managed_relative(path), 'manifest_sha256': manifest}
                    for path, manifest in existing if path.parent.name != bundle]
        if len(retained) != len(existing):
            _publish_runtime_lease(subject, retained)
    return True


def release_retired_runtime_lease(runtime_path: Path, *, detached: Path, pin) -> None:
    """Release the exact runtime's lease through its held retirement outcome.

    A missing directory alone is not proof. The runtime owner must still hold
    exclusive process admission over the exact directory in its disposal job.
    Failure leaves that job pending so restart can retry before discarding it.
    """
    from daecore import runtime_use
    from daecore.inference.model.assets import read_only_model_home

    subject = _runtime_path(runtime_path)
    if (not pin.exclusive or pin.handle is None or not runtime_use.is_managed_runtime_location(subject)
            or runtime_use.is_managed_runtime_location(detached)
            or runtime_use.runtime_directory_identity(detached) != pin.identity):
        raise OSError('model lease release requires the exact detached runtime and its exclusive process pin')

    def replaced():
        try:
            identity = runtime_use.runtime_directory_identity(subject)
        except FileNotFoundError:
            return False
        if identity == pin.identity:
            raise OSError('the detached runtime remains reachable at its original path')
        # A later installation can reuse the old pathname. Preserve its model
        # lease while allowing disposal of the unrelated detached directory.
        return True

    if replaced():
        return
    target = _lease_path(subject)
    if not file_probe.path_exists(target, follow_symlinks=False):
        return
    if read_only_model_home():
        raise OSError('model home is read-only; retired runtime lease remains retained')
    try:
        with _cache_guard(timeout=0.0):
            if replaced():
                return
            if not file_probe.path_exists(target, follow_symlinks=False):
                return
            if _read_lease(subject) is None:
                raise OSError(f'retired runtime model lease is invalid or unreadable: {target}')
            absence = _absence_path(target)
            if file_probe.path_exists(absence, follow_symlinks=False):
                _read_absence(absence, subject)
                _safe_file_remove(absence, allowed_root=target.parent)
            size = _safe_file_remove(target, allowed_root=target.parent)
            _append_audit('model_runtime_lease', target, size, 'owned runtime retired after its process dependencies ended')
    except (ValueError, RuntimeError) as exc:
        raise OSError(str(exc)) from exc


def record_runtime_lease(
    bundles,
    *,
    runtime_path: Path | str | None = None,
    preserve_existing: bool = False,
    lock_timeout: float | None = None,
) -> Path:
    """Atomically bind this runtime to exact, already-ready bundle manifests.

    A degraded prepare can prove only the roles it reached. In that case
    ``preserve_existing`` carries forward still-present entries from this
    runtime's prior valid lease so a transient provider or probe fault cannot
    make the collector delete bytes the running process may still serve.
    """
    from daecore.inference.model.assets import bundle_ready

    subject = _runtime_path(runtime_path)
    requested = tuple(bundles)
    target = _lease_path(subject)
    with _cache_guard(timeout=lock_timeout):
        # Readiness and ownership metadata are proved while holding the same
        # guard that serializes collection. A collector cannot delete a bundle
        # in the gap between proof and publication.
        rows_by_path: dict[str, str] = {}
        for bundle in requested:
            if not bundle_ready(bundle):
                raise RuntimeError(
                    f"cannot lease an unverified model bundle: {bundle.dir()}"
                )
            record = _bundle_record(bundle.dir())
            if record is None:
                raise RuntimeError(
                    "cannot lease a model bundle without current ownership "
                    f"metadata: {bundle.dir()}"
                )
            rows_by_path[_managed_relative(record.path)] = record.manifest_sha256
        existing = _read_lease(subject)
        if preserve_existing:
            # An invalid prior record contains no trustworthy ownership to
            # preserve. Replace it with the exact ready set proved above so a
            # degraded CPU-only host has a real repair path.
            if existing is not None:
                for bundle_path, manifest in existing:
                    record = _bundle_record(bundle_path)
                    if record is None or record.manifest_sha256.lower() != manifest:
                        continue
                    rows_by_path.setdefault(_managed_relative(record.path), manifest)
        rows = [
            {"path": path, "manifest_sha256": rows_by_path[path]}
            for path in sorted(rows_by_path)
        ]
        if existing is not None and {
            _managed_relative(path): manifest for path, manifest in existing
        } == rows_by_path:
            # An unchanged lease is republished once a day so its recorded
            # time shows the environment still loads models.
            current = _parse_lease(target)
            if current is not None and time.time() - current.recorded_at < _LEASE_RENEWAL_SECONDS:
                _clear_lease_absence(target)
                return target
        _publish_runtime_lease(subject, rows)
    return target


def record_runtime_bundle(
    bundle,
    *,
    runtime_path: Path | str | None = None,
    wait: bool = True,
) -> Path:
    """Add one successfully staged/loaded bundle to this runtime's lease.

    The update is additive and runs only after the bundle's stage lock has
    released. This keeps the lock order cache -> stage everywhere while making
    the runtime that can actually serve the bytes publish their ownership.
    Deadline-bound serving callers use ``wait=False`` and degrade quickly when
    maintenance briefly owns the cache guard.
    """

    return record_runtime_lease(
        (bundle,),
        runtime_path=runtime_path,
        preserve_existing=True,
        lock_timeout=None if wait else 0.0,
    )


def _tree_size(path: Path) -> int:
    try:
        if file_probe.path_is_file(Path(path)):
            return Path(path).stat().st_size
    except OSError:
        return 0
    total = 0
    try:
        for root, _dirs, files in os.walk(path):
            for name in files:
                with contextlib.suppress(OSError):
                    total += (Path(root) / name).stat().st_size
    except OSError:
        return total
    return total


def _latest_mtime(path: Path) -> float:
    latest = 0.0
    try:
        info = path.stat()
        latest = info.st_mtime
        if not stat.S_ISDIR(info.st_mode):
            return latest
        for root, dirs, files in file_probe.path_walk(path):
            for name in (*dirs, *files):
                latest = max(latest, (Path(root) / name).stat().st_mtime)
    except OSError:
        # Unknown age never licenses collection of a possibly recent tree.
        return 0.0
    return latest


def _old_enough(path: Path, now: float, grace: float) -> bool:
    modified = _latest_mtime(path)
    return modified > 0 and now - modified >= grace


def _inode_key(path: Path) -> tuple[object, ...]:
    try:
        stat = path.stat()
    except OSError:
        return ("missing", str(path))
    if stat.st_ino:
        return (int(stat.st_dev), int(stat.st_ino))
    return ("path", os.path.normcase(str(path.resolve())))


def _inventory(now: float, grace: float, runtime_targets: RuntimeTargets) -> CacheInventory:
    from daecore.inference.model.blob_store import (
        iter_blob_paths,
        iter_blob_residue_paths,
    )

    protected, ownership_blockers = _protection_state(runtime_targets, now=now, grace=grace)
    bundle_dirs = _bundle_dirs()
    blockers = (*ownership_blockers, *_bundle_metadata_notices(bundle_dirs))
    records: list[BundleRecord] = []
    partial = 0
    logical = 0
    unique: dict[tuple[object, ...], int] = {}
    eligible = 0
    for path in bundle_dirs:
        record = _bundle_record(path)
        if record is None:
            partial += 1
            if (
                not ownership_blockers
                and _owned_partial_bundle(path)
                and _old_enough(path, now, grace)
            ):
                eligible += _tree_size(path)
            continue
        records.append(record)
        size = sum(item.bytes for item in record.artifacts)
        logical += size
        for item in record.artifacts:
            target = record.path.joinpath(*PurePosixPath(item.path).parts)
            unique.setdefault(_inode_key(target), item.bytes)
        if (
            not ownership_blockers
            and path.resolve() not in protected
            and record.source is not None
            and _old_enough(path, now, grace)
        ):
            eligible += size
    staging = sum(_tree_size(path) for path, _dest in _staging_dirs())
    blob_bytes = 0
    for path in iter_blob_paths():
        with contextlib.suppress(OSError):
            blob_bytes += path.stat().st_size
    for path, _digest in iter_blob_residue_paths():
        with contextlib.suppress(OSError):
            blob_bytes += path.stat().st_size
    unique_bytes = sum(unique.values())
    return CacheInventory(
        managed_bundles=len(records),
        protected_bundles=sum(1 for row in records if row.path.resolve() in protected),
        partial_bundles=partial,
        logical_bundle_bytes=logical,
        unique_bundle_bytes=unique_bytes,
        hardlink_savings_bytes=max(0, logical - unique_bytes),
        blob_bytes=blob_bytes,
        staging_bytes=staging,
        eligible_bundle_bytes=eligible,
        blockers=tuple(dict.fromkeys(blockers)),
    )


def inspect_model_cache(
    *,
    runtime_targets: RuntimeTargets,
    now: float | None = None,
    grace_seconds: float = MODEL_CACHE_GRACE_SECONDS,
) -> CacheInventory:
    """Read-only cache accounting; hashes no model payloads."""
    return _inventory(time.time() if now is None else now, grace_seconds, runtime_targets)


def observe_model_artifacts(budget):
    """Bounded metadata evidence; no payload hashes, lock creation or collection."""
    from daecore.artifact_observation import ArtifactObservation, ArtifactVerification
    from daecore.inference.model.assets import BUNDLE_SENTINEL

    leases: dict[Path, list[tuple[str, str]]] = {}
    for lease_path in budget.children(models_home() / 'leases'):
        if lease_path.suffix != '.json':
            continue
        try:
            parsed = _parse_lease(lease_path, metadata=budget.read_json(lease_path))
            if parsed is None:
                raise ValueError('model lease metadata is invalid')
            runtime, bundles = parsed.runtime_path, parsed.bundles
            for bundle, digest in bundles:
                leases.setdefault(bundle, []).append((str(runtime), digest))
        except (OSError, ValueError, TypeError, RecursionError) as exc:
            budget.note(f'{lease_path}: {exc}')
    for bundle in budget.children(models_home() / 'managed'):
        for path in budget.children(bundle):
            if path.name.endswith('.stage.lock'):
                continue  # preparation coordination, not a bundle
            budget.check()
            record = None
            error = None
            try:
                info = path.lstat()
                if not stat.S_ISDIR(info.st_mode) or getattr(info, 'st_file_attributes', 0) & 0x400:
                    raise ValueError('model bundle is linked or not a directory')
                record = _bundle_record(path, metadata=budget.read_json(path / BUNDLE_SENTINEL))
                if record is None:
                    raise ValueError('model bundle metadata is incomplete or unsupported')
            except (OSError, ValueError, TypeError, RecursionError) as exc:
                error = str(exc)[:4096]
            owners = leases.get(path.absolute(), ())
            matches = tuple(runtime for runtime, digest in owners
                            if record is not None and digest == record.manifest_sha256)
            mismatch = bool(owners) and len(matches) != len(owners)
            source_unknown = record is not None and record.source is None
            yield ArtifactObservation(
                path=str(path.absolute()), owner='models', purpose='Model serving bundle',
                role='leased_model' if matches else 'retained_model',
                identity=record.manifest_sha256 if record is not None else str(path.absolute()),
                version=record.revision if record is not None else None,
                compatibility='supported' if record is not None else 'unknown',
                compatibility_reason='Current bundle metadata is supported; model execution is not checked here.'
                if record is not None else error,
                verification=ArtifactVerification.metadata('Bundle manifest structure and recorded runtime lease identities.')
                if record is not None else ArtifactVerification(),
                retention_reason=('Recorded model leases: ' + '; '.join(matches))[:4096] if matches else
                'The model owner must recheck runtime leases, age and active preparation before removal.',
                cleanup='protected' if matches or error or mismatch or source_unknown else 'unknown',
                blockers=tuple(reason for reason in (error,
                    'A runtime lease names different bundle bytes.' if mismatch else None,
                    'No pinned download source is recorded; serving and repair copies are retained.' if source_unknown else None,
                ) if reason),
                next_action='Preserve these bytes until a dependable repair source is established.' if source_unknown else
                'Keep while a recorded environment needs these bytes. Repair may require downloading the pinned source again.',
            )
    for name, purpose in (('blobs', 'Model download and repair cache'), ('staging', 'Unfinished model preparation')):
        path = models_home() / name
        if file_probe.path_exists(path):
            yield ArtifactObservation(
                path=str(path.absolute()), owner='models', purpose=purpose, role='cache' if name == 'blobs' else 'staging',
                identity=str(path.absolute()), compatibility_reason='Individual cached artifacts have not been verified.',
                retention_reason='Active or unfinished preparation and uncertain ownership protect repair input.',
                cleanup='retained', next_action='Verified independent serving copies allow optional cache removal. Repair may need network; source availability is not checked here.',
            )


def _safe_tree_remove(path: Path, *, allowed_root: Path) -> int:
    target = Path(path)
    root = Path(allowed_root).resolve()
    try:
        resolved = target.resolve()
        resolved.relative_to(root)
    except (OSError, ValueError) as exc:
        raise RuntimeError(f"refusing model-cache deletion outside {root}: {target}") from exc
    if resolved == root or file_probe.path_is_symlink(target):
        raise RuntimeError(f"refusing unsafe model-cache deletion: {target}")
    size = _tree_size(target)
    temporary = target.with_name(f".{target.name}.gc-{uuid.uuid4().hex}")
    target.rename(temporary)
    try:
        shutil.rmtree(temporary)
    except Exception:
        # A recursive delete can fail after removing only part of the tree.
        # Never restore that remnant at the serving path: its sentinel might
        # have survived even though a required artifact did not. The hidden
        # rename-first residue is retried by the ordinary GC-residue sweep.
        raise
    return size


def _safe_file_remove(path: Path, *, allowed_root: Path) -> int:
    target = Path(path)
    root = Path(allowed_root).resolve()
    try:
        resolved = target.resolve()
        resolved.relative_to(root)
    except (OSError, ValueError) as exc:
        raise RuntimeError(
            f"refusing model-cache deletion outside {root}: {target}"
        ) from exc
    if resolved == root or file_probe.path_is_symlink(target) or not file_probe.path_is_file(target):
        raise RuntimeError(f"refusing unsafe model-cache file deletion: {target}")
    size = target.stat().st_size
    temporary = target.with_name(f".{target.name}.gc-{uuid.uuid4().hex}")
    target.rename(temporary)
    try:
        temporary.unlink()
    except Exception:
        if file_probe.path_exists(temporary) and not file_probe.path_exists(target):
            with contextlib.suppress(OSError):
                temporary.rename(target)
        raise
    return size


def _append_audit(kind: str, path: Path, size: int, reason: str) -> None:
    from daecore.path_lock import serialized_path

    audit = home() / "prune_audit.jsonl"
    audit.parent.mkdir(parents=True, exist_ok=True)
    row = json.dumps(
        {
            "ts": time.time(),
            "path": str(path),
            "kind": kind,
            "bytes": int(size),
            "reason": reason,
        },
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    )
    with serialized_path(audit):
        with audit.open("a", encoding="utf-8", newline="\n") as handle:
            handle.write(row + "\n")
            handle.flush()
            os.fsync(handle.fileno())


def _bundle_metadata_notices(paths: list[Path]) -> tuple[str, ...]:
    notices: list[str] = []
    for path in paths:
        record = _bundle_record(path)
        if record is not None:
            if record.source is None:
                notices.append(f'model bundle has no pinned download source; serving and repair copies are retained: {path}')
            continue
        if _owned_partial_bundle(path):
            notices.append(
                f"model bundle is incomplete and retained for repair: {path}"
            )
        else:
            notices.append(
                "model bundle metadata is missing or unreadable; the directory "
                f"is retained: {path}"
            )
    return tuple(notices)


def _clear_stale_absence(absence: Path, lease_root: Path) -> str | None:
    """Remove absence evidence a runtime left before it reappeared; report a failure."""
    try:
        absence.stat()
    except FileNotFoundError:
        return None
    except OSError as exc:
        return f"could not inspect stale runtime-absence evidence {absence}: {exception_text.reason(exc)}"
    try:
        _safe_file_remove(absence, allowed_root=lease_root)
    except Exception as exc:  # noqa: BLE001 - stale evidence must block
        return f"could not clear stale runtime-absence evidence {absence}: {exception_text.reason(exc)}"
    return None


def _reconcile_absent_leases(
    lease_files: tuple[Path, ...],
    *,
    now: float,
    grace: float,
    record_removal: RemovalRecorder,
    runtime_targets: RuntimeTargets,
) -> tuple[int, int, int, tuple[str, ...], tuple[str, ...]]:
    """Age runtime absence itself before removing its ownership proof, and
    remove the leases of unmanaged environments that stopped loading models."""

    deleted = removed_bytes = skipped = 0
    blockers: list[str] = []
    errors: list[str] = []
    lease_root = models_home() / "leases"
    try:
        mandatory = set(_protected_runtime_paths(runtime_targets))
    except Exception:  # noqa: BLE001 - an unreadable selection never lapses a lease
        mandatory = None
    for lease_path in lease_files:
        parsed = _parse_lease(lease_path)
        if parsed is None:
            continue
        runtime_path = parsed.runtime_path
        posture = _runtime_path_posture(runtime_path)
        absence = _absence_path(lease_path)
        if posture is True:
            problem = _clear_stale_absence(absence, lease_root)
            if problem is not None:
                skipped += 1
                blockers.append(problem)
                errors.append(problem)
            elif mandatory is not None and _lease_lapsed(parsed, mandatory=mandatory, now=now, grace=grace):
                try:
                    size = _safe_file_remove(lease_path, allowed_root=lease_root)
                except Exception as exc:  # noqa: BLE001 - retain and continue
                    skipped += 1
                    errors.append(f"{lease_path}: {exception_text.reason(exc)}")
                else:
                    deleted += 1
                    removed_bytes += size
                    record_removal(
                        "model_runtime_lease",
                        lease_path,
                        size,
                        "the environment outside the managed runtime folder loaded no model for the full grace period",
                    )
            continue
        if posture is None:
            continue
        try:
            first_absent = _read_absence(absence, runtime_path)
        except FileNotFoundError:
            try:
                _write_absence(absence, runtime_path, now)
            except Exception as exc:  # noqa: BLE001 - no clock means no deletion
                skipped += 1
                message = (
                    f"could not record absent runtime {runtime_path}: "
                    f"{exception_text.reason(exc)}"
                )
                blockers.append(message)
                errors.append(message)
            continue
        except (OSError, ValueError) as exc:
            skipped += 1
            message = (
                f"runtime-absence evidence is invalid or unreadable: {absence} "
                f"({exception_text.reason(exc)})"
            )
            blockers.append(message)
            errors.append(message)
            continue
        if now - first_absent < grace:
            continue
        try:
            _safe_file_remove(absence, allowed_root=lease_root)
            size = _safe_file_remove(lease_path, allowed_root=lease_root)
            deleted += 1
            removed_bytes += size
            record_removal(
                "model_runtime_lease",
                lease_path,
                size,
                "runtime remained absent for the full grace period",
            )
        except Exception as exc:  # noqa: BLE001 - retain and continue
            skipped += 1
            errors.append(f"{lease_path}: {exception_text.reason(exc)}")
    return deleted, removed_bytes, skipped, tuple(blockers), tuple(errors)


def _serving_copy_blocker(record: BundleRecord) -> str | None:
    """Prove a complete independent copy before dropping its optional pool name."""
    from daecore.inference.model._file_identity import file_stamp
    from daecore.inference.model.assets import ArtifactFile, verify_artifacts

    if record.source is None:
        return f'no pinned download source is recorded for {record.path}; repair cache retained'
    try:
        before = []
        for item in record.artifacts:
            target = record.path.joinpath(*PurePosixPath(item.path).parts)
            for parent in (target, *target.parents):
                info = parent.lstat()
                if stat.S_ISLNK(info.st_mode) or getattr(info, 'st_file_attributes', 0) & 0x400:
                    return f'serving storage is linked: {target}; repair cache retained'
                if parent == target and (not stat.S_ISREG(info.st_mode) or info.st_nlink != 1):
                    return f'serving bytes do not have independent storage: {target}; repair cache retained'
                if parent == record.path:
                    break
            before.append(file_stamp(target))
        # This is installed-byte verification only. Do not recalculate the
        # registered manifest identity from these local proof inputs.
        artifacts = tuple(ArtifactFile(item.path, item.path, item.sha256, item.bytes) for item in record.artifacts)
        if not verify_artifacts(record.path, artifacts):
            return f'serving bytes failed verification: {record.path}; repair cache retained'
        after = [file_stamp(record.path.joinpath(*PurePosixPath(item.path).parts)) for item in record.artifacts]
        if before != after or _bundle_record(record.path) != record:
            return f'serving files or their metadata changed: {record.path}; repair cache retained'
    except (OSError, ValueError) as exc:
        return f'serving copy could not be verified: {record.path}: {exception_text.reason(exc)}'
    return None


def _collect_pool(*, now: float, grace: float, only_digests: set[str] | None,
                  record_removal: RemovalRecorder) -> CacheCollectionReport:
    """Release reproducible optional copies outside all preparation lifetimes."""
    from daecore._exclusive_lock import LockHeldError
    from daecore.inference.model.blob_store import (
        blob_guard,
        iter_blob_paths,
        iter_blob_residue_paths,
        pool_guard,
    )

    deleted = removed = skipped = 0
    blockers: list[str] = []
    errors: list[str] = []
    with contextlib.ExitStack() as held:
        try:
            held.enter_context(pool_guard(exclusive=True))
        except LockHeldError:
            return CacheCollectionReport(skipped=1, blockers=('model preparation is using the download cache',))
        except OSError as exc:
            return CacheCollectionReport(blockers=(f'model pool ownership could not be acquired: {exc}',), errors=(str(exc),))
        try:
            # A failed operation keeps its resume inputs even after its process
            # exits. The existing staging owner must finish or release them.
            unfinished = _staging_dirs()
            if unfinished:
                return CacheCollectionReport(blockers=tuple(
                    f'unfinished model preparation retains repair input: {path}' for path, _dest in unfinished
                ))
            remaining = _bundle_dirs()
            blockers.extend(_bundle_metadata_notices(remaining))
            references: dict[str, list[BundleRecord]] = {}
            for path in remaining:
                record = _bundle_record(path)
                if record is None:
                    # An unsupported bundle may depend on the pool in a way
                    # this protocol cannot describe. No old-format reader or
                    # assumption about historical hardlinks can prove release.
                    return CacheCollectionReport(blockers=tuple(blockers))
                for item in record.artifacts:
                    references.setdefault(item.sha256, []).append(record)
            candidates = [('blob', path, path.name) for path in iter_blob_paths()
                          if only_digests is None or path.name in only_digests]
            candidates.extend(('residue', path, digest) for path, digest in iter_blob_residue_paths()
                              if _old_enough(path, now, grace) and (only_digests is None or digest in only_digests))
        except (ModelCacheScanError, OSError) as exc:
            message = f'model blob store could not be read: {exc}'
            return CacheCollectionReport(blockers=(message,), errors=(message,))
        proofs: dict[Path, str | None] = {}
        stripes: dict[str, list[tuple[str, Path, str]]] = {}
        for candidate in candidates:
            stripes.setdefault(candidate[2][:2], []).append(candidate)
        for stripe, rows in sorted(stripes.items()):
            try:
                # Collection never waits behind a materializer or publisher.
                with blob_guard(rows[0][2], wait=False):
                    for kind, path, digest in rows:
                        if kind == 'blob' and digest in references:
                            reasons = []
                            for record in references[digest]:
                                if record.path not in proofs:
                                    proofs[record.path] = _serving_copy_blocker(record)
                                reason = proofs[record.path]
                                if reason is not None:
                                    reasons.append(reason)
                            if reasons:
                                blockers.extend(reasons)
                                skipped += 1
                                continue
                        if kind == 'residue' and not _old_enough(path, now, grace):
                            skipped += 1
                            continue
                        try:
                            info = path.lstat()
                            if not stat.S_ISREG(info.st_mode) or getattr(info, 'st_file_attributes', 0) & 0x400:
                                raise OSError('model pool entry changed or is linked')
                            path.unlink()
                            deleted += 1
                            removed += info.st_size
                            record_removal('model_blob' if kind == 'blob' else 'model_blob_residue', path, info.st_size,
                                          'optional pool name removed; serving and repair dependencies are satisfied'
                                          if kind == 'blob' else 'interrupted blob publication exceeded grace')
                        except FileNotFoundError:
                            continue
                        except Exception as exc:  # noqa: BLE001 - retain one candidate without starving others
                            skipped += 1
                            errors.append(f'{path}: {exception_text.reason(exc)}')
            except Exception as exc:  # noqa: BLE001 - independent candidates must still progress
                skipped += len(rows)
                errors.append(f'blob lock stripe {stripe}: {exception_text.reason(exc)}')
    return CacheCollectionReport(deleted_blobs=deleted, blob_bytes_removed=removed, skipped=skipped,
                                 blockers=tuple(dict.fromkeys(blockers)), errors=tuple(errors))


def collect_model_cache(
    *,
    runtime_targets: RuntimeTargets,
    now: float | None = None,
    grace_seconds: float = MODEL_CACHE_GRACE_SECONDS,
    only_bundles: frozenset[str] | None = None,
    record_removal: RemovalRecorder | None = None,
) -> CacheCollectionReport:
    """Collect unreferenced bundles, scratch, and redundant optional pool copies.

    Collection is best-effort per candidate.  A runtime-reference ambiguity
    blocks complete-bundle deletion but never turns prepared models into a
    failed state. Every successful deletion produces one removal receipt.
    An outer audited collector can own delivery through ``record_removal``;
    direct callers append to the ordinary content-free prune audit here.
    """
    from daecore.inference.model.assets import (
        ModelStageBusy,
        model_stage_lock,
        read_only_model_home,
    )
    record_removal = _append_audit if record_removal is None else record_removal
    if read_only_model_home():
        return CacheCollectionReport(blockers=("model home is read-only",))
    current_time = time.time() if now is None else now
    deleted_bundles = deleted_staging = deleted_blobs = deleted_leases = skipped = 0
    bundle_bytes = staging_bytes = blob_bytes = lease_bytes = 0
    report_blockers: list[str] = []
    errors: list[str] = []
    released_digests: set[str] = set()

    # Lease publication and complete-bundle removal share this guard. Prove
    # ownership once, then delete under that same snapshot; no lease can land
    # in the middle. Staging scratch and pooled blobs have their own locks and
    # are deliberately handled after releasing the global guard.
    with contextlib.ExitStack() as held:
        try:
            held.enter_context(_cache_guard(timeout=0.0))
        except TimeoutError as exc:
            return CacheCollectionReport(blockers=(str(exc),))
        try:
            lease_files = _lease_files()
            gc_dirs = _gc_dirs()
            bundle_dirs = _bundle_dirs()
        except ModelCacheScanError as exc:
            message = str(exc)
            return CacheCollectionReport(
                blockers=(message,),
                errors=(message,),
            )
        lease_grace = MODEL_CACHE_GRACE_SECONDS if only_bundles is not None else grace_seconds
        (
            lease_deleted,
            lease_removed,
            lease_skipped,
            absence_blockers,
            absence_errors,
        ) = _reconcile_absent_leases(
            lease_files,
            now=current_time,
            grace=lease_grace,
            record_removal=record_removal,
            runtime_targets=runtime_targets,
        )
        deleted_leases += lease_deleted
        lease_bytes += lease_removed
        skipped += lease_skipped
        report_blockers.extend(absence_blockers)
        errors.extend(absence_errors)
        protected, ownership_blockers = _protection_state(runtime_targets, now=current_time, grace=lease_grace)
        report_blockers.extend(ownership_blockers)
        for residue in gc_dirs:
            if only_bundles is not None and residue.parent.name not in only_bundles:
                continue
            if not _old_enough(residue, current_time, grace_seconds):
                continue
            try:
                removed = _safe_tree_remove(
                    residue, allowed_root=models_home() / "managed"
                )
                deleted_staging += 1
                staging_bytes += removed
                record_removal(
                    "model_gc_residue",
                    residue,
                    removed,
                    "interrupted rename-first collection exceeded grace",
                )
            except Exception as exc:  # noqa: BLE001 - one residue failing is counted and reported
                skipped += 1
                errors.append(f"{residue}: {exception_text.reason(exc)}")
        if not ownership_blockers and not absence_blockers:
            for path in bundle_dirs:
                if only_bundles is not None and path.parent.name not in only_bundles:
                    continue
                record = _bundle_record(path)
                if path.resolve() in protected:
                    continue
                if record is not None and record.source is None:
                    continue
                if record is None and not _owned_partial_bundle(path):
                    continue
                if not _old_enough(path, current_time, grace_seconds):
                    continue
                try:
                    with model_stage_lock(path, wait=False):
                        removed = _safe_tree_remove(
                            path, allowed_root=models_home() / "managed"
                        )
                    deleted_bundles += 1
                    bundle_bytes += removed
                    if record is not None:
                        released_digests.update(artifact.sha256 for artifact in record.artifacts)
                    record_removal(
                        "model_bundle",
                        path,
                        removed,
                        "outside every valid live-runtime lease after grace",
                    )
                except ModelStageBusy:
                    skipped += 1
                except Exception as exc:  # noqa: BLE001 - retain and continue
                    skipped += 1
                    errors.append(f"{path}: {exception_text.reason(exc)}")

    try:
        staging_dirs = _staging_dirs()
    except ModelCacheScanError as exc:
        errors.append(str(exc))
        staging_dirs = []
    for staging, destination in staging_dirs:
        if only_bundles is not None and destination.parent.name not in only_bundles:
            continue
        if not _old_enough(staging, current_time, grace_seconds):
            continue
        try:
            with model_stage_lock(destination, wait=False):
                if not _old_enough(staging, current_time, grace_seconds):
                    skipped += 1
                    continue
                removed = _safe_tree_remove(
                    staging, allowed_root=models_home() / "managed"
                )
            deleted_staging += 1
            staging_bytes += removed
            record_removal(
                "model_staging",
                staging,
                removed,
                "inactive resumable transfer exceeded grace",
            )
        except ModelStageBusy:
            skipped += 1
        except Exception as exc:  # noqa: BLE001 - retain and continue
            skipped += 1
            errors.append(f"{staging}: {exception_text.reason(exc)}")

    pool = (CacheCollectionReport() if ownership_blockers or absence_blockers else
            _collect_pool(now=current_time, grace=grace_seconds,
                          only_digests=released_digests if only_bundles is not None else None,
                          record_removal=record_removal))
    deleted_blobs += pool.deleted_blobs
    blob_bytes += pool.blob_bytes_removed
    skipped += pool.skipped
    report_blockers.extend(pool.blockers)
    errors.extend(pool.errors)

    return CacheCollectionReport(
        deleted_bundles=deleted_bundles,
        deleted_staging=deleted_staging,
        deleted_blobs=deleted_blobs,
        deleted_leases=deleted_leases,
        skipped=skipped,
        bundle_bytes_removed=bundle_bytes,
        staging_bytes_removed=staging_bytes,
        blob_bytes_removed=blob_bytes,
        lease_bytes_removed=lease_bytes,
        blockers=tuple(dict.fromkeys(report_blockers)),
        errors=tuple(errors),
    )


def collect_model_artifacts(*, runtime_targets: RuntimeTargets):
    """Return actual removals to the shared collector's durable audit owner."""
    from daecore.work import WorkResult

    root = models_home()
    if not file_probe.path_exists(root):
        return ()
    outcomes = []

    def record(kind, path, size, reason):
        outcomes.append(WorkResult(path, 'removed', reason, bytes_removed=size, kind=kind))

    try:
        report = collect_model_cache(runtime_targets=runtime_targets, record_removal=record)
    except Exception as exc:  # noqa: BLE001 - retain already-completed removal receipts
        outcomes.append(WorkResult(root, 'failed', exception_text.reason(exc)))
    else:
        errors = set(report.errors)
        outcomes.extend(WorkResult(root, 'failed', reason) for reason in dict.fromkeys(report.errors))
        outcomes.extend(WorkResult(root, 'retained', reason)
                        for reason in dict.fromkeys(report.blockers) if reason not in errors)
        if report.skipped > len(errors):
            outcomes.append(WorkResult(root, 'deferred', 'model artifacts remain busy or protected'))
    return tuple(outcomes)


__all__ = [
    "cache_lock_path",
    "plan_runtime_lease_copies",
    "apply_runtime_lease_copies",
    "CacheCollectionReport",
    "CacheInventory",
    "MODEL_CACHE_GRACE_SECONDS",
    "collect_model_cache",
    "collect_model_artifacts",
    "inspect_model_cache",
    "observe_model_artifacts",
    "record_runtime_bundle",
    "record_runtime_lease",
    "release_runtime_bundle_family",
    "release_retired_runtime_lease",
]
