"""Managed-model cache ownership, runtime leases, inventory, and collection.

The serving interface remains a complete revision-addressed bundle directory.
This module owns everything around its lifetime:

* each runtime records the exact bundle manifests it can serve;
* every live runtime sharing the model home contributes to the protected set;
* collection removes only old Daecore-owned bundles outside that set;
* content-addressed blobs are removed only after every surviving bundle stops
  referencing them; and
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
import sys
import threading
import time
import uuid
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

from daecore._atomic_file import atomic_write_bytes
from daecore.inference.model._locking import retry_exclusive
from daecore.paths import home, models_home

_LEASE_SCHEMA = "daecore.model-runtime-lease.v1"
_BUNDLE_SCHEMA = "daecore.model-bundle.v2"
_CACHE_LOCK_TIMEOUT = 60.0
_CACHE_LOCK_POLL = 0.05
MODEL_CACHE_GRACE_SECONDS = 7 * 86400.0
_ADDRESSED_BUNDLE_RE = re.compile(r"^[0-9a-f]{12}-[0-9a-f]{12}$")

_CACHE_THREAD_LOCK = threading.Lock()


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


def _cache_lock_path() -> Path:
    return models_home() / ".model-cache.lock"


@contextlib.contextmanager
def _cache_guard():
    timeout_message = f"model cache lock timed out: {_cache_lock_path()}"
    with retry_exclusive(
        _cache_lock_path(),
        _CACHE_THREAD_LOCK,
        timeout=_CACHE_LOCK_TIMEOUT,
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
        if path.is_file() and not path.is_symlink() and path.suffix == ".json"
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


def _bundle_record(path: Path) -> BundleRecord | None:
    from daecore.inference.model.assets import BUNDLE_SENTINEL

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
        payload = json.loads((resolved / BUNDLE_SENTINEL).read_text(encoding="utf-8"))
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
    if payload.get("schema") != _BUNDLE_SCHEMA:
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
    )


def _bundle_dirs() -> list[Path]:
    root = models_home() / "managed"
    result: list[Path] = []
    for family in _children(root):
        if not family.is_dir() or family.is_symlink():
            continue
        for child in _children(family):
            if (
                child.is_dir()
                and not child.name.endswith(".staging")
                and not (child.name.startswith(".") and ".gc-" in child.name)
            ):
                result.append(child)
    return result


def _gc_dirs() -> list[Path]:
    root = models_home() / "managed"
    result: list[Path] = []
    for family in _children(root):
        if not family.is_dir() or family.is_symlink():
            continue
        for child in _children(family):
            if child.is_dir() and child.name.startswith(".") and ".gc-" in child.name:
                result.append(child)
    return result


def _owned_partial_bundle(path: Path) -> bool:
    """Ownership proof for a sentinel-less interrupted managed stage."""
    candidate = Path(path)
    if not _ADDRESSED_BUNDLE_RE.fullmatch(candidate.name):
        return False
    return (
        candidate.with_name(candidate.name + ".stage.lock").is_file()
        or candidate.with_name(candidate.name + ".staging").is_dir()
    )


def _staging_dirs() -> list[tuple[Path, Path]]:
    """Return ``(staging, destination)`` pairs under the managed root."""
    root = models_home() / "managed"
    result: list[tuple[Path, Path]] = []
    for family in _children(root):
        if not family.is_dir() or family.is_symlink():
            continue
        for child in _children(family):
            if child.is_dir() and child.name.endswith(".staging"):
                result.append((child, child.with_name(child.name.removesuffix(".staging"))))
    return result


def _protected_runtime_paths() -> tuple[Path, ...]:
    paths = {_runtime_path()}
    from daecore.daemon import runtime

    state = runtime.health()
    for candidate in (state.current_target, state.rollback_target):
        if candidate is not None:
            paths.add(Path(candidate).resolve())
    return tuple(sorted(paths, key=lambda value: os.path.normcase(str(value))))


def _parse_lease(
    path: Path,
) -> tuple[Path, tuple[tuple[Path, str], ...]] | None:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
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
    return runtime_path, tuple(records)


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


def _protection_state() -> tuple[set[Path], tuple[str, ...]]:
    protected: set[Path] = set()
    blockers: list[str] = []
    try:
        runtime_paths = _protected_runtime_paths()
    except Exception as exc:  # noqa: BLE001 - ambiguity must block deletion
        return set(), (
            "runtime current/rollback state could not be read; model collection "
            f"is blocked ({type(exc).__name__}: {exc})",
        )
    mandatory = set(runtime_paths)
    for runtime_path in runtime_paths:
        lease = _read_lease(runtime_path)
        if lease is None:
            blockers.append(
                f"runtime {runtime_path} has no valid model lease; run models prepare through that runtime"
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
                "`daecore models prepare` from each runtime sharing this model "
                "home, then remove this file only after confirming no installed "
                "runtime owns it"
            )
            continue
        runtime_path, lease = parsed
        if runtime_path in mandatory:
            continue
        posture = _runtime_path_posture(runtime_path)
        if posture is None:
            blockers.append(
                f"leased runtime path could not be inspected: {runtime_path}"
            )
            continue
        if posture is False:
            continue
        for bundle_path, manifest in lease:
            record = _bundle_record(bundle_path)
            if record is None or record.manifest_sha256.lower() != manifest:
                blockers.append(
                    f"runtime {runtime_path} references a missing or changed model bundle"
                )
                continue
            protected.add(bundle_path.resolve())
    return protected, tuple(blockers)


def record_runtime_lease(
    bundles,
    *,
    runtime_path: Path | str | None = None,
    preserve_existing: bool = False,
) -> Path:
    """Atomically bind this runtime to exact, already-ready bundle manifests.

    A degraded prepare can prove only the roles it reached. In that case
    ``preserve_existing`` carries forward still-present entries from this
    runtime's prior valid lease so a transient provider or probe fault cannot
    make the collector delete bytes the running process may still serve.
    """
    from daecore._version import __version__
    from daecore.inference.model.assets import bundle_ready

    subject = _runtime_path(runtime_path)
    rows_by_path: dict[str, str] = {}
    for bundle in bundles:
        if not bundle_ready(bundle):
            raise RuntimeError(f"cannot lease an unverified model bundle: {bundle.dir()}")
        record = _bundle_record(bundle.dir())
        if record is None:
            raise RuntimeError(
                f"cannot lease a model bundle without current ownership metadata: {bundle.dir()}"
            )
        relative = _managed_relative(record.path)
        rows_by_path[relative] = record.manifest_sha256
    target = _lease_path(subject)
    with _cache_guard():
        if preserve_existing:
            existing = _read_lease(subject)
            try:
                target.stat()
                prior_exists = True
            except FileNotFoundError:
                prior_exists = False
            except OSError as exc:
                raise RuntimeError(
                    f"could not inspect the prior model runtime lease: {target}"
                ) from exc
            if prior_exists and existing is None:
                raise RuntimeError(
                    f"refusing to replace an invalid prior model runtime lease "
                    f"during degraded preparation: {target}"
                )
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
        payload = _self_seal(
            {
                "schema": _LEASE_SCHEMA,
                "runtime_path": str(subject),
                "runtime_version": str(__version__),
                "recorded_at": time.time(),
                "bundles": rows,
            }
        )
        target.parent.mkdir(parents=True, exist_ok=True)
        if not atomic_write_bytes(target, _canonical_bytes(payload)):
            raise RuntimeError(f"could not publish model runtime lease: {target}")
    return target


def _tree_size(path: Path) -> int:
    try:
        if Path(path).is_file():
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
        latest = path.stat().st_mtime
        for root, dirs, files in os.walk(path):
            for name in (*dirs, *files):
                with contextlib.suppress(OSError):
                    latest = max(latest, (Path(root) / name).stat().st_mtime)
    except OSError:
        return latest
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


def _inventory(now: float, grace: float) -> CacheInventory:
    from daecore.inference.model.blob_store import iter_blob_paths

    protected, blockers = _protection_state()
    records: list[BundleRecord] = []
    partial = 0
    logical = 0
    unique: dict[tuple[object, ...], int] = {}
    eligible = 0
    for path in _bundle_dirs():
        record = _bundle_record(path)
        if record is None:
            partial += 1
            if (
                not blockers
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
        if not blockers and path.resolve() not in protected and _old_enough(path, now, grace):
            eligible += size
    staging = sum(_tree_size(path) for path, _dest in _staging_dirs())
    blob_bytes = 0
    for path in iter_blob_paths():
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
        blockers=blockers,
    )


def inspect_model_cache(
    *,
    now: float | None = None,
    grace_seconds: float = MODEL_CACHE_GRACE_SECONDS,
) -> CacheInventory:
    """Read-only cache accounting; hashes no model payloads."""
    return _inventory(time.time() if now is None else now, grace_seconds)


def _safe_tree_remove(path: Path, *, allowed_root: Path) -> int:
    target = Path(path)
    root = Path(allowed_root).resolve()
    try:
        resolved = target.resolve()
        resolved.relative_to(root)
    except (OSError, ValueError) as exc:
        raise RuntimeError(f"refusing model-cache deletion outside {root}: {target}") from exc
    if resolved == root or target.is_symlink():
        raise RuntimeError(f"refusing unsafe model-cache deletion: {target}")
    size = _tree_size(target)
    temporary = target.with_name(f".{target.name}.gc-{uuid.uuid4().hex}")
    target.rename(temporary)
    try:
        shutil.rmtree(temporary)
    except Exception:
        if temporary.exists() and not target.exists():
            with contextlib.suppress(OSError):
                temporary.rename(target)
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
    if resolved == root or target.is_symlink() or not target.is_file():
        raise RuntimeError(f"refusing unsafe model-cache file deletion: {target}")
    size = target.stat().st_size
    temporary = target.with_name(f".{target.name}.gc-{uuid.uuid4().hex}")
    target.rename(temporary)
    try:
        temporary.unlink()
    except Exception:
        if temporary.exists() and not target.exists():
            with contextlib.suppress(OSError):
                temporary.rename(target)
        raise
    return size


def _append_audit(kind: str, path: Path, size: int, reason: str) -> None:
    from daecore.observability.rotate import serialized_path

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


def collect_model_cache(
    *,
    now: float | None = None,
    grace_seconds: float = MODEL_CACHE_GRACE_SECONDS,
) -> CacheCollectionReport:
    """Collect safely unreferenced model bundles, scratch, and shared blobs.

    Collection is best-effort per candidate.  A runtime-reference ambiguity
    blocks complete-bundle deletion but never turns prepared models into a
    failed state.  Every successful deletion is appended to the ordinary
    content-free prune audit.
    """
    from daecore.inference.model.assets import (
        ModelStageBusy,
        model_stage_lock,
        read_only_model_home,
    )
    from daecore.inference.model.blob_store import (
        blob_guard,
        blob_receipt_path,
        iter_blob_paths,
    )

    if read_only_model_home():
        return CacheCollectionReport(blockers=("model home is read-only",))
    current_time = time.time() if now is None else now
    deleted_bundles = deleted_staging = deleted_blobs = deleted_leases = skipped = 0
    bundle_bytes = staging_bytes = blob_bytes = lease_bytes = 0
    errors: list[str] = []
    with _cache_guard():
        try:
            lease_files = _lease_files()
            gc_dirs = _gc_dirs()
            bundle_dirs = _bundle_dirs()
            staging_dirs = _staging_dirs()
        except ModelCacheScanError as exc:
            message = str(exc)
            return CacheCollectionReport(
                blockers=(message,),
                errors=(message,),
            )
        protected, blockers = _protection_state()
        for lease_path in lease_files:
            parsed = _parse_lease(lease_path)
            if parsed is None:
                continue
            runtime_path, _lease = parsed
            if _runtime_path_posture(runtime_path) is not False:
                continue
            if not _old_enough(lease_path, current_time, grace_seconds):
                continue
            try:
                removed = _safe_file_remove(
                    lease_path, allowed_root=models_home() / "leases"
                )
                deleted_leases += 1
                lease_bytes += removed
                _append_audit(
                    "model_runtime_lease",
                    lease_path,
                    removed,
                    "leased runtime path no longer exists after grace",
                )
            except Exception as exc:  # noqa: BLE001 - retain and continue
                skipped += 1
                errors.append(f"{lease_path}: {type(exc).__name__}: {exc}")
        for residue in gc_dirs:
            if not _old_enough(residue, current_time, grace_seconds):
                continue
            try:
                removed = _safe_tree_remove(
                    residue, allowed_root=models_home() / "managed"
                )
                deleted_staging += 1
                staging_bytes += removed
                _append_audit(
                    "model_gc_residue",
                    residue,
                    removed,
                    "interrupted rename-first collection exceeded grace",
                )
            except Exception as exc:  # noqa: BLE001
                skipped += 1
                errors.append(f"{residue}: {type(exc).__name__}: {exc}")
        if not blockers:
            for path in bundle_dirs:
                record = _bundle_record(path)
                if path.resolve() in protected:
                    continue
                if record is None and not _owned_partial_bundle(path):
                    continue
                if not _old_enough(path, current_time, grace_seconds):
                    continue
                try:
                    with model_stage_lock(path, wait=False):
                        # A lease may have landed since the first scan; lease
                        # publication shares the cache lock, so this is the
                        # final authoritative reference snapshot.
                        protected_now, blockers_now = _protection_state()
                        if blockers_now or path.resolve() in protected_now:
                            skipped += 1
                            continue
                        removed = _safe_tree_remove(
                            path, allowed_root=models_home() / "managed"
                        )
                    deleted_bundles += 1
                    bundle_bytes += removed
                    _append_audit(
                        "model_bundle",
                        path,
                        removed,
                        "outside every valid live-runtime lease after grace",
                    )
                except ModelStageBusy:
                    skipped += 1
                except Exception as exc:  # noqa: BLE001 - retain and continue
                    skipped += 1
                    errors.append(f"{path}: {type(exc).__name__}: {exc}")

            for staging, destination in staging_dirs:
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
                    _append_audit(
                        "model_staging",
                        staging,
                        removed,
                        "inactive resumable transfer exceeded grace",
                    )
                except ModelStageBusy:
                    skipped += 1
                except Exception as exc:  # noqa: BLE001 - retain and continue
                    skipped += 1
                    errors.append(f"{staging}: {type(exc).__name__}: {exc}")

        # Blobs are safe to remove only when every surviving complete bundle
        # has collector-readable v2 metadata. Acquire all candidate digest
        # lock stripes first, then re-scan bundle references ONCE: staging
        # must take the same stripe before a new sentinel can reference a
        # pooled blob, so the single scan is race-safe without O(blobs ×
        # bundles) I/O. One acquisition per prefix matters because the
        # in-process stripe locks are intentionally non-reentrant.
        try:
            surviving = [_bundle_record(path) for path in _bundle_dirs()]
        except ModelCacheScanError as exc:
            errors.append(str(exc))
            surviving = [None]
        unknown = any(record is None for record in surviving)
        if not unknown:
            referenced = {
                artifact.sha256
                for record in surviving
                if record is not None
                for artifact in record.artifacts
            }
            try:
                candidates = [
                    path for path in iter_blob_paths() if path.name not in referenced
                ]
            except OSError as exc:
                errors.append(f"model blob store could not be read: {exc}")
                candidates = []
            by_stripe: dict[str, list[Path]] = {}
            for path in candidates:
                by_stripe.setdefault(path.name[:2], []).append(path)
            with contextlib.ExitStack() as locks:
                locked: list[Path] = []
                for stripe in sorted(by_stripe):
                    paths = by_stripe[stripe]
                    try:
                        locks.enter_context(blob_guard(paths[0].name))
                        locked.extend(paths)
                    except Exception as exc:  # noqa: BLE001 - one busy blob is skipped
                        skipped += len(paths)
                        errors.append(
                            f"blob lock stripe {stripe}: "
                            f"{type(exc).__name__}: {exc}"
                        )
                try:
                    live_records = [_bundle_record(path) for path in _bundle_dirs()]
                except ModelCacheScanError as exc:
                    errors.append(str(exc))
                    live_records = [None]
                live_unknown = any(record is None for record in live_records)
                live = {
                    artifact.sha256
                    for record in live_records
                    if record is not None
                    for artifact in record.artifacts
                }
                if not live_unknown:
                    for path in locked:
                        digest = path.name
                        if digest in live:
                            skipped += 1
                            continue
                        try:
                            size = path.stat().st_size
                            path.unlink()
                            blob_receipt_path(digest).unlink(missing_ok=True)
                            deleted_blobs += 1
                            blob_bytes += size
                            _append_audit(
                                "model_blob",
                                path,
                                size,
                                "no surviving managed bundle references this digest",
                            )
                        except Exception as exc:  # noqa: BLE001 - retain and continue
                            skipped += 1
                            errors.append(f"{path}: {type(exc).__name__}: {exc}")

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
        blockers=blockers,
        errors=tuple(errors),
    )


__all__ = [
    "CacheCollectionReport",
    "CacheInventory",
    "MODEL_CACHE_GRACE_SECONDS",
    "collect_model_cache",
    "inspect_model_cache",
    "record_runtime_lease",
]
