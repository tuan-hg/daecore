"""Cache coordination, directory discovery and physical retirement."""
from __future__ import annotations

import contextlib
import json
import os
import re
import shutil
import stat
import threading
import time
import uuid
from pathlib import Path

from daecore import file_probe, paths
from daecore.inference.model._locking import retry_exclusive

from ._types import (
    ModelCacheScanError,
)

_CACHE_LOCK_TIMEOUT = 60.0


_CACHE_LOCK_POLL = 0.05


_ADDRESSED_BUNDLE_RE = re.compile(r"^[0-9a-f]{12}-[0-9a-f]{12}(?:-private)?$")


_CACHE_THREAD_LOCK = threading.Lock()


def cache_lock_path(*, root: Path | None = None) -> Path:
    """The mutable coordination record, distinct from model payload authority."""
    return (paths.models_home() if root is None else root) / '.model-cache.lock'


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
    root = paths.models_home() / "leases"
    return tuple(
        path
        for path in _children(root)
        if file_probe.path_is_file(path) and not file_probe.path_is_symlink(path) and path.suffix == ".json"
    )


def _managed_directories():
    """Visit managed directories in the same deterministic scan order."""
    root = paths.models_home() / "managed"
    for family in _children(root):
        if not file_probe.path_is_dir(family) or file_probe.path_is_symlink(family):
            continue
        for child in _children(family):
            if file_probe.path_is_dir(child):
                yield child


def _bundle_dirs() -> list[Path]:
    return [child for child in _managed_directories()
            if not child.name.endswith('.staging')
            and not (child.name.startswith('.') and '.gc-' in child.name)]


def _gc_dirs() -> list[Path]:
    return [child for child in _managed_directories()
            if child.name.startswith('.') and '.gc-' in child.name]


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
    return [(child, child.with_name(child.name.removesuffix('.staging')))
            for child in _managed_directories() if child.name.endswith('.staging')]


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

    audit = paths.home() / "prune_audit.jsonl"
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
