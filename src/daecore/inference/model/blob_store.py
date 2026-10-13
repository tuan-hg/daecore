"""Verified cache copies for managed models.

Serving bundles and pooled payloads have independent inodes. Every cache reuse
hashes the exact bytes copied into private serving storage. Earlier writable
verification receipts are retained only for collection of legacy residue.
"""
from __future__ import annotations

import contextlib
import os
import re
import threading
import uuid
from collections.abc import Iterator
from pathlib import Path
from typing import IO

from daecore.file_read import copy_bounded_regular
from daecore.inference.model._file_identity import FileStamp, file_stamp
from daecore.inference.model._locking import retry_exclusive
from daecore.paths import models_home
from daecore.private_files import control_directory
from daecore.work import replace_file

_BLOB_LOCK_TIMEOUT = 60.0
_BLOB_LOCK_POLL = 0.05
_LINK_RESIDUE_RE = re.compile(r"^\.([0-9a-f]{64})\.link-[0-9a-f]{32}$")
_ATOMIC_RESIDUE_RE = re.compile(
    r"^\.([0-9a-f]{64})\.verified\.json\.[^.]+\.tmp$"
)
_RECEIPT_RE = re.compile(r"^([0-9a-f]{64})\.verified\.json$")

_THREAD_LOCKS: dict[str, threading.Lock] = {}
_THREAD_LOCKS_GUARD = threading.Lock()


def blob_root() -> Path:
    return models_home() / "blobs" / "sha256"


def _digest(value: str) -> str:
    if not isinstance(value, str) or len(value) != 64:
        raise ValueError("model blob sha256 must contain 64 hexadecimal characters")
    try:
        int(value, 16)
    except ValueError as exc:
        raise ValueError(
            "model blob sha256 must contain 64 hexadecimal characters"
        ) from exc
    return value.lower()


def blob_path(sha256: str) -> Path:
    digest = _digest(sha256)
    return blob_root() / digest[:2] / digest


def blob_receipt_path(sha256: str) -> Path:
    path = blob_path(sha256)
    return path.with_name(path.name + ".verified.json")


def blob_lock_path(sha256: str) -> Path:
    digest = _digest(sha256)
    # A fixed 256-stripe lock set bounds lifecycle residue. The earlier
    # digest-specific files accumulated forever because deleting the path of a
    # just-released held-handle lock races a new opener onto a different inode.
    return models_home() / "blobs" / "locks" / f"{digest[:2]}.lock"


def _thread_lock(sha256: str) -> threading.Lock:
    digest = _digest(sha256)[:2]
    with _THREAD_LOCKS_GUARD:
        return _THREAD_LOCKS.setdefault(digest, threading.Lock())


@contextlib.contextmanager
def blob_guard(sha256: str) -> Iterator[IO]:
    """Serialize publication, reuse, and collection for one payload.

    A blocked cache optimization must not hang model preparation forever.  A
    minute bounds waiting for a concurrent copy/publication operation;
    callers may treat timeout as a cache miss and continue through the normal
    download path.
    """

    digest = _digest(sha256)
    timeout_message = f"model blob lock timed out: {blob_lock_path(digest)}"
    with retry_exclusive(
        blob_lock_path(digest),
        _thread_lock(digest),
        timeout=_BLOB_LOCK_TIMEOUT,
        poll=_BLOB_LOCK_POLL,
        contention_message=f"model blob lock held: {digest}",
        timeout_message=timeout_message,
    ) as handle:
        yield handle


def _copy_verified(source: Path, target: Path, digest: str, size: int) -> bool:
    before = file_stamp(source)
    if before is None or before[2] != size:
        return False
    target = target.absolute()
    try:
        with control_directory(target.parent, create=True, trusted=True) as parent:
            temporary = target.with_name(f".{target.name}.link-{uuid.uuid4().hex}")
            try:
                if copy_bounded_regular(source, temporary, max_bytes=size) != digest:
                    return False
                copied = file_stamp(temporary)
                if copied is None or copied[2] != size:
                    return False
                replace_file(temporary, target)
                return file_stamp(target) == copied
            finally:
                with contextlib.suppress(OSError):
                    os.unlink(temporary if os.name == 'nt' else temporary.name, dir_fd=parent)
    except OSError:
        return False


def remember_verified_artifact(path: Path, sha256: str, size: int, verified_stamp: FileStamp) -> bool:
    """Copy verified serving bytes into the cache without sharing mutable files."""
    digest = _digest(sha256)
    source = Path(path)
    if file_stamp(source) != verified_stamp:
        return False
    try:
        with blob_guard(digest):
            # Refresh even an existing pool object: an older pool entry can
            # still share an inode with an old serving bundle.
            return _copy_verified(source, blob_path(digest), digest, size)
    except (OSError, TimeoutError):
        return False


def materialize_verified_blob(sha256: str, size: int, target: Path) -> bool:
    """Copy and independently verify a cached artifact before publication."""
    digest = _digest(sha256)
    try:
        with blob_guard(digest):
            return _copy_verified(blob_path(digest), Path(target), digest, size)
    except (OSError, TimeoutError):
        return False


def _blob_prefixes() -> Iterator[Path]:
    root = blob_root()
    if not root.is_dir():
        return
    resolved_root = root.resolve()
    for prefix in sorted(root.iterdir()):
        if not prefix.is_dir() or prefix.is_symlink() or len(prefix.name) != 2:
            continue
        try:
            resolved = prefix.resolve()
            resolved.relative_to(resolved_root)
        except (OSError, ValueError):
            continue
        if resolved.parent == resolved_root:
            yield prefix


def iter_blob_paths() -> Iterator[Path]:
    for prefix in _blob_prefixes():
        for path in sorted(prefix.iterdir()):
            if (
                path.is_file()
                and not path.is_symlink()
                and len(path.name) == 64
                and path.name.startswith(prefix.name)
            ):
                try:
                    _digest(path.name)
                except ValueError:
                    continue
                yield path


def iter_blob_residue_paths() -> Iterator[tuple[Path, str]]:
    """Yield pool-side crash residue with the digest whose stripe owns it.

    A hard-killed publication can strand a private copy or an earlier hard link/atomic-write
    temporary. A receipt whose payload disappeared in a prior interrupted
    collection is residue too. Exact names keep unrelated operator files out
    of the collector.
    """

    for prefix in _blob_prefixes():
        for path in sorted(prefix.iterdir()):
            if not path.is_file() or path.is_symlink():
                continue
            match = _LINK_RESIDUE_RE.fullmatch(path.name)
            if match is None:
                match = _ATOMIC_RESIDUE_RE.fullmatch(path.name)
            if match is not None and match.group(1).startswith(prefix.name):
                yield path, match.group(1)
                continue
            receipt = _RECEIPT_RE.fullmatch(path.name)
            if (
                receipt is not None
                and receipt.group(1).startswith(prefix.name)
                and not blob_path(receipt.group(1)).is_file()
            ):
                yield path, receipt.group(1)


__all__ = [
    "blob_guard",
    "blob_lock_path",
    "blob_path",
    "blob_receipt_path",
    "blob_root",
    "iter_blob_paths",
    "iter_blob_residue_paths",
    "materialize_verified_blob",
    "remember_verified_artifact",
]
