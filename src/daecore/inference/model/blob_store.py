"""Content-addressed storage for immutable managed-model payloads.

Bundle directories remain the serving interface.  This module only removes
duplicate bytes underneath them: a verified artifact is hard-linked into a
SHA-256 pool, and a later bundle may materialize the same immutable payload
from that pool without a network request or a byte copy.

Hard links are an optimization, never a requirement.  Filesystems that do not
support them keep the ordinary complete bundle and skip the pool; Daecore does
not create a second copied cache that would make disk use worse.  Every pool
entry has a stat-bound verification receipt.  A changed entry is re-hashed
before reuse, and publication/collection serialize on one bounded lock stripe.
"""
from __future__ import annotations

import contextlib
import hashlib
import json
import os
import re
import threading
import uuid
from collections.abc import Iterator
from pathlib import Path
from typing import IO

from daecore._atomic_file import atomic_write_bytes
from daecore.inference.model._file_identity import FileStamp, file_stamp
from daecore.inference.model._locking import retry_exclusive
from daecore.paths import models_home
from daecore.work import replace_file

_BLOB_RECEIPT_SCHEMA = "daecore.model-blob-verified.v2"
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
    minute is long enough to cover a concurrent link/publication operation;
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


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _receipt_bytes(
    sha256: str,
    size: int,
    stamp: FileStamp,
) -> bytes:
    return json.dumps(
        {
            "schema": _BLOB_RECEIPT_SCHEMA,
            "sha256": _digest(sha256),
            "bytes": int(size),
            "stamp": list(stamp),
        },
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")


def _write_receipt(
    sha256: str,
    size: int,
    stamp: FileStamp,
) -> bool:
    return atomic_write_bytes(
        blob_receipt_path(sha256),
        _receipt_bytes(sha256, size, stamp),
    )


def _verified_under_guard(sha256: str, size: int) -> bool:
    """Exact-or-stamp verification.  The caller holds ``blob_guard``."""

    digest = _digest(sha256)
    path = blob_path(digest)
    stamp = file_stamp(path)
    if stamp is None or stamp[2] != size:
        return False
    try:
        receipt = blob_receipt_path(digest).read_bytes()
    except OSError:
        receipt = b""
    if receipt == _receipt_bytes(digest, size, stamp):
        return True
    try:
        if _sha256(path) != digest:
            return False
    except OSError:
        return False
    after = file_stamp(path)
    if after is None or after != stamp:
        return False
    # The bytes are verified even when the optional receipt cannot be
    # refreshed. A later reuse will hash again rather than trusting stale
    # metadata; receipt persistence is an optimization, not content truth.
    _write_receipt(digest, size, stamp)
    return True


def remember_verified_artifact(
    path: Path,
    sha256: str,
    size: int,
    verified_stamp: FileStamp,
) -> bool:
    """Hard-link one already-verified bundle artifact into the blob pool.

    No digest is streamed here.  The staging engine has just proved ``path``;
    this function binds that proof to an unchanged inode before and after the
    link.  Failure is a clean ``False`` because the complete bundle remains
    authoritative and usable without this optimization.
    """

    digest = _digest(sha256)
    source = Path(path)
    # The caller supplies the stat identity observed immediately after it
    # streamed and verified the digest. Re-statting here without comparing to
    # that proof could bind ``sha256`` to replacement bytes that arrived in
    # the gap between verification and pool adoption.
    before = file_stamp(source)
    if before is None or before != verified_stamp or before[2] != size:
        return False
    try:
        with blob_guard(digest):
            if _verified_under_guard(digest, size):
                return True
            target = blob_path(digest)
            target.parent.mkdir(parents=True, exist_ok=True)
            temp = target.with_name(f".{target.name}.link-{uuid.uuid4().hex}")
            try:
                os.link(source, temp)
                if (
                    file_stamp(source) != verified_stamp
                    or not os.path.samefile(source, temp)
                ):
                    return False
                replace_file(temp, target)
                after = file_stamp(target)
                if after is None or after != verified_stamp:
                    return False
                return _write_receipt(digest, size, after)
            except OSError:
                return False
            finally:
                with contextlib.suppress(OSError):
                    temp.unlink()
    except (OSError, TimeoutError):
        return False


def materialize_verified_blob(sha256: str, size: int, target: Path) -> bool:
    """Hard-link a verified blob to ``target`` without copying or downloading.

    The link is created under a temporary name and atomically replaces the
    bundle file.  A stamp recheck closes the verification-to-link race.  On a
    filesystem without hard-link support this returns ``False`` and leaves the
    caller to use its ordinary download path.
    """

    digest = _digest(sha256)
    destination = Path(target)
    try:
        with blob_guard(digest):
            if not _verified_under_guard(digest, size):
                return False
            source = blob_path(digest)
            before = file_stamp(source)
            if before is None:
                return False
            destination.parent.mkdir(parents=True, exist_ok=True)
            temp = destination.with_name(
                f".{destination.name}.link-{uuid.uuid4().hex}"
            )
            try:
                os.link(source, temp)
                if file_stamp(source) != before or not os.path.samefile(source, temp):
                    return False
                replace_file(temp, destination)
            except OSError:
                return False
            finally:
                with contextlib.suppress(OSError):
                    temp.unlink()
            if (
                file_stamp(source) != before
                or not _same_file(source, destination)
            ):
                with contextlib.suppress(OSError):
                    destination.unlink()
                return False
            return True
    except (OSError, TimeoutError):
        return False


def _same_file(first: Path, second: Path) -> bool:
    try:
        return os.path.samefile(first, second)
    except OSError:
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

    A hard-killed publication can strand a hidden hard link or an atomic-write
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
