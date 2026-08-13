"""Byte-level custody of the configuration authority file.

Two concerns live here, both deliberately semantics-free:

- **Stable-save detection.** The daemon polls the active file once per
  second. A change is acted on only after two identical content-aware
  observations followed by a confirming read, so same-size/timestamp edits
  cannot disappear and write-in-place or torn saves keep reporting
  ``settling`` until the bytes hold still.
- **The recovery copy.** ``daecore.toml.last-valid`` holds the exact
  authored bytes (comments included) of the last fully validated save,
  replaced atomically. It is an exact recovery artifact, never a second
  configuration authority.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

from daecore._atomic_file import atomic_write_bytes


@dataclass(frozen=True)
class FileStamp:
    """Exact polled identity, including content and readability state."""

    exists: bool
    readable: bool = True
    st_mtime_ns: int = 0
    st_size: int = -1
    st_ctime_ns: int = 0
    st_ino: int = 0
    content_sha256: str = ''
    error_class: str = ''


def stamp(path: Path) -> FileStamp:
    try:
        before = path.stat()
    except FileNotFoundError:
        return FileStamp(exists=False)
    except OSError as exc:
        return FileStamp(
            exists=True, readable=False, error_class=type(exc).__name__,
        )
    try:
        payload = path.read_bytes()
        after = path.stat()
    except FileNotFoundError:
        return FileStamp(exists=False)
    except OSError as exc:
        return FileStamp(
            exists=True,
            readable=False,
            st_mtime_ns=before.st_mtime_ns,
            st_size=before.st_size,
            st_ctime_ns=before.st_ctime_ns,
            st_ino=before.st_ino,
            error_class=type(exc).__name__,
        )
    before_identity = (
        before.st_mtime_ns, before.st_size, before.st_ctime_ns, before.st_ino,
    )
    after_identity = (
        after.st_mtime_ns, after.st_size, after.st_ctime_ns, after.st_ino,
    )
    if before_identity != after_identity:
        return FileStamp(
            exists=True,
            readable=False,
            st_mtime_ns=after.st_mtime_ns,
            st_size=after.st_size,
            st_ctime_ns=after.st_ctime_ns,
            st_ino=after.st_ino,
            error_class='ChangedDuringRead',
        )
    return FileStamp(
        exists=True,
        st_mtime_ns=after.st_mtime_ns,
        st_size=after.st_size,
        st_ctime_ns=after.st_ctime_ns,
        st_ino=after.st_ino,
        content_sha256=hashlib.sha256(payload).hexdigest(),
    )


class StableSaveDetector:
    """Two-observation stability gate over one exact file identity.

    ``observe`` returns ``(state, payload)``:

    - ``('unchanged', None)`` — identity equals the applied baseline.
    - ``('settling', None)`` — a new identity has not held for two polls,
      or the confirming re-stat after the read saw fresh bytes.
    - ``('stable-change', bytes)`` — a new identity held still and the
      payload read is identity-consistent. Repeats until ``mark_applied``.
    - ``('stable-absent', None)`` — the file has been gone for two polls
      while the baseline says it should exist.
    - ``('stable-unreadable', None)`` — the path exists but cannot be read
      consistently for two polls. It must never be treated as deletion.

    The detector never applies anything itself; the caller reconciles and
    then fixes the new baseline with ``mark_applied``.
    """

    def __init__(self) -> None:
        self._applied: FileStamp | None = None
        self._pending: FileStamp | None = None

    def mark_applied(self, applied: FileStamp) -> None:
        self._applied = applied
        self._pending = None

    def observe(self, path: Path) -> tuple[str, bytes | None]:
        current = stamp(path)

        if self._applied is not None and current == self._applied:
            self._pending = None
            return ('unchanged', None)

        if self._pending is None or current != self._pending:
            self._pending = current
            return ('settling', None)

        # Second consecutive observation of the same new identity.
        if not current.exists:
            return ('stable-absent', None)
        if not current.readable:
            return ('stable-unreadable', None)

        try:
            payload = path.read_bytes()
        except OSError:
            self._pending = None
            return ('settling', None)
        confirm = stamp(path)
        if confirm != current:
            # A writer landed between the read and the confirming stat —
            # the payload cannot be trusted as a complete save.
            self._pending = confirm
            return ('settling', None)
        return ('stable-change', payload)


def update_recovery_copy(active_payload: bytes, recovery_path: Path) -> bool:
    """Publish the exact authored bytes as the recovery copy, atomically.

    Returns ``True`` when the copy changed on disk, ``False`` when it was
    already byte-identical (no rewrite, no mtime churn).
    """
    try:
        if recovery_path.read_bytes() == active_payload:
            return False
    except OSError:
        pass
    if not atomic_write_bytes(recovery_path, active_payload):
        raise OSError(f'could not publish configuration recovery copy {recovery_path}')
    return True


def read_recovery_copy(recovery_path: Path) -> bytes | None:
    try:
        return recovery_path.read_bytes()
    except OSError:
        return None


def restore_active_from_recovery(active_path: Path, recovery_path: Path) -> bool:
    """Atomically restore the active file from the recovery copy's bytes.

    The caller is responsible for validating the recovery payload FIRST
    (full parse plus registry cross-check) — this function only moves bytes.
    Returns ``False`` when no recovery copy exists.
    """
    payload = read_recovery_copy(recovery_path)
    if payload is None:
        return False
    if not atomic_write_bytes(active_path, payload):
        raise OSError(f'could not restore configuration authority {active_path}')
    return True
