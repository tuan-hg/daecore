"""Windows OS-sealed storage for the installation master key.

Windows DPAPI (``CryptProtectData`` / ``CryptUnprotectData``) seals bytes to
the current user account. A different user on the same host, and any user on a
different host, cannot unseal them without the operator's account credentials.

This is operating-system sealed storage, not a hardware guarantee. Daecore
makes no TPM, Secure Enclave, or hardware-backed claim for it: the sealed blob
lives in an ordinary file, and its protection is exactly the protection Windows
gives the logged-on user's DPAPI master key.

The sealed file lives at ``<home>/.keystore/windows-dpapi.sealed``.
"""
from __future__ import annotations

import logging
import os
import secrets
import stat
from pathlib import Path

from daecore import file_probe
from daecore.file_read import read_bounded_regular
from daecore.security.key_material._records import (
    RecordPublicationError,
    _publish_bytes_no_clobber,
)

_LOG = logging.getLogger(__name__)

PROVIDER_ID = 'windows-dpapi'
DESCRIPTION = 'Windows OS-sealed storage (DPAPI, user-bound)'

KEY_BYTES = 32
DPAPI_DESCRIPTION = 'daecore-master-key'
SEALED_FILENAME = 'windows-dpapi.sealed'
MAX_SEALED_BYTES = 4 * 1024 * 1024


def _keystore_dir(home: Path | None = None) -> Path:
    from daecore.security.key_material._records import keystore_dir

    return keystore_dir(home)


def sealed_path(home: Path | None = None) -> Path:
    return _keystore_dir(home) / SEALED_FILENAME


def available() -> bool:
    """True when this platform can actually seal and unseal."""
    if os.name != 'nt':
        return False
    try:
        import win32crypt  # type: ignore # noqa: F401
    except ImportError:
        return False
    return True


def _dpapi_failures() -> tuple[type[BaseException], ...]:
    """The exception types a DPAPI call may raise for a non-programming failure.

    ``pywintypes.error`` is a direct ``Exception`` subclass, NOT an ``OSError``,
    so a corrupt or foreign-account sealed blob raises straight past the usual
    transport-error tuple. Naming it explicitly keeps the catch narrow while
    still letting an unreadable blob degrade to "no key" instead of crashing
    the caller.
    """
    try:
        import pywintypes  # type: ignore
    except ImportError:
        return (OSError, RuntimeError, ValueError)
    return (OSError, RuntimeError, ValueError, pywintypes.error)


def seal(key: bytes) -> bytes | None:
    """Seal raw key material; return the sealed blob or None on failure."""
    try:
        import win32crypt  # type: ignore
    except ImportError:
        return None
    try:
        return win32crypt.CryptProtectData(
            key, DPAPI_DESCRIPTION, None, None, None, 0,
        )
    except _dpapi_failures():
        return None


def unseal(sealed_blob: bytes) -> bytes | None:
    """Unseal DPAPI-sealed material; return the key or None on failure.

    A blob written by a different user account, a truncated file, or a
    corrupted one all return None so the caller can report an honest locked
    posture rather than propagating a platform exception.
    """
    try:
        import win32crypt  # type: ignore
    except ImportError:
        return None
    try:
        _description, key = win32crypt.CryptUnprotectData(
            sealed_blob, None, None, None, 0,
        )
        return bytes(key)
    except _dpapi_failures():
        return None


def _read_sealed(path: Path) -> bytes | None:
    try:
        blob = read_bounded_regular(path, max_bytes=MAX_SEALED_BYTES)
    except FileNotFoundError:
        return None
    except OSError:
        _LOG.warning(
            'windows-dpapi: cannot read the sealed file at %s', path,
        )
        return None
    key = unseal(blob)
    if key is None or len(key) != KEY_BYTES:
        _LOG.warning(
            'windows-dpapi: DPAPI unseal failed at %s (different user '
            'account, corrupt file, or pywin32 missing)',
            path,
        )
        return None
    return key


def read_sealed_file(path: Path) -> bytes | None:
    """Unseal one explicitly named recovery envelope without publishing it."""
    return _read_sealed(Path(path))


def get(*, home_id: str | None = None, home: Path | None = None) -> bytes | None:
    """Return this home's sealed master, or None. Never creates anything."""
    _ = home_id  # the home directory is this provider's namespace
    return _read_sealed(sealed_path(home))


def create(*, home_id: str | None = None, home: Path | None = None) -> bytes | None:
    """Mint, seal, and publish a fresh master. Returns None if sealing fails.

    Publication is no-clobber. If another process published first, this call
    returns the durable winner's bytes rather than material that exists only
    in this process.
    """
    _ = home_id
    path = sealed_path(home)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
    except OSError:
        _LOG.warning(
            'windows-dpapi: cannot create the keystore directory at %s',
            path.parent,
        )
        return None
    key = secrets.token_bytes(KEY_BYTES)
    blob = seal(key)
    if blob is None:
        _LOG.warning('windows-dpapi: DPAPI seal failed; no key was published')
        return None
    try:
        published = _publish_bytes_no_clobber(
            path, blob, label='Windows DPAPI-sealed master key',
        )
        if published:
            # Symbolic on Windows (NTFS uses ACLs), retained for mode-bit
            # parity when this adapter is exercised through a test double.
            try:
                os.chmod(path, stat.S_IRUSR | stat.S_IWUSR)
            except OSError:
                # Publication already succeeded. A mode-bit adjustment is not
                # authority to pretend the durable key disappeared and fall
                # through to a second provider; Windows custody is enforced by
                # the directory ACL and DPAPI itself.
                _LOG.warning(
                    'windows-dpapi: could not narrow symbolic mode bits on %s',
                    path,
                )
            return _read_sealed(path)
        return _read_sealed(path)
    except (OSError, RecordPublicationError):
        _LOG.warning('windows-dpapi: cannot persist the sealed file at %s', path)
        return None


def deletion_targets(*, home_id: str | None = None, home: Path | None = None):
    """The sealed file owned by this home, when present."""
    _ = home_id
    path = sealed_path(home)
    return (path,) if file_probe.path_exists(path) else ()


def delete(target: Path) -> str:
    """Remove one sealed file. Returns ``removed``, ``absent``, or ``failed``."""
    try:
        Path(target).unlink()
    except FileNotFoundError:
        return 'absent'
    except OSError:
        return 'failed'
    return 'removed'


__all__ = [
    'DESCRIPTION',
    'KEY_BYTES',
    'PROVIDER_ID',
    'SEALED_FILENAME',
    'available',
    'create',
    'delete',
    'deletion_targets',
    'get',
    'read_sealed_file',
    'seal',
    'sealed_path',
    'unseal',
]
