"""Windows DPAPI-backed sealed-storage backend (TPM-equivalent on Windows).

Windows DPAPI (``CryptProtectData`` / ``CryptUnprotectData``) is the
operator-grade sealed-storage primitive on Windows. The unseal key is
bound to the current user account and (when machine-scope flags are
omitted) cannot be recovered by a different user on the same host nor
on a different host without the operator account credentials. This is
the closest user-mode analog to TPM-sealed storage that ships in the
standard Windows runtime — pywin32 exposes it without requiring vendor
TPM SDKs.

Backend flow:

  - The 32-byte sealed master key lives at
    ``~/.daecore/.keystore/tpm-windows.sealed`` (resolved via
    :func:`daecore.paths.home`).
  - First :func:`resolve_key` call: generate 32 random bytes via
    ``secrets.token_bytes(32)``, seal via DPAPI, atomic-write to disk
    with restrictive mode bits, return the plaintext key.
  - Subsequent calls: read the sealed bytes, unseal via DPAPI, return
    the plaintext key.
  - Any failure (pywin32 missing, ACL denial, DPAPI decrypt error,
    corrupt file) returns ``None`` so the keystore chain falls through
    to the OS keychain tier.

Windows DPAPI wire-up ships as the operator's primary platform;
Linux TPM2 (``tpm2-pytss``) and macOS Secure Enclave
(``Security.framework``) backends remain stable-contract scaffolds,
with real implementations deferred to a later release.
"""
from __future__ import annotations

import logging
import os
import secrets
import stat
from pathlib import Path

from daecore.operations.context import require_operation_authority
from daecore.operations.contract import Authority, Effect
from daecore.paths import home as daecore_home

_LOG = logging.getLogger(__name__)

KEY_BYTES = 32
DPAPI_DESCRIPTION = "daecore-tpm"
SEALED_FILENAME = "tpm-windows.sealed"
KEYSTORE_SUBDIR = ".keystore"


def _sealed_path() -> Path:
    """Resolve the sealed-key file location.

    Module-level helper so tests can monkeypatch it to redirect the
    sealed file under ``tmp_path`` without colliding with the operator's
    real ``~/.daecore`` tree.
    """
    return daecore_home() / KEYSTORE_SUBDIR / SEALED_FILENAME


def seal_key(key: bytes) -> bytes | None:
    """Seal raw key material with DPAPI; return sealed blob or None.

    Returns ``None`` when pywin32 is unavailable or DPAPI surfaces a
    runtime error — keystore chain falls through to the next tier.
    """
    try:
        import win32crypt  # type: ignore
    except ImportError:
        return None
    try:
        return win32crypt.CryptProtectData(key, DPAPI_DESCRIPTION, None, None, None, 0)
    except (OSError, RuntimeError, ValueError):
        return None


def unseal_key(sealed_handle: bytes) -> bytes | None:
    """Unseal DPAPI-sealed key material; return plaintext key or None.

    Returns ``None`` on any failure (pywin32 missing, sealed blob
    corrupt, wrong user account) — keystore chain falls through.
    """
    try:
        import win32crypt  # type: ignore
    except ImportError:
        return None
    try:
        _description, key = win32crypt.CryptUnprotectData(sealed_handle, None, None, None, 0)
        return bytes(key)
    except (OSError, RuntimeError, ValueError):
        return None


def resolve_key(*, create: bool = True) -> bytes | None:
    """Resolve the Windows DPAPI-sealed master key (get-or-create).

    ``create=False`` is a GET-ONLY probe: an existing sealed file is unsealed,
    but a missing one yields ``None`` WITHOUT sealing a fresh key — so a
    read-only / diagnostic caller never provisions key material on disk.

    First call on a host creates a fresh sealed file; subsequent calls
    return the same unsealed key. On any failure (pywin32 missing,
    filesystem permission error, DPAPI decrypt error on a sealed file
    written under a different user account), returns ``None`` so the
    keystore chain falls through to the OS keychain tier.

    The sealed file is written atomically via a ``.tmp`` sidecar +
    ``os.replace`` to avoid leaving a half-written file on crash; a
    partial sealed file would unseal-fail on every subsequent call and
    silently demote the operator to the keychain tier forever.
    """
    if create:
        require_operation_authority(Authority.KEY_MATERIAL, Effect.MUTATE)
    sealed_path = _sealed_path()

    # Subsequent-call path: unseal existing sealed file.
    if sealed_path.exists():
        try:
            sealed_bytes = sealed_path.read_bytes()
        except OSError:
            _LOG.warning(
                "tpm-windows: cannot read sealed file at %s; falling through to next tier",
                sealed_path,
            )
            return None
        key = unseal_key(sealed_bytes)
        if key is None or len(key) != KEY_BYTES:
            _LOG.warning(
                "tpm-windows: DPAPI unseal failed (wrong user account, corrupt file, "
                "or pywin32 missing); falling through to next tier"
            )
            return None
        return key

    if not create:
        return None  # get-only probe: do not seal a fresh key on read

    # First-call path: generate, seal, atomic-write.
    try:
        sealed_path.parent.mkdir(parents=True, exist_ok=True)
    except OSError:
        _LOG.warning(
            "tpm-windows: cannot create keystore directory at %s; falling through to next tier",
            sealed_path.parent,
        )
        return None

    new_key = secrets.token_bytes(KEY_BYTES)
    sealed_bytes = seal_key(new_key)
    if sealed_bytes is None:
        _LOG.warning(
            "tpm-windows: DPAPI seal returned None (pywin32 missing or DPAPI error); "
            "falling through to next tier"
        )
        return None

    tmp_path = sealed_path.with_suffix(sealed_path.suffix + ".tmp")
    try:
        with open(tmp_path, "wb") as fh:
            fh.write(sealed_bytes)
            fh.flush()
            os.fsync(fh.fileno())
        # 0600 — owner-only read/write. Symbolic on Windows (NTFS ACLs
        # are not directly POSIX-modeled), but kept for cross-platform
        # parity.
        os.chmod(tmp_path, stat.S_IRUSR | stat.S_IWUSR)
        os.replace(tmp_path, sealed_path)
    except OSError:
        _LOG.warning(
            "tpm-windows: cannot persist sealed file at %s; falling through to next tier",
            sealed_path,
        )
        # Best-effort cleanup so a half-written tmp does not linger.
        try:
            if tmp_path.exists():
                tmp_path.unlink()
        except OSError:
            pass
        return None

    return new_key


__all__ = ["resolve_key", "seal_key", "unseal_key"]
