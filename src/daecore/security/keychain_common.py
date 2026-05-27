"""Shared optional-keyring helpers for platform keychain backends."""
from __future__ import annotations

import logging
import secrets
from dataclasses import dataclass

_LOG = logging.getLogger(__name__)

KEYCHAIN_SERVICE = "daecore"
KEYCHAIN_ACCOUNT_MAIN = "daecore.main"
KEYCHAIN_ACCOUNT_RECOVERY = "daecore.recovery"
KEYCHAIN_ACCOUNT_AUDIT_VAULT = "daecore.audit_vault"
KEY_BYTES = 32


@dataclass(frozen=True)
class KeychainResult:
    key: bytes
    created: bool


def resolve_key(account: str = KEYCHAIN_ACCOUNT_MAIN) -> KeychainResult | None:
    """Resolve or create a keyring-backed key.

    Returns ``None`` when the optional keyring backend is absent, the
    library import fails, or the underlying OS keychain raises a known
    runtime/OS error category (DBus failure on Linux, locked keychain
    on macOS, missing Credential Manager service on Windows). The
    keystore chain falls through to the next tier on ``None``; this backend emits
    a WARN-level log so the operator can see which tier was skipped.

    Exception narrowing: catch ``ImportError`` (library missing),
    ``RuntimeError`` (keyring library's own typed errors, e.g. no
    backend, locked store, ``PasswordSetError``), and ``OSError``
    (lower-level transport failures from libsecret / DPAPI / Security
    framework via the keyring bridge). Everything else is treated as a
    programming bug and re-raised so it surfaces in tests.
    """
    try:
        import keyring  # type: ignore
    except ImportError:
        _LOG.warning(
            "os-keychain (account=%s): 'keyring' library not installed; "
            "falling through to next tier",
            account,
        )
        return None
    try:
        existing = keyring.get_password(KEYCHAIN_SERVICE, account)
        if existing:
            return KeychainResult(bytes.fromhex(existing), created=False)
        key = secrets.token_bytes(KEY_BYTES)
        keyring.set_password(KEYCHAIN_SERVICE, account, key.hex())
        return KeychainResult(key, created=True)
    except (ImportError, RuntimeError, OSError, ValueError):
        # ValueError covers bytes.fromhex() on a malformed stored entry;
        # RuntimeError covers keyring's typed errors hierarchy; OSError
        # covers transport-layer failures. Narrowed so a programming
        # bug (e.g. AttributeError on wrong API shape) still raises.
        _LOG.warning(
            "os-keychain (account=%s): keyring backend unavailable "
            "(import / runtime / OS error); falling through to next tier",
            account,
        )
        return None


__all__ = [
    "KEYCHAIN_ACCOUNT_AUDIT_VAULT",
    "KEYCHAIN_ACCOUNT_MAIN",
    "KEYCHAIN_ACCOUNT_RECOVERY",
    "KEYCHAIN_SERVICE",
    "KeychainResult",
    "resolve_key",
]
