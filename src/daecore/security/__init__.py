"""Security primitives for at-rest encryption.

Loaded configs default generated-memory storage to SQLCipher for fresh homes.
The low-level ``encryption_enabled()`` helper remains false when called without
a config or environment override so tests and legacy helper paths stay isolated.
"""

from daecore.security import (
    keychain_linux,
    keychain_macos,
    keychain_windows,
    tpm_linux,
    tpm_macos,
    tpm_windows,
)

__all__ = [
    "keychain_linux",
    "keychain_macos",
    "keychain_windows",
    "tpm_linux",
    "tpm_macos",
    "tpm_windows",
]
