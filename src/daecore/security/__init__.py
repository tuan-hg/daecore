"""Security primitives: keystore for at-rest encryption.

The encryption-at-rest flag is default-off (``DAECORE_ENCRYPT_AT_REST=0``).
The SQLCipher compatibility spike has a working ``sqlcipher3`` driver path;
the keystore and flag wiring are present before storage-side encryption is
implemented and enabled.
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
