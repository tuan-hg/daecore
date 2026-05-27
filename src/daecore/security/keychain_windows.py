"""Windows Credential Manager keychain backend via keyring."""
from daecore.security.keychain_common import (
    KEYCHAIN_ACCOUNT_AUDIT_VAULT,
    KEYCHAIN_ACCOUNT_MAIN,
    KEYCHAIN_ACCOUNT_RECOVERY,
    KeychainResult,
    resolve_key,
)

__all__ = [
    "KEYCHAIN_ACCOUNT_AUDIT_VAULT",
    "KEYCHAIN_ACCOUNT_MAIN",
    "KEYCHAIN_ACCOUNT_RECOVERY",
    "KeychainResult",
    "resolve_key",
]
