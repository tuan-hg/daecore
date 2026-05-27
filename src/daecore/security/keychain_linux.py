"""Linux Secret Service keychain backend via keyring/libsecret."""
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
