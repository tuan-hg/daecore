"""Linux TPM2 backend — stable-contract scaffold (real impl deferred).

Real TPM2 integration via ``tpm2-pytss`` is sanctioned to ship at
+ECS entry. The current release ships the stable contract
surface (``seal_key`` / ``unseal_key`` / ``resolve_key``) so callers
in ``sqlcipher_keystore`` can route platform-specifically; the actual
TPM2 transport stays a no-op (returns ``None``) so the keystore chain
falls through to the OS keychain tier (libsecret via the ``keyring``
library) on Linux operator hosts.

See: DEC-14.15 — Linux TPM2 backend ships as a stable-contract scaffold
module; real implementation is deferred to +ECS entry.
Windows DPAPI wire-up ships as the operator's primary platform;
cross-platform parity remains +ECS scope.
"""
from __future__ import annotations


def seal_key(key: bytes) -> bytes | None:
    return None


def unseal_key(sealed_handle: bytes) -> bytes | None:
    return None


def resolve_key() -> bytes | None:
    return None


__all__ = ["resolve_key", "seal_key", "unseal_key"]
