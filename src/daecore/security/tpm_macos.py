"""macOS Secure Enclave bridge — stable-contract scaffold (real impl deferred).

Real Secure Enclave integration via the ``Security.framework`` Python
bindings (Apple Silicon only; Intel Mac fallback to OS keychain) is
sanctioned to ship at +ECS entry. The current release ships the
stable contract surface (``seal_key`` / ``unseal_key`` /
``resolve_key``) so callers in ``sqlcipher_keystore`` can route
platform-specifically; the actual Secure Enclave transport stays a
no-op (returns ``None``) so the keystore chain falls through to the
OS keychain tier (Keychain Services via the ``keyring`` library) on
macOS operator hosts.

See: DEC-14.15 — macOS Secure Enclave backend ships as a stable-contract
scaffold module; real implementation is deferred to +ECS entry.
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
