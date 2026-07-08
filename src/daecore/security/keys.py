"""Master-key bootstrap and per-project key derivation for encryption at rest.

Resolves the operator master key from the configured keystore backend at
daemon startup (returning None when encryption at rest is disabled, and
refusing to proceed when it is required but no backend can deliver a key),
and derives deterministic per-project SQLCipher keys from that master via
HKDF-SHA256 with the project id as salt — so keys re-derive on restart
without persisting any intermediary. Key bytes live in process memory
only; nothing here writes key material to disk.
"""
from __future__ import annotations


def bootstrap_master_key(config) -> bytes | None:
    """Resolve the operator master key at daemon startup.

    Returns the raw 32-byte master key on success, or ``None`` when
    encryption-at-rest is disabled (the default until the operator opts
    in). Raises :class:`KeystoreUnavailableError` when encryption is
    enabled but no keystore backend can deliver a key — daemon must
    refuse to start in that branch.

    The returned bytes live in the daemon's process RSS only; they are
    NEVER written to disk by this function (the keychain entry is the
    only durable copy). Per-project keys derive lazily on first access
    via :func:`derive_project_key`.

    Separating this helper out of ``cmd_serve`` makes the test surface
    legible — test_serve_master_key_bootstrap.py exercises this directly
    rather than spinning up the whole daemon.
    """
    # Import the module (not the symbols) so monkeypatching
    # ``sqlcipher_keystore.resolve_key`` in tests intercepts the call —
    # ``from X import resolve_key`` would rebind the local name and
    # bypass the patch.
    from daecore.security import sqlcipher_keystore as _keystore

    required = _keystore.encryption_enabled(config=config)
    if not required:
        # Encryption-at-rest opt-out path: daemon starts with no master
        # key. JSONL backend remains the default; no SqlcipherBackend
        # is constructed.
        return None
    verdict = _keystore.resolve_key(
        config=config, encryption_required=required,
    )
    # resolve_key raises KeystoreUnavailableError on the machine-derived
    # tier when encryption is required and the operator has not enabled
    # the explicit weak override; let it propagate so cmd_serve fails
    # fast with the operator-visible message.
    if verdict.key is None:
        from daecore.security.sqlcipher_keystore import KeystoreUnavailableError
        raise KeystoreUnavailableError(
            'daemon refuses to start: keystore returned no key. '
            f'verdict.backend={verdict.backend.value}; '
            f'warning={verdict.warning!r}'
        )
    return verdict.key


def derive_project_key(master_key: bytes, project_id: str) -> bytes:
    """Derive a per-project SQLCipher key from the master via HKDF.

    Salt is the project id (ASCII bytes); info string pins the protocol
    version. Deterministic: same (master, project_id) pair always
    yields the same 32-byte project key, so the daemon can re-derive
    on restart without persisting any intermediary.
    """
    from cryptography.hazmat.primitives import hashes
    from cryptography.hazmat.primitives.kdf.hkdf import HKDF

    if not isinstance(master_key, bytes | bytearray):
        raise TypeError('master_key must be bytes-like')
    if len(master_key) != 32:
        raise ValueError(
            f'master_key must be 32 bytes; got {len(master_key)}'
        )
    if not project_id:
        raise ValueError('project_id must be a non-empty string')
    hkdf = HKDF(
        algorithm=hashes.SHA256(),
        length=32,
        salt=project_id.encode('utf-8'),
        info=b'daecore-ecs-project-key-v1',
    )
    return hkdf.derive(bytes(master_key))
