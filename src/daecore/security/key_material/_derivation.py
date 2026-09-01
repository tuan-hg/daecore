"""HKDF-SHA256 derivation of every named domain key.

One core validates the master and produces 32 bytes; each domain pins its own
salt and info label so two domains can never collide. Derivation is
deterministic, so every process re-derives the same domain key from the same
master without persisting an intermediary.
"""
from __future__ import annotations

META_KEY_HKDF_SALT = b'meta-store'
"""Salt for the daemon-global meta store."""

META_KEY_HKDF_INFO = b'daecore-archon-meta-key-v1'
"""Info label for the daemon-global meta store. The historical spelling is
part of the cryptographic domain: changing it would make the existing
``meta.enc`` unreadable."""

MEMORY_STORE_PROJECT_ID = 'default'
"""Fixed project-key input for the installation-global memory store.

The sole installation was encrypted under the historical ``project_id`` axis.
Keeping that exact domain avoids a pointless rekey now that per-project
routing is retired: the input is an implementation constant, never a
caller-selected axis.
"""


def _derive_key32(master_key: bytes, *, salt: bytes, info: bytes) -> bytes:
    """Validate the master and derive 32 bytes for one domain."""
    from cryptography.hazmat.primitives import hashes
    from cryptography.hazmat.primitives.kdf.hkdf import HKDF

    if not isinstance(master_key, bytes | bytearray):
        raise TypeError('master_key must be bytes-like')
    if len(master_key) != 32:
        raise ValueError(f'master_key must be 32 bytes; got {len(master_key)}')
    return HKDF(
        algorithm=hashes.SHA256(),
        length=32,
        salt=salt,
        info=info,
    ).derive(bytes(master_key))


def derive_project_key(master_key: bytes, project_id: str) -> bytes:
    """Derive a per-workspace SQLCipher key. Salt is the workspace id."""
    if not project_id:
        raise ValueError('project_id must be a non-empty string')
    return _derive_key32(
        master_key,
        salt=project_id.encode('utf-8'),
        info=b'daecore-ecs-project-key-v1',
    )


def derive_memory_key(master_key: bytes) -> bytes:
    """Derive the installation-global generated-memory store key."""
    return derive_project_key(master_key, MEMORY_STORE_PROJECT_ID)


def derive_meta_key(master_key: bytes) -> bytes:
    """Derive the daemon-global meta-store key.

    The meta store holds assurance state that cannot be sharded per
    workspace — the encrypted ledger, its projections, recovery state, and
    cryptographic checkpoints — so it gets its own domain.
    """
    return _derive_key32(
        master_key,
        salt=META_KEY_HKDF_SALT,
        info=META_KEY_HKDF_INFO,
    )


def derive_index_key(master_key: bytes) -> bytes:
    """Derive the installation-global retrieval-index key.

    The global index spans every corpus workspace and every projected memory
    store, so it must not reuse any per-workspace key.
    """
    return _derive_key32(
        master_key,
        salt=b'daecore-installation-global-index-v1',
        info=b'daecore-ecs-retrieval-index-key-v1',
    )


def derive_delivery_receipt_key(master_key: bytes) -> bytes:
    """Derive the installation-local delivery-receipt sealing key.

    A delivery receipt is a self-contained sealed token carrying the query
    text, delivered identities, and ranks, so the acknowledgement boundary
    settles without server-side pending state a restart would lose. That
    payload is content-bearing and gets its own domain — never a store key,
    never the telemetry key.
    """
    return _derive_key32(
        master_key,
        salt=b'daecore-installation-delivery-receipts-v1',
        info=b'daecore-delivery-receipt-token-key-v1',
    )


def derive_erasure_ledger_key(master_key: bytes) -> bytes:
    """Derive the key encrypting the erasure ledger.

    The ledger records that owned memory was permanently erased. It must never
    share a key with the stores whose content it fences.
    """
    return _derive_key32(
        master_key,
        salt=b'daecore-installation-erasure-ledger-v1',
        info=b'daecore-erasure-ledger-store-key-v1',
    )


def derive_erasure_fingerprint_key(master_key: bytes) -> bytes:
    """Derive the keyed-fingerprint key for permanent erasure markers.

    Owned-memory identities are content-derived digests, so storing a raw
    identity would retain a directly reusable content hash. Markers store an
    HMAC under this installation-bound key instead: the ledger recognizes an
    erased identity it is shown, while the marker alone cannot be
    dictionary-tested or correlated across installations. Deliberately
    distinct from the ledger's at-rest key.
    """
    return _derive_key32(
        master_key,
        salt=b'daecore-installation-erasure-fingerprint-v1',
        info=b'daecore-erasure-marker-hmac-key-v1',
    )


def derive_telemetry_key(master_key: bytes) -> bytes:
    """Derive the content-bearing query-telemetry key.

    Query telemetry carries raw operator query text, so it gets its own
    domain: never a store key, never the index key.
    """
    return _derive_key32(
        master_key,
        salt=b'daecore-installation-telemetry-v1',
        info=b'daecore-telemetry-log-key-v1',
    )


def derive_transfer_key(master_key: bytes) -> bytes:
    """Derive the key protecting continuity-transfer private state.

    A receive request's TLS private key, its bound manifest, and the staged
    chunks are content-bearing and short-lived. They get their own domain so
    the request key can never be read with a store, index, or ledger key, and
    so the transfer key never leaves this installation.
    """
    return _derive_key32(
        master_key,
        salt=b'daecore-installation-transfer-v1',
        info=b'daecore-continuity-transfer-state-key-v1',
    )
