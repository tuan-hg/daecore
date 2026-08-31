"""Daemon-global encrypted meta-store at ``~/.daecore/meta.enc``.

Holds encrypted installation-wide state that cannot live in a project store:

  - the hash-chained assurance ledger and current projections;
  - signed transparency-log checkpoints (``checkpoints``);
  - per-segment Merkle roots (``merkle_roots``).

The store is **master-key wrapped**: the daemon resolves the master via
:func:`security.sqlcipher_keystore.resolve_key`, derives a meta-store
key via HKDF (salt ``meta-store``, info pinned in this module), and
opens ``meta.enc`` with that derived key.  Per-project ``store.enc``
files use a different HKDF salt (the project id), so a leaked project
key never unlocks the meta-store and vice versa.
"""
from __future__ import annotations

import json
import threading
from functools import wraps
from pathlib import Path
from typing import Any

from daecore.operations.context import require_operation_authority
from daecore.operations.contract import Authority, Effect
from daecore.operations.registry import INTERNAL_OPERATION_TYPES
from daecore.storage.encrypted import EncryptedDbUnavailable, open_encrypted_db
from daecore.storage.encrypted_meta_schema import (
    EncryptedMetaSchemaMismatchError,
    init_encrypted_meta_schema,
    validate_encrypted_meta_schema,
)

META_STORE_FILENAME = 'meta.enc'
"""Filename for the daemon-global encrypted meta-store under ``~/.daecore/``."""

META_KEY_HKDF_SALT = b'meta-store'
"""HKDF salt for the meta-store key derivation.

Distinct from any project id so a leaked project key never collides
with the meta-store key.  Bytes literal is the entire salt; the info
string (below) further pins the protocol version.
"""

META_KEY_HKDF_INFO = b'daecore-archon-meta-key-v1'
"""HKDF info string for the meta-store key derivation.

This byte string is persisted cryptographic protocol, not public vocabulary.
It must remain unchanged for every v1 store; schema evolution is handled by
the encrypted meta-schema version instead of silently deriving a new key.
"""


_DIRECT_STORE_MUTATION = INTERNAL_OPERATION_TYPES["canonical-store-mutation"]


def _requires_meta_effect(effect: Effect):
    def decorate(method):
        @wraps(method)
        def guarded(*args, **kwargs):
            require_operation_authority(Authority.CANONICAL_STORE, effect)
            return method(*args, **kwargs)

        return guarded

    return decorate


def derive_meta_key(master_key: bytes) -> bytes:
    """Derive the meta-store SQLCipher key from the master via HKDF.

    Mirrors :func:`security.keys.derive_project_key` shape so the
    two derivations share a verifiable pattern.  Same master + same
    HKDF parameters yield the same 32-byte meta key, so the daemon can
    re-derive on restart without persisting any intermediary.
    """
    from cryptography.hazmat.primitives import hashes
    from cryptography.hazmat.primitives.kdf.hkdf import HKDF

    if not isinstance(master_key, bytes | bytearray):
        raise TypeError('master_key must be bytes-like')
    if len(master_key) != 32:
        raise ValueError(
            f'master_key must be 32 bytes; got {len(master_key)}'
        )
    hkdf = HKDF(
        algorithm=hashes.SHA256(),
        length=32,
        salt=META_KEY_HKDF_SALT,
        info=META_KEY_HKDF_INFO,
    )
    return hkdf.derive(bytes(master_key))


class MetaStore:
    """Encrypted daemon-global meta-store.

    Holds assurance state that cannot be sharded per project: the encrypted
    ledger, its projections, recovery state, and cryptographic checkpoints.

    Connection lifecycle mirrors :class:`SqlcipherBackend` — lazy open
    under a per-instance lock; reuses one connection across threads
    because SQLite WAL handles cross-thread access after open.
    """

    def __init__(
        self,
        home_dir: Path | str,
        meta_key: bytes,
        *,
        allow_provision: bool = True,
        read_only: bool = False,
    ):
        self.home_dir = Path(home_dir)
        self.store_path = self.home_dir / META_STORE_FILENAME
        self._key = bytes(meta_key)
        self._read_only = bool(read_only)
        self._allow_provision = bool(allow_provision) and not self._read_only
        self._conn_lock = threading.RLock()
        self._conn: Any | None = None

    def _connection(self) -> Any:
        if self._conn is not None:
            return self._conn
        with self._conn_lock:
            if self._conn is not None:
                return self._conn
            from daecore.storage.fs_safety import StoreFsUnsafeError

            try:
                store_existed = self.store_path.exists()
            except OSError:
                store_existed = False
            if not store_existed:
                if not self._allow_provision:
                    raise FileNotFoundError(
                        f"encrypted meta-store does not exist: {self.store_path}"
                    )
                # Materializing an empty meta-store is provisioning, not a
                # user-data mutation: escalate through the registered
                # internal store-mutation coordinator so read-only
                # operations on a fresh home provision the empty schema
                # instead of crashing on the authority gate.
                from daecore.operations.runtime import domain_authority_scope

                with domain_authority_scope(
                    internal_operation_type=_DIRECT_STORE_MUTATION,
                    authority=Authority.CANONICAL_STORE,
                    effect=Effect.MUTATE,
                ):
                    self._conn = self._open_validated(
                        store_existed,
                        wrap_fs_error=StoreFsUnsafeError,
                    )
            else:
                self._conn = self._open_validated(
                    store_existed,
                    wrap_fs_error=StoreFsUnsafeError,
                )
        return self._conn

    def _open_validated(self, store_existed: bool, *, wrap_fs_error) -> Any:
        """Open ``meta.enc`` and prove (or provision) the exact schema."""
        try:
            conn = open_encrypted_db(
                self.store_path,
                self._key,
                mode="recovery-ro" if self._read_only else "active",
            )
        except wrap_fs_error as exc:
            raise wrap_fs_error(
                f'Daecore meta-store write refused: {exc}'
            ) from exc
        try:
            if not store_existed:
                init_encrypted_meta_schema(conn)
            else:
                try:
                    validate_encrypted_meta_schema(conn)
                except EncryptedMetaSchemaMismatchError:
                    # A crash during the first provisioning transaction can
                    # leave a valid encrypted SQLite container with no schema.
                    # Retry only that exact zero-state. Stale versions and
                    # partial/divergent schemas remain hard refusals.
                    application_tables = {
                        str(row[0])
                        for row in conn.execute(
                            "SELECT name FROM sqlite_master "
                            "WHERE type='table' AND name NOT LIKE 'sqlite_%'"
                        ).fetchall()
                    }
                    if application_tables or not self._allow_provision:
                        raise
                    from daecore.operations.runtime import domain_authority_scope

                    with domain_authority_scope(
                        internal_operation_type=_DIRECT_STORE_MUTATION,
                        authority=Authority.CANONICAL_STORE,
                        effect=Effect.MUTATE,
                    ):
                        init_encrypted_meta_schema(conn)
                    validate_encrypted_meta_schema(conn)
        except Exception:
            conn.close()
            raise
        return conn

    def close(self) -> None:
        with self._conn_lock:
            if self._conn is not None:
                try:
                    self._conn.close()
                finally:
                    self._conn = None

    def assurance_ledger(self):
        """Return the neutral ledger bound to this encrypted store."""
        from daecore.assurance.ledger import AssuranceLedger

        return AssuranceLedger(self._connection, self._conn_lock)

    # ------------------------------------------------------------------
    # checkpoints — signed transparency-log checkpoint records
    # ------------------------------------------------------------------

    @_requires_meta_effect(Effect.MUTATE)
    def seal_assurance_checkpoint(
        self,
        *,
        checkpoint: dict[str, Any],
        row_count: int,
        merkle_root: str,
    ) -> None:
        """Commit one signed checkpoint and its exact Merkle boundary atomically."""
        timestamp = str(checkpoint["timestamp"])
        checkpoint_id = str(checkpoint["checkpoint_id"])
        segment_hashes = checkpoint["segment_hashes"]
        signature = str(checkpoint["signature"])
        previous = checkpoint.get("previous_checkpoint_hash")
        if not isinstance(segment_hashes, dict):
            raise TypeError("checkpoint segment_hashes must be a mapping")
        if int(row_count) <= 0 or segment_hashes.get("assurance_ledger") != merkle_root:
            raise ValueError("checkpoint and Merkle boundary do not agree")
        with self._conn_lock:
            conn = self._connection()
            try:
                conn.execute("BEGIN IMMEDIATE")
                conn.execute(
                    "INSERT INTO merkle_roots ("
                    "segment_id, source_table, project_id, row_count, "
                    "timestamp, merkle_root, leaf_strategy"
                    ") VALUES (?,?,?,?,?,?,?) "
                    "ON CONFLICT(segment_id) DO UPDATE SET "
                    "source_table=excluded.source_table, "
                    "project_id=excluded.project_id, "
                    "row_count=excluded.row_count, "
                    "timestamp=excluded.timestamp, "
                    "merkle_root=excluded.merkle_root, "
                    "leaf_strategy=excluded.leaf_strategy",
                    (
                        "assurance_ledger",
                        "assurance_ledger",
                        None,
                        int(row_count),
                        timestamp,
                        merkle_root,
                        "sha256_row_hash",
                    ),
                )
                conn.execute(
                    "INSERT INTO checkpoints ("
                    "checkpoint_id, timestamp, segment_hashes_json, "
                    "previous_checkpoint_hash, signature, payload"
                    ") VALUES (?,?,?,?,?,?)",
                    (
                        checkpoint_id,
                        timestamp,
                        json.dumps(segment_hashes, sort_keys=True),
                        previous,
                        signature,
                        json.dumps(checkpoint, sort_keys=True),
                    ),
                )
                conn.commit()
            except Exception:
                conn.rollback()
                raise

    def read_checkpoints(
        self,
        *,
        since: str | None = None,
        limit: int | None = None,
    ) -> list[dict[str, Any]]:
        conn = self._connection()
        if since is not None:
            sql = (
                'SELECT payload FROM checkpoints WHERE timestamp >= ? '
                'ORDER BY id ASC'
            )
            params: tuple = (since,)
        else:
            sql = 'SELECT payload FROM checkpoints ORDER BY id ASC'
            params = ()
        if limit is not None:
            sql += ' LIMIT ?'
            params = (*params, limit)
        return [
            json.loads(row['payload'])
            for row in conn.execute(sql, params).fetchall()
        ]

    def latest_checkpoint(self) -> dict[str, Any] | None:
        """Return the most-recent checkpoint or ``None`` when empty."""
        conn = self._connection()
        row = conn.execute(
            'SELECT payload FROM checkpoints ORDER BY id DESC LIMIT 1'
        ).fetchone()
        if row is None:
            return None
        return json.loads(row['payload'])

    # ------------------------------------------------------------------
    # merkle_roots — per-segment Merkle tree roots
    # ------------------------------------------------------------------

    def read_merkle_root(self, segment_id: str) -> dict[str, Any] | None:
        conn = self._connection()
        row = conn.execute(
            'SELECT segment_id, source_table, project_id, row_count, '
            'timestamp, merkle_root, leaf_strategy '
            'FROM merkle_roots WHERE segment_id = ?',
            (segment_id,),
        ).fetchone()
        if row is None:
            return None
        return {
            'segment_id': row['segment_id'],
            'source_table': row['source_table'],
            'project_id': row['project_id'],
            'row_count': row['row_count'],
            'timestamp': row['timestamp'],
            'merkle_root': row['merkle_root'],
            'leaf_strategy': row['leaf_strategy'],
        }


def open_meta_store(
    home: Path | str,
    master_key: bytes,
    *,
    allow_provision: bool = True,
    read_only: bool = False,
) -> MetaStore:
    """Factory: derive the meta key + return an open MetaStore.

    Caller supplies the resolved master key from
    :func:`security.sqlcipher_keystore.resolve_key`. Use this rather
    than constructing :class:`MetaStore` directly so the HKDF derivation
    cannot diverge across call sites.
    """
    meta_key = derive_meta_key(master_key)
    return MetaStore(
        Path(home),
        meta_key,
        allow_provision=allow_provision,
        read_only=read_only,
    )


__all__ = [
    'EncryptedDbUnavailable',
    'META_KEY_HKDF_INFO',
    'META_KEY_HKDF_SALT',
    'META_STORE_FILENAME',
    'MetaStore',
    'derive_meta_key',
    'open_meta_store',
]
