"""Daemon-global encrypted meta-store at ``~/.daecore/meta.enc``.

Holds cross-project Archon state that the per-project ``store.enc``
tables cannot host because the events span every project:

  - cross-project Archon decision log (``archon_global``);
  - chain anchor reset records (``chain_anchors``);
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
from daecore.time_utils import format_time, utc_now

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

Pins the protocol version so a future v2 meta-store can derive a
different key from the same master without re-encrypting the v1 store.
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

    Holds Archon governance state that cannot be sharded per-project:
    chain anchors, transparency-log checkpoints, Merkle roots, and the
    cross-project decision log.

    Connection lifecycle mirrors :class:`SqlcipherBackend` — lazy open
    under a per-instance lock; reuses one connection across threads
    because SQLite WAL handles cross-thread access after open.
    """

    def __init__(self, home_dir: Path | str, meta_key: bytes):
        self.home_dir = Path(home_dir)
        self.store_path = self.home_dir / META_STORE_FILENAME
        self._key = bytes(meta_key)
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
            conn = open_encrypted_db(self.store_path, self._key)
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
                    # Interrupted first provisioning or an older additive
                    # schema: the DDL is idempotent, so heal in place and
                    # fail closed only on divergence the DDL cannot
                    # reconcile.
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

    # ------------------------------------------------------------------
    # archon_global — cross-project Archon decision log
    # ------------------------------------------------------------------

    @_requires_meta_effect(Effect.MUTATE)
    def append_archon_global(
        self,
        *,
        decision_id: str,
        kind: str,
        severity: str,
        payload: dict[str, Any],
        correlation_id: str | None = None,
        causality_parent_event_id: str | None = None,
        trigger_event_ids: list[str] | None = None,
        project_id: str | None = None,
        timestamp: str | None = None,
        prev_hash: str | None = None,
        row_hash: str | None = None,
    ) -> None:
        """Append one cross-project Archon decision.

        ``decision_id`` is the caller-supplied stable identifier per the
        ``AD-<uuid v4>`` convention.
        Duplicate ``decision_id`` raises ``sqlite3.IntegrityError`` via
        the UNIQUE constraint — caller decides whether to retry with a
        fresh id or treat the duplicate as a no-op (idempotent replay
        on daemon restart).

        ``prev_hash`` + ``row_hash`` are caller-provided to support the
        SHA chain — this writer does not compute them so the chain walker
        in ``archon/chain.py`` owns the hash protocol end-to-end.
        """
        conn = self._connection()
        ts = timestamp if timestamp is not None else format_time(utc_now())
        payload_json = json.dumps(payload, sort_keys=True)
        trigger_json = (
            json.dumps(list(trigger_event_ids), sort_keys=True)
            if trigger_event_ids is not None
            else None
        )
        try:
            conn.execute(
                'INSERT INTO archon_global ('
                'decision_id, timestamp, kind, severity, correlation_id, '
                'causality_parent_event_id, trigger_event_ids, project_id, '
                'payload, prev_hash, row_hash'
                ') VALUES (?,?,?,?,?,?,?,?,?,?,?)',
                (
                    decision_id, ts, kind, severity, correlation_id,
                    causality_parent_event_id, trigger_json, project_id,
                    payload_json, prev_hash, row_hash or '',
                ),
            )
            conn.commit()
        except Exception:
            conn.rollback()
            raise

    def read_archon_global(
        self,
        *,
        since: str | None = None,
        kind: str | None = None,
        correlation_id: str | None = None,
        limit: int | None = None,
    ) -> list[dict[str, Any]]:
        """Read cross-project Archon entries in chronological order."""
        conn = self._connection()
        clauses: list[str] = []
        params: list[Any] = []
        if since is not None:
            clauses.append('timestamp >= ?')
            params.append(since)
        if kind is not None:
            clauses.append('kind = ?')
            params.append(kind)
        if correlation_id is not None:
            clauses.append('correlation_id = ?')
            params.append(correlation_id)
        where = (' WHERE ' + ' AND '.join(clauses)) if clauses else ''
        sql = (
            'SELECT decision_id, timestamp, kind, severity, correlation_id, '
            'causality_parent_event_id, trigger_event_ids, project_id, '
            'payload, prev_hash, row_hash '
            f'FROM archon_global{where} ORDER BY id ASC'
        )
        if limit is not None:
            sql += ' LIMIT ?'
            params.append(limit)
        rows = conn.execute(sql, tuple(params)).fetchall()
        out: list[dict[str, Any]] = []
        for row in rows:
            trigger = (
                json.loads(row['trigger_event_ids'])
                if row['trigger_event_ids']
                else None
            )
            out.append({
                'decision_id': row['decision_id'],
                'timestamp': row['timestamp'],
                'kind': row['kind'],
                'severity': row['severity'],
                'correlation_id': row['correlation_id'],
                'causality_parent_event_id': row['causality_parent_event_id'],
                'trigger_event_ids': trigger,
                'project_id': row['project_id'],
                'payload': json.loads(row['payload']),
                'prev_hash': row['prev_hash'],
                'row_hash': row['row_hash'],
            })
        return out

    # ------------------------------------------------------------------
    # chain_anchors — segment boundary records
    # ------------------------------------------------------------------

    @_requires_meta_effect(Effect.MUTATE)
    def append_chain_anchor(
        self,
        *,
        anchor_id: str,
        reason: str,
        new_segment_id: str,
        prev_segment_id: str | None = None,
        operator_note: str | None = None,
        timestamp: str | None = None,
    ) -> None:
        conn = self._connection()
        ts = timestamp if timestamp is not None else format_time(utc_now())
        payload = {
            'anchor_id': anchor_id,
            'timestamp': ts,
            'reason': reason,
            'prev_segment_id': prev_segment_id,
            'new_segment_id': new_segment_id,
            'operator_note': operator_note,
        }
        try:
            conn.execute(
                'INSERT INTO chain_anchors ('
                'anchor_id, timestamp, reason, prev_segment_id, '
                'new_segment_id, operator_note, payload'
                ') VALUES (?,?,?,?,?,?,?)',
                (
                    anchor_id, ts, reason, prev_segment_id,
                    new_segment_id, operator_note,
                    json.dumps(payload, sort_keys=True),
                ),
            )
            conn.commit()
        except Exception:
            conn.rollback()
            raise

    def read_chain_anchors(
        self, *, since: str | None = None
    ) -> list[dict[str, Any]]:
        conn = self._connection()
        if since is not None:
            sql = (
                'SELECT payload FROM chain_anchors '
                'WHERE timestamp >= ? ORDER BY id ASC'
            )
            params: tuple = (since,)
        else:
            sql = 'SELECT payload FROM chain_anchors ORDER BY id ASC'
            params = ()
        return [
            json.loads(row['payload'])
            for row in conn.execute(sql, params).fetchall()
        ]

    # ------------------------------------------------------------------
    # checkpoints — signed transparency-log checkpoint records
    # ------------------------------------------------------------------

    @_requires_meta_effect(Effect.MUTATE)
    def append_checkpoint(
        self,
        *,
        checkpoint_id: str,
        segment_hashes: dict[str, str],
        signature: str,
        previous_checkpoint_hash: str | None = None,
        timestamp: str | None = None,
    ) -> None:
        """Append a signed checkpoint record.

        ``segment_hashes`` is a mapping of ``{source_segment_id: sha256_hex}``;
        the writer stores it as canonical JSON so the signature verifier
        can re-derive the signed message exactly. ``signature`` is an
        ed25519 signature over the canonical message; caller computes it.
        """
        conn = self._connection()
        ts = timestamp if timestamp is not None else format_time(utc_now())
        seg_json = json.dumps(segment_hashes, sort_keys=True)
        payload = {
            'checkpoint_id': checkpoint_id,
            'timestamp': ts,
            'segment_hashes': segment_hashes,
            'previous_checkpoint_hash': previous_checkpoint_hash,
            'signature': signature,
        }
        try:
            conn.execute(
                'INSERT INTO checkpoints ('
                'checkpoint_id, timestamp, segment_hashes_json, '
                'previous_checkpoint_hash, signature, payload'
                ') VALUES (?,?,?,?,?,?)',
                (
                    checkpoint_id, ts, seg_json,
                    previous_checkpoint_hash, signature,
                    json.dumps(payload, sort_keys=True),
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

    @_requires_meta_effect(Effect.MUTATE)
    def append_merkle_root(
        self,
        *,
        segment_id: str,
        source_table: str,
        row_count: int,
        merkle_root: str,
        project_id: str | None = None,
        leaf_strategy: str = 'sha256_row_hash',
        timestamp: str | None = None,
    ) -> None:
        conn = self._connection()
        ts = timestamp if timestamp is not None else format_time(utc_now())
        try:
            conn.execute(
                'INSERT INTO merkle_roots ('
                'segment_id, source_table, project_id, row_count, '
                'timestamp, merkle_root, leaf_strategy'
                ') VALUES (?,?,?,?,?,?,?)',
                (
                    segment_id, source_table, project_id,
                    int(row_count), ts, merkle_root, leaf_strategy,
                ),
            )
            conn.commit()
        except Exception:
            conn.rollback()
            raise

    @_requires_meta_effect(Effect.MUTATE)
    def replace_merkle_root(
        self,
        *,
        segment_id: str,
        source_table: str,
        row_count: int,
        merkle_root: str,
        project_id: str | None = None,
        timestamp: str | None = None,
    ) -> None:
        """Overwrite the stored root for an existing segment.

        ``merkle_roots`` is UNIQUE(segment_id); successive checkpoints over
        the same logical segment rewrite the same row with growing counts.
        The explicit method keeps the overwrite on the guarded writer
        surface instead of callers reaching through ``_connection()``.
        """
        conn = self._connection()
        ts = timestamp if timestamp is not None else format_time(utc_now())
        try:
            conn.execute(
                'UPDATE merkle_roots SET '
                'source_table = ?, project_id = ?, row_count = ?, '
                'timestamp = ?, merkle_root = ? '
                'WHERE segment_id = ?',
                (
                    source_table, project_id, int(row_count),
                    ts, merkle_root, segment_id,
                ),
            )
            conn.commit()
        except Exception:
            conn.rollback()
            raise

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

    def list_merkle_roots(
        self,
        *,
        source_table: str | None = None,
        project_id: str | None = None,
    ) -> list[dict[str, Any]]:
        conn = self._connection()
        clauses: list[str] = []
        params: list[Any] = []
        if source_table is not None:
            clauses.append('source_table = ?')
            params.append(source_table)
        if project_id is not None:
            clauses.append('project_id = ?')
            params.append(project_id)
        where = (' WHERE ' + ' AND '.join(clauses)) if clauses else ''
        sql = (
            'SELECT segment_id, source_table, project_id, row_count, '
            'timestamp, merkle_root, leaf_strategy '
            f'FROM merkle_roots{where} ORDER BY id ASC'
        )
        return [
            {
                'segment_id': row['segment_id'],
                'source_table': row['source_table'],
                'project_id': row['project_id'],
                'row_count': row['row_count'],
                'timestamp': row['timestamp'],
                'merkle_root': row['merkle_root'],
                'leaf_strategy': row['leaf_strategy'],
            }
            for row in conn.execute(sql, tuple(params)).fetchall()
        ]


def open_meta_store(home: Path | str, master_key: bytes) -> MetaStore:
    """Factory: derive the meta key + return an open MetaStore.

    Caller supplies the resolved master key from
    :func:`security.sqlcipher_keystore.resolve_key`. Use this rather
    than constructing :class:`MetaStore` directly so the HKDF derivation
    cannot diverge across call sites.
    """
    meta_key = derive_meta_key(master_key)
    return MetaStore(Path(home), meta_key)


__all__ = [
    'EncryptedDbUnavailable',
    'META_KEY_HKDF_INFO',
    'META_KEY_HKDF_SALT',
    'META_STORE_FILENAME',
    'MetaStore',
    'derive_meta_key',
    'open_meta_store',
]
