"""Canonical-table DDL for the daemon-global encrypted meta-store (``meta.enc``).

Owns the cross-project tables that ``store.enc`` cannot host because they
span every project: chain anchors, transparency-log checkpoints, per-segment
Merkle roots, and the unified Archon decision log for events that lack a
project scope (chain genesis, breach acknowledge, daemon-revival,
schema-drift remediation, multi-project forget orchestration).

Kept distinct from :mod:`daecore.storage.encrypted_schema` (the per-project
schema) so the meta-store can evolve independently of the records/events/
edges tables that ``store.enc`` carries.

The DDL is idempotent — every CREATE uses ``IF NOT EXISTS`` so callers can
re-run :func:`init_encrypted_meta_schema` on every connection open without
clobbering existing data. Schema version is written under the
``daecore_meta`` key/value table for forward-compat detection.
"""
from __future__ import annotations

from typing import Any

ENCRYPTED_META_SCHEMA_VERSION = 1
"""Schema-version stamp written to ``daecore_meta`` on first init."""

# Cross-project Archon decision log.  Sister table to
# ``archon_per_project`` in store.enc; this one holds events that span
# projects (chain genesis, daemon-revival, breach acknowledge, schema-
# drift remediation) plus operator-initiated governance actions.
ARCHON_GLOBAL_DDL = """
CREATE TABLE IF NOT EXISTS archon_global (
    id                     INTEGER PRIMARY KEY AUTOINCREMENT,
    decision_id            TEXT NOT NULL UNIQUE,
    timestamp              TEXT NOT NULL,
    kind                   TEXT NOT NULL,
    severity               TEXT NOT NULL,
    correlation_id         TEXT,
    causality_parent_event_id TEXT,
    trigger_event_ids      TEXT,
    project_id             TEXT,
    payload                TEXT NOT NULL,
    prev_hash              TEXT,
    row_hash               TEXT NOT NULL
)
"""

# Chain anchor reset records. Each anchor legitimizes a new chain
# segment after a forget --all / breach-acknowledge / operator-driven
# recovery flow.
CHAIN_ANCHORS_DDL = """
CREATE TABLE IF NOT EXISTS chain_anchors (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    anchor_id       TEXT NOT NULL UNIQUE,
    timestamp       TEXT NOT NULL,
    reason          TEXT NOT NULL,
    prev_segment_id TEXT,
    new_segment_id  TEXT NOT NULL,
    operator_note   TEXT,
    payload         TEXT NOT NULL
)
"""

# Signed checkpoint records per observability.md research scrap §
# "Local transparency-log mechanics".  Each checkpoint commits a set of
# per-segment Merkle roots so the chain becomes cryptographically
# verifiable to an operator-controlled offline anchor.
CHECKPOINTS_DDL = """
CREATE TABLE IF NOT EXISTS checkpoints (
    id                       INTEGER PRIMARY KEY AUTOINCREMENT,
    checkpoint_id            TEXT NOT NULL UNIQUE,
    timestamp                TEXT NOT NULL,
    segment_hashes_json      TEXT NOT NULL,
    previous_checkpoint_hash TEXT,
    signature                TEXT NOT NULL,
    payload                  TEXT NOT NULL
)
"""

# Per-segment Merkle tree roots.  One row per (canonical-file segment).
# The Merkle tree itself is rebuilt deterministically from
# archon_per_project / archon_global / records rows; only the root is
# persisted here so inclusion proofs can be re-generated from the
# canonical rows + this anchor.
MERKLE_ROOTS_DDL = """
CREATE TABLE IF NOT EXISTS merkle_roots (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    segment_id    TEXT NOT NULL UNIQUE,
    source_table  TEXT NOT NULL,
    project_id    TEXT,
    row_count     INTEGER NOT NULL,
    timestamp     TEXT NOT NULL,
    merkle_root   TEXT NOT NULL,
    leaf_strategy TEXT NOT NULL DEFAULT 'sha256_row_hash'
)
"""

META_DDL = """
CREATE TABLE IF NOT EXISTS daecore_meta (
    key   TEXT PRIMARY KEY,
    value TEXT
)
"""

INDEX_DDL = [
    'CREATE INDEX IF NOT EXISTS idx_archon_global_timestamp ON archon_global(timestamp)',
    'CREATE INDEX IF NOT EXISTS idx_archon_global_kind ON archon_global(kind)',
    'CREATE INDEX IF NOT EXISTS idx_archon_global_correlation ON archon_global(correlation_id)',
    'CREATE INDEX IF NOT EXISTS idx_chain_anchors_timestamp ON chain_anchors(timestamp)',
    'CREATE INDEX IF NOT EXISTS idx_checkpoints_timestamp ON checkpoints(timestamp)',
    'CREATE INDEX IF NOT EXISTS idx_merkle_roots_source ON merkle_roots(source_table)',
    'CREATE INDEX IF NOT EXISTS idx_merkle_roots_project ON merkle_roots(project_id)',
]


def init_encrypted_meta_schema(conn: Any) -> None:
    """Create all meta-store tables idempotently."""
    cur = conn.cursor()
    cur.execute(ARCHON_GLOBAL_DDL)
    cur.execute(CHAIN_ANCHORS_DDL)
    cur.execute(CHECKPOINTS_DDL)
    cur.execute(MERKLE_ROOTS_DDL)
    cur.execute(META_DDL)
    for stmt in INDEX_DDL:
        cur.execute(stmt)
    cur.execute(
        'INSERT OR IGNORE INTO daecore_meta(key, value) VALUES (?, ?)',
        ('encrypted_meta_schema_version', str(ENCRYPTED_META_SCHEMA_VERSION)),
    )
    conn.commit()


__all__ = [
    'ARCHON_GLOBAL_DDL',
    'CHAIN_ANCHORS_DDL',
    'CHECKPOINTS_DDL',
    'ENCRYPTED_META_SCHEMA_VERSION',
    'INDEX_DDL',
    'MERKLE_ROOTS_DDL',
    'META_DDL',
    'init_encrypted_meta_schema',
]
