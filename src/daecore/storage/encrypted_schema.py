"""Canonical-table DDL for the per-project encrypted store (``store.enc``).

Schema mirrors the JSONL artifacts the SqlcipherBackend replaces:

  - ``records``      ← ``records.jsonl``  (schema_version 2 multi-axis)
  - ``events``       ← ``events.jsonl``
  - ``edges``        ← ``edges.jsonl``
  - ``memory_source_bindings`` ← ``bindings.jsonl``  (Memory Anchors)
  - ``conversations``← ``conversations.jsonl``
  - ``archon_per_project`` ← ``archon-supplement.jsonl``

Hybrid column design (per advisor 2026-05-26): explicit columns for the
multi-axis schema-v2 record fields so ``PRAGMA table_info`` matches the
``MemoryRecord`` dataclass coordinates, PLUS a ``payload`` JSON column
that round-trips the entire ``to_dict()`` form. The explicit columns are
indexed and queryable; the payload is the source of truth for
deserialization. Events and edges use the same hybrid pattern.

The DDL is idempotent — every CREATE uses ``IF NOT EXISTS`` so callers
can re-run ``init_encrypted_schema`` on every connection open without
clobbering existing data. Schema version is written under the
``daecore_meta`` key/value table for forward-compat detection by future
clusters (migrate, doctor).
"""
from __future__ import annotations

from typing import Any

ENCRYPTED_SCHEMA_VERSION = 2
"""Schema-version stamp written to ``daecore_meta`` on first init.

Bump when columns are added or removed. Future clusters use this to
gate destructive migrations vs no-op opens.

Version history:
  1 — initial multi-axis schema (records, events, edges, bindings,
      conversations, archon_per_project).
  2 — adds procedural_rule_stats for salience firing counters.
"""

# Records table — mirrors MemoryRecord (schema_version 2 multi-axis).
# Explicit columns cover every coordinate the engine queries by; the
# payload column is the canonical serialization (used by from_dict()).
RECORDS_DDL = """
CREATE TABLE IF NOT EXISTS records (
    id                       TEXT PRIMARY KEY,
    content                  TEXT NOT NULL,
    tier                     TEXT NOT NULL,
    state                    TEXT NOT NULL,
    source                   TEXT,
    source_origin            TEXT,
    scope                    TEXT,
    confidence               REAL,
    strength                 REAL,
    base_half_life_hours     REAL,
    created_at               TEXT NOT NULL,
    updated_at               TEXT NOT NULL,
    last_activated_at        TEXT,
    recall_count             INTEGER NOT NULL DEFAULT 0,
    successful_use_count     INTEGER NOT NULL DEFAULT 0,
    validated_use_count      INTEGER NOT NULL DEFAULT 0,
    conflict_count           INTEGER NOT NULL DEFAULT 0,
    activation_count         INTEGER NOT NULL DEFAULT 0,
    superseded_by            TEXT,
    content_type             TEXT,
    epistemic_class          TEXT,
    lifecycle_state          TEXT,
    validation_status        TEXT,
    action_vector            TEXT,
    memory_kind              TEXT,
    zone                     TEXT,
    valid_at                 TEXT,
    invalid_at               TEXT,
    observed_at              TEXT,
    superseded_at            TEXT,
    schema_version           INTEGER NOT NULL,
    payload                  TEXT NOT NULL
)
"""

EVENTS_DDL = """
CREATE TABLE IF NOT EXISTS events (
    rowid                INTEGER PRIMARY KEY AUTOINCREMENT,
    record_id            TEXT NOT NULL,
    event_type           TEXT NOT NULL,
    created_at           TEXT NOT NULL,
    reason               TEXT,
    delta_strength       REAL,
    half_life_multiplier REAL,
    schema_version       INTEGER NOT NULL,
    payload              TEXT NOT NULL
)
"""

EDGES_DDL = """
CREATE TABLE IF NOT EXISTS edges (
    id                INTEGER PRIMARY KEY,
    edge_id           TEXT NOT NULL UNIQUE,
    source_id         TEXT NOT NULL,
    target_id         TEXT NOT NULL,
    edge_type         TEXT NOT NULL,
    weight            REAL NOT NULL,
    activation_count  INTEGER NOT NULL,
    created_at        TEXT NOT NULL,
    updated_at        TEXT NOT NULL,
    last_activated_at TEXT,
    schema_version    INTEGER NOT NULL,
    payload           TEXT NOT NULL
)
"""

# Memory Anchors bindings table — schema follows raw_locator_ref
# boundary discipline. Columns are the agent-facing projection;
# payload preserves the raw_locator_ref + provider metadata for the
# daemon-internal scope.
BINDINGS_DDL = """
CREATE TABLE IF NOT EXISTS memory_source_bindings (
    binding_id     TEXT PRIMARY KEY,
    record_id      TEXT NOT NULL,
    source_path    TEXT NOT NULL,
    provider       TEXT,
    created_at     TEXT NOT NULL,
    updated_at     TEXT NOT NULL,
    schema_version INTEGER NOT NULL,
    payload        TEXT NOT NULL
)
"""

CONVERSATIONS_DDL = """
CREATE TABLE IF NOT EXISTS conversations (
    conversation_id TEXT PRIMARY KEY,
    created_at      TEXT NOT NULL,
    updated_at      TEXT NOT NULL,
    schema_version  INTEGER NOT NULL,
    payload         TEXT NOT NULL
)
"""

# Per-project archon log table — minimal schema.
# The cross-project archon.jsonl stays plaintext-encrypted-via-Fernet;
# only the per-project supplement lives in store.enc.
ARCHON_PER_PROJECT_DDL = """
CREATE TABLE IF NOT EXISTS archon_per_project (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp  TEXT NOT NULL,
    kind       TEXT NOT NULL,
    payload    TEXT NOT NULL
)
"""

# Per-rule firing statistics — daemon-internal bookkeeping for the salience
# efferent path. Written exclusively through the exempt-append channel on
# SqlcipherBackend; never mutated by MCP tools or MemoryStore.
#
# Columns intentionally version-scoped by project_id so a future store
# cutover can partition reads without drifting on stale cross-project rows.
# The learning-loop columns (grounded_count, ignored_count, corrected_count)
# exist structurally in v1 but stay 0 until the Periodic Feedback slot
# supplies RFDP signal. Per-session firing state (fires-this-session, cooldown,
# token budget) is intentionally NOT persisted here: the daemon is a singleton
# serving concurrent sessions, so a shared per-rule column would clobber across
# them. Session-scoped counters live in-memory in the salience engine keyed by
# session_id; this table holds only the cross-session learning signal.
PROCEDURAL_RULE_STATS_DDL = """
CREATE TABLE IF NOT EXISTS procedural_rule_stats (
    rule_id              TEXT PRIMARY KEY,
    project_id           TEXT,
    fire_count_lifetime  INTEGER NOT NULL DEFAULT 0,
    grounded_count       INTEGER NOT NULL DEFAULT 0,
    ignored_count        INTEGER NOT NULL DEFAULT 0,
    corrected_count      INTEGER NOT NULL DEFAULT 0,
    last_fired_at        TEXT,
    last_grounded_at     TEXT
)
"""

META_DDL = """
CREATE TABLE IF NOT EXISTS daecore_meta (
    key   TEXT PRIMARY KEY,
    value TEXT
)
"""

# Indexes for the access patterns the engine + forget protocol use:
#   - records: PK is id; also scan by lifecycle_state for active-set queries
#   - events: record_id is the chain anchor; created_at for time-ordered scan
#   - edges: source_id / target_id for adjacency lookup
INDEX_DDL = [
    'CREATE INDEX IF NOT EXISTS idx_records_lifecycle_state ON records(lifecycle_state)',
    'CREATE INDEX IF NOT EXISTS idx_records_state ON records(state)',
    'CREATE INDEX IF NOT EXISTS idx_events_record_id ON events(record_id)',
    'CREATE INDEX IF NOT EXISTS idx_events_created_at ON events(created_at)',
    'CREATE INDEX IF NOT EXISTS idx_edges_source_id ON edges(source_id)',
    'CREATE INDEX IF NOT EXISTS idx_edges_target_id ON edges(target_id)',
    'CREATE INDEX IF NOT EXISTS idx_bindings_record_id ON memory_source_bindings(record_id)',
    'CREATE INDEX IF NOT EXISTS idx_bindings_source_path ON memory_source_bindings(source_path)',
    'CREATE INDEX IF NOT EXISTS idx_archon_per_project_timestamp ON archon_per_project(timestamp)',
    # Partial UNIQUE expression index on the JSON-extracted decision_id
    # enforces per-project audit idempotency at the storage layer —
    # matches the archon_global.decision_id UNIQUE column. Partial form
    # (WHERE decision_id IS NOT NULL) lets legacy rows without an
    # `_archon_meta.decision_id` field still write; new rows that DO
    # carry one cannot duplicate.
    'CREATE UNIQUE INDEX IF NOT EXISTS idx_archon_per_project_decision_id '
    "ON archon_per_project(json_extract(payload, '$._archon_meta.decision_id')) "
    "WHERE json_extract(payload, '$._archon_meta.decision_id') IS NOT NULL",
]


def init_encrypted_schema(conn: Any) -> None:
    """Create all encrypted-store tables idempotently.

    Safe to call on every connection open; CREATE IF NOT EXISTS lets
    re-runs no-op. Writes the schema-version metadata on every call so
    a freshly-initialized store always reports the current shape.
    """
    cur = conn.cursor()
    cur.execute(RECORDS_DDL)
    cur.execute(EVENTS_DDL)
    cur.execute(EDGES_DDL)
    cur.execute(BINDINGS_DDL)
    cur.execute(CONVERSATIONS_DDL)
    cur.execute(ARCHON_PER_PROJECT_DDL)
    cur.execute(PROCEDURAL_RULE_STATS_DDL)
    cur.execute(META_DDL)
    for stmt in INDEX_DDL:
        cur.execute(stmt)
    # Schema version stamp — advance to the current version on upgrade (the
    # tables self-heal to the current shape on every open, so the stamp must
    # follow), but never downgrade a store written by a newer runtime. The
    # conditional UPDATE keeps forward-compat detection intact: a stored
    # version higher than ENCRYPTED_SCHEMA_VERSION is preserved so the caller
    # can read the row and warn. A plain INSERT OR IGNORE would strand a
    # pre-existing store at its old stamp after a self-heal, surfacing as a
    # permanent, unclearable doctor drift WARN.
    #
    # Caveat: advancing the stamp on open is correct only for ADDITIVE changes
    # (a new table, which CREATE TABLE IF NOT EXISTS self-heals). A future
    # version that alters an EXISTING table's columns needs a real migration —
    # CREATE IF NOT EXISTS is a no-op on shape, so the stamp would advance
    # without the data actually migrating.
    cur.execute(
        '''
        INSERT INTO daecore_meta(key, value) VALUES (?, ?)
        ON CONFLICT(key) DO UPDATE SET value = excluded.value
            WHERE CAST(excluded.value AS INTEGER) > CAST(daecore_meta.value AS INTEGER)
        ''',
        ('encrypted_schema_version', str(ENCRYPTED_SCHEMA_VERSION)),
    )
    conn.commit()


__all__ = [
    'ARCHON_PER_PROJECT_DDL',
    'BINDINGS_DDL',
    'CONVERSATIONS_DDL',
    'EDGES_DDL',
    'ENCRYPTED_SCHEMA_VERSION',
    'EVENTS_DDL',
    'INDEX_DDL',
    'META_DDL',
    'PROCEDURAL_RULE_STATS_DDL',
    'RECORDS_DDL',
    'init_encrypted_schema',
]
