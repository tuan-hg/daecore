"""Canonical-table DDL for the daemon-global encrypted meta-store (``meta.enc``).

Owns the installation-wide assurance ledger, its projections, and the
cryptographic proof tables that cannot live in a project store.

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

from daecore.operations.context import require_operation_authority
from daecore.operations.contract import Authority, Effect

ENCRYPTED_META_SCHEMA_VERSION = 4
"""Current daemon-global encrypted metadata schema version."""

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

# Signed checkpoint records for local transparency-log mechanics. Each
# checkpoint commits a set of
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

# Merkle roots over assurance-ledger checkpoint boundaries. The tree is
# rebuilt deterministically from encrypted ledger event hashes; only its root
# and covered row count are persisted.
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

ASSURANCE_LEDGER_DDL = """
CREATE TABLE IF NOT EXISTS assurance_ledger (
    sequence        INTEGER PRIMARY KEY,
    event_id        TEXT NOT NULL UNIQUE,
    schema_version  INTEGER NOT NULL,
    event_type      TEXT NOT NULL,
    timestamp       TEXT NOT NULL,
    correlation_id  TEXT NOT NULL,
    scope_ref       TEXT NOT NULL,
    payload         TEXT NOT NULL,
    prev_hash       TEXT NOT NULL,
    event_hash      TEXT NOT NULL UNIQUE
)
"""

ASSURANCE_HEARTBEAT_JOURNAL_DDL = """
CREATE TABLE IF NOT EXISTS assurance_heartbeat_journal (
    sequence             INTEGER PRIMARY KEY,
    health_id            TEXT NOT NULL,
    scope_ref            TEXT NOT NULL,
    provider_id          TEXT NOT NULL,
    evaluated_at         TEXT NOT NULL,
    base_ledger_sequence INTEGER NOT NULL,
    payload              TEXT NOT NULL,
    prev_hash            TEXT NOT NULL,
    heartbeat_hash       TEXT NOT NULL UNIQUE
)
"""

ASSURANCE_MONITOR_STATE_DDL = """
CREATE TABLE IF NOT EXISTS assurance_monitor_state (
    health_id           TEXT NOT NULL,
    scope_ref           TEXT NOT NULL,
    provider_id         TEXT NOT NULL,
    verdict             TEXT NOT NULL,
    evidence_digest     TEXT NOT NULL,
    observed_at         TEXT NOT NULL,
    evaluated_at        TEXT NOT NULL,
    source_event_type   TEXT NOT NULL,
    last_event_sequence INTEGER NOT NULL,
    payload             TEXT NOT NULL,
    PRIMARY KEY (health_id, scope_ref)
)
"""

ASSURANCE_FINDINGS_DDL = """
CREATE TABLE IF NOT EXISTS assurance_findings (
    issue_key           TEXT NOT NULL,
    scope_ref           TEXT NOT NULL,
    occurrence_id       TEXT NOT NULL,
    health_id           TEXT NOT NULL,
    state               TEXT NOT NULL,
    opened_at           TEXT NOT NULL,
    updated_at          TEXT NOT NULL,
    resolved_at         TEXT,
    evidence_digest     TEXT,
    last_event_sequence INTEGER NOT NULL,
    payload             TEXT NOT NULL,
    PRIMARY KEY (issue_key, scope_ref, occurrence_id)
)
"""

ASSURANCE_SCHEDULE_STATE_DDL = """
CREATE TABLE IF NOT EXISTS assurance_schedule_state (
    health_id           TEXT NOT NULL,
    scope_ref           TEXT NOT NULL,
    provider_id         TEXT NOT NULL,
    state               TEXT NOT NULL,
    trigger_name        TEXT NOT NULL,
    triggered_at        TEXT NOT NULL,
    updated_at          TEXT NOT NULL,
    last_event_sequence INTEGER NOT NULL,
    payload             TEXT NOT NULL,
    PRIMARY KEY (health_id, scope_ref)
)
"""

ASSURANCE_REPAIRS_DDL = """
CREATE TABLE IF NOT EXISTS assurance_repairs (
    work_id             TEXT PRIMARY KEY,
    scope_ref           TEXT NOT NULL,
    recipe_id           TEXT NOT NULL,
    issue_key           TEXT NOT NULL,
    occurrence_id       TEXT NOT NULL,
    precondition_digest TEXT NOT NULL,
    state               TEXT NOT NULL,
    attempt             INTEGER NOT NULL,
    last_step           TEXT,
    updated_at          TEXT NOT NULL,
    last_event_sequence INTEGER NOT NULL,
    payload             TEXT NOT NULL
)
"""

ASSURANCE_BREACH_STATE_DDL = """
CREATE TABLE IF NOT EXISTS assurance_breach_state (
    scope_ref           TEXT PRIMARY KEY,
    issue_key           TEXT NOT NULL,
    state               TEXT NOT NULL,
    opened_at           TEXT NOT NULL,
    updated_at          TEXT NOT NULL,
    acknowledged_at     TEXT,
    last_event_sequence INTEGER NOT NULL,
    payload             TEXT NOT NULL
)
"""

ASSURANCE_SCANS_DDL = """
CREATE TABLE IF NOT EXISTS assurance_scans (
    scan_id             TEXT PRIMARY KEY,
    scope_ref           TEXT NOT NULL,
    completeness        TEXT NOT NULL,
    started_at          TEXT NOT NULL,
    ended_at            TEXT,
    last_event_sequence INTEGER NOT NULL,
    payload             TEXT NOT NULL
)
"""

ASSURANCE_RECOVERY_STATE_DDL = """
CREATE TABLE IF NOT EXISTS assurance_recovery_state (
    checkpoint_id       TEXT PRIMARY KEY,
    scope_ref           TEXT NOT NULL,
    state               TEXT NOT NULL,
    created_at          TEXT NOT NULL,
    verified_at         TEXT,
    manifest_digest     TEXT,
    last_event_sequence INTEGER NOT NULL,
    payload             TEXT NOT NULL
)
"""

ASSURANCE_RECOVERY_POLICY_DDL = """
CREATE TABLE IF NOT EXISTS assurance_recovery_policy (
    singleton           INTEGER PRIMARY KEY CHECK (singleton = 1),
    state               TEXT NOT NULL,
    latched_at          TEXT NOT NULL,
    last_event_sequence INTEGER NOT NULL,
    payload             TEXT NOT NULL
)
"""

ASSURANCE_CHAIN_CHECKPOINTS_DDL = """
CREATE TABLE IF NOT EXISTS assurance_chain_checkpoints (
    id                       INTEGER PRIMARY KEY AUTOINCREMENT,
    checkpoint_id            TEXT NOT NULL UNIQUE,
    timestamp                TEXT NOT NULL,
    ledger_sequence          INTEGER NOT NULL,
    ledger_event_hash        TEXT NOT NULL,
    previous_checkpoint_hash TEXT NOT NULL,
    checkpoint_hash          TEXT NOT NULL UNIQUE
)
"""

ASSURANCE_DDL = (
    ASSURANCE_LEDGER_DDL,
    ASSURANCE_HEARTBEAT_JOURNAL_DDL,
    ASSURANCE_MONITOR_STATE_DDL,
    ASSURANCE_SCHEDULE_STATE_DDL,
    ASSURANCE_FINDINGS_DDL,
    ASSURANCE_REPAIRS_DDL,
    ASSURANCE_BREACH_STATE_DDL,
    ASSURANCE_SCANS_DDL,
    ASSURANCE_RECOVERY_STATE_DDL,
    ASSURANCE_RECOVERY_POLICY_DDL,
    ASSURANCE_CHAIN_CHECKPOINTS_DDL,
)

INDEX_DDL = [
    'CREATE INDEX IF NOT EXISTS idx_chain_anchors_timestamp ON chain_anchors(timestamp)',
    'CREATE INDEX IF NOT EXISTS idx_checkpoints_timestamp ON checkpoints(timestamp)',
    'CREATE INDEX IF NOT EXISTS idx_merkle_roots_source ON merkle_roots(source_table)',
    'CREATE INDEX IF NOT EXISTS idx_merkle_roots_project ON merkle_roots(project_id)',
    'CREATE INDEX IF NOT EXISTS idx_assurance_ledger_type ON assurance_ledger(event_type)',
    'CREATE INDEX IF NOT EXISTS idx_assurance_ledger_time ON assurance_ledger(timestamp)',
    'CREATE INDEX IF NOT EXISTS idx_assurance_ledger_correlation ON assurance_ledger(correlation_id)',
    'CREATE INDEX IF NOT EXISTS idx_assurance_ledger_scope ON assurance_ledger(scope_ref)',
    'CREATE INDEX IF NOT EXISTS idx_assurance_findings_state ON assurance_findings(state)',
    'CREATE INDEX IF NOT EXISTS idx_assurance_findings_current '
    'ON assurance_findings(issue_key, scope_ref, state, last_event_sequence)',
    'CREATE INDEX IF NOT EXISTS idx_assurance_findings_active_order '
    "ON assurance_findings(last_event_sequence, issue_key, scope_ref) WHERE state<>'resolved'",
    'CREATE INDEX IF NOT EXISTS idx_assurance_repairs_state ON assurance_repairs(state)',
    'CREATE INDEX IF NOT EXISTS idx_assurance_repairs_active_order '
    'ON assurance_repairs(state, last_event_sequence, work_id)',
    'CREATE INDEX IF NOT EXISTS idx_assurance_repairs_occurrence '
    'ON assurance_repairs(occurrence_id, scope_ref)',
    'CREATE INDEX IF NOT EXISTS idx_assurance_scans_time ON assurance_scans(started_at)',
]

EXPECTED_ENCRYPTED_META_TABLES = frozenset({
    'chain_anchors',
    'checkpoints',
    'merkle_roots',
    'daecore_meta',
    'assurance_ledger',
    'assurance_heartbeat_journal',
    'assurance_monitor_state',
    'assurance_schedule_state',
    'assurance_findings',
    'assurance_repairs',
    'assurance_breach_state',
    'assurance_scans',
    'assurance_recovery_state',
    'assurance_recovery_policy',
    'assurance_chain_checkpoints',
})

EXPECTED_ENCRYPTED_META_INDEXES = frozenset({
    'idx_chain_anchors_timestamp',
    'idx_checkpoints_timestamp',
    'idx_merkle_roots_source',
    'idx_merkle_roots_project',
    'idx_assurance_ledger_type',
    'idx_assurance_ledger_time',
    'idx_assurance_ledger_correlation',
    'idx_assurance_ledger_scope',
    'idx_assurance_findings_state',
    'idx_assurance_findings_current',
    'idx_assurance_findings_active_order',
    'idx_assurance_repairs_state',
    'idx_assurance_repairs_active_order',
    'idx_assurance_repairs_occurrence',
    'idx_assurance_scans_time',
})

EXPECTED_ASSURANCE_COLUMNS = {
    'assurance_ledger': (
        'sequence', 'event_id', 'schema_version', 'event_type', 'timestamp',
        'correlation_id', 'scope_ref', 'payload', 'prev_hash', 'event_hash',
    ),
    'assurance_heartbeat_journal': (
        'sequence', 'health_id', 'scope_ref', 'provider_id', 'evaluated_at',
        'base_ledger_sequence', 'payload', 'prev_hash', 'heartbeat_hash',
    ),
    'assurance_monitor_state': (
        'health_id', 'scope_ref', 'provider_id', 'verdict', 'evidence_digest',
        'observed_at', 'evaluated_at', 'source_event_type', 'last_event_sequence', 'payload',
    ),
    'assurance_schedule_state': (
        'health_id', 'scope_ref', 'provider_id', 'state', 'trigger_name',
        'triggered_at', 'updated_at', 'last_event_sequence', 'payload',
    ),
    'assurance_findings': (
        'issue_key', 'scope_ref', 'occurrence_id', 'health_id', 'state',
        'opened_at', 'updated_at', 'resolved_at', 'evidence_digest',
        'last_event_sequence', 'payload',
    ),
    'assurance_repairs': (
        'work_id', 'scope_ref', 'recipe_id', 'issue_key', 'occurrence_id',
        'precondition_digest', 'state', 'attempt', 'last_step', 'updated_at',
        'last_event_sequence', 'payload',
    ),
    'assurance_breach_state': (
        'scope_ref', 'issue_key', 'state', 'opened_at', 'updated_at',
        'acknowledged_at', 'last_event_sequence', 'payload',
    ),
    'assurance_scans': (
        'scan_id', 'scope_ref', 'completeness', 'started_at', 'ended_at',
        'last_event_sequence', 'payload',
    ),
    'assurance_recovery_state': (
        'checkpoint_id', 'scope_ref', 'state', 'created_at', 'verified_at',
        'manifest_digest', 'last_event_sequence', 'payload',
    ),
    'assurance_recovery_policy': (
        'singleton', 'state', 'latched_at', 'last_event_sequence', 'payload',
    ),
    'assurance_chain_checkpoints': (
        'id', 'checkpoint_id', 'timestamp', 'ledger_sequence', 'ledger_event_hash',
        'previous_checkpoint_hash', 'checkpoint_hash',
    ),
}

EXPECTED_ASSURANCE_PRIMARY_KEYS = {
    'assurance_ledger': ('sequence',),
    'assurance_heartbeat_journal': ('sequence',),
    'assurance_monitor_state': ('health_id', 'scope_ref'),
    'assurance_schedule_state': ('health_id', 'scope_ref'),
    'assurance_findings': ('issue_key', 'scope_ref', 'occurrence_id'),
    'assurance_repairs': ('work_id',),
    'assurance_breach_state': ('scope_ref',),
    'assurance_scans': ('scan_id',),
    'assurance_recovery_state': ('checkpoint_id',),
    'assurance_recovery_policy': ('singleton',),
    'assurance_chain_checkpoints': ('id',),
}


class EncryptedMetaSchemaMismatchError(RuntimeError):
    """Existing encrypted meta-store does not match this runtime's schema."""


def validate_encrypted_meta_schema(conn: Any) -> None:
    """Validate an existing meta-store without changing durable state."""
    tables = {
        str(row[0])
        for row in conn.execute(
            "SELECT name FROM sqlite_master WHERE type = 'table'"
        ).fetchall()
    }
    if 'daecore_meta' in tables:
        row = conn.execute(
            "SELECT value FROM daecore_meta "
            "WHERE key = 'encrypted_meta_schema_version'"
        ).fetchone()
        actual_version = None if row is None else str(row[0]).strip()
        expected_version = str(ENCRYPTED_META_SCHEMA_VERSION)
        if actual_version != expected_version:
            raise EncryptedMetaSchemaMismatchError(
                'encrypted meta-store schema version mismatch: '
                f"runtime={expected_version}, store={actual_version or 'missing'}"
            )
    missing_tables = sorted(EXPECTED_ENCRYPTED_META_TABLES - tables)
    if missing_tables:
        raise EncryptedMetaSchemaMismatchError(
            'encrypted meta-store is missing required tables: '
            + ', '.join(missing_tables)
        )
    for table, expected_columns in EXPECTED_ASSURANCE_COLUMNS.items():
        table_info = conn.execute(f'PRAGMA table_info("{table}")').fetchall()
        actual_columns = tuple(str(row[1]) for row in table_info)
        if actual_columns != expected_columns:
            raise EncryptedMetaSchemaMismatchError(
                f'encrypted meta-store table shape mismatch: {table}'
            )
        primary_key = tuple(
            str(row[1])
            for row in sorted(table_info, key=lambda item: int(item[5]))
            if int(row[5]) > 0
        )
        if primary_key != EXPECTED_ASSURANCE_PRIMARY_KEYS[table]:
            raise EncryptedMetaSchemaMismatchError(
                f'encrypted meta-store primary key mismatch: {table}'
            )
    indexes = {
        str(row[0])
        for row in conn.execute(
            "SELECT name FROM sqlite_master WHERE type = 'index'"
        ).fetchall()
    }
    missing_indexes = sorted(EXPECTED_ENCRYPTED_META_INDEXES - indexes)
    if missing_indexes:
        raise EncryptedMetaSchemaMismatchError(
            'encrypted meta-store is missing required indexes: '
            + ', '.join(missing_indexes)
        )
    head_rows = {
        str(row[0]): str(row[1])
        for row in conn.execute(
            "SELECT key, value FROM daecore_meta WHERE key IN (?, ?, ?, ?)",
            (
                'assurance_ledger_head_sequence',
                'assurance_ledger_head_hash',
                'assurance_heartbeat_head_sequence',
                'assurance_heartbeat_head_hash',
            ),
        ).fetchall()
    }
    if set(head_rows) != {
        'assurance_ledger_head_sequence',
        'assurance_ledger_head_hash',
        'assurance_heartbeat_head_sequence',
        'assurance_heartbeat_head_hash',
    }:
        raise EncryptedMetaSchemaMismatchError(
            'encrypted meta-store is missing assurance ledger head state'
        )
    try:
        head_sequence = int(head_rows['assurance_ledger_head_sequence'])
    except ValueError as exc:
        raise EncryptedMetaSchemaMismatchError(
            'encrypted meta-store assurance ledger head sequence is malformed'
        ) from exc
    if head_sequence < 0 or len(head_rows['assurance_ledger_head_hash']) != 64:
        raise EncryptedMetaSchemaMismatchError(
            'encrypted meta-store assurance ledger head state is malformed'
        )
    try:
        heartbeat_sequence = int(head_rows['assurance_heartbeat_head_sequence'])
    except ValueError as exc:
        raise EncryptedMetaSchemaMismatchError(
            'encrypted meta-store assurance heartbeat head sequence is malformed'
        ) from exc
    if (
        heartbeat_sequence < 0
        or len(head_rows['assurance_heartbeat_head_hash']) != 64
    ):
        raise EncryptedMetaSchemaMismatchError(
            'encrypted meta-store assurance heartbeat head state is malformed'
        )


def init_encrypted_meta_schema(conn: Any) -> None:
    """Provision a fresh meta-store or validate an exact current store.

    Daecore is unreleased, so this boundary deliberately carries no schema
    compatibility path. Existing stores are never mutated into a newer shape;
    an operator must rebuild an outdated or damaged development store.
    """
    require_operation_authority(Authority.CANONICAL_STORE, Effect.MUTATE)
    existing_tables = {
        str(row[0])
        for row in conn.execute(
            "SELECT name FROM sqlite_master WHERE type = 'table'"
        ).fetchall()
        if not str(row[0]).startswith("sqlite_")
    }
    if existing_tables:
        validate_encrypted_meta_schema(conn)
        return

    cur = conn.cursor()
    try:
        cur.execute('BEGIN IMMEDIATE')
        cur.execute(META_DDL)
        cur.execute(CHAIN_ANCHORS_DDL)
        cur.execute(CHECKPOINTS_DDL)
        cur.execute(MERKLE_ROOTS_DDL)
        for ddl in ASSURANCE_DDL:
            cur.execute(ddl)
        for stmt in INDEX_DDL:
            cur.execute(stmt)
        cur.execute(
            'INSERT INTO daecore_meta(key, value) VALUES (?, ?)',
            ('encrypted_meta_schema_version', str(ENCRYPTED_META_SCHEMA_VERSION)),
        )
        cur.execute(
            'INSERT INTO daecore_meta(key, value) VALUES (?, ?)',
            ('assurance_ledger_head_sequence', '0'),
        )
        cur.execute(
            'INSERT INTO daecore_meta(key, value) VALUES (?, ?)',
            ('assurance_ledger_head_hash', '0' * 64),
        )
        cur.execute(
            'INSERT INTO daecore_meta(key, value) VALUES (?, ?)',
            ('assurance_heartbeat_head_sequence', '0'),
        )
        cur.execute(
            'INSERT INTO daecore_meta(key, value) VALUES (?, ?)',
            ('assurance_heartbeat_head_hash', '0' * 64),
        )
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    validate_encrypted_meta_schema(conn)


__all__ = [
    'ASSURANCE_BREACH_STATE_DDL',
    'ASSURANCE_CHAIN_CHECKPOINTS_DDL',
    'ASSURANCE_DDL',
    'ASSURANCE_FINDINGS_DDL',
    'ASSURANCE_HEARTBEAT_JOURNAL_DDL',
    'ASSURANCE_LEDGER_DDL',
    'ASSURANCE_MONITOR_STATE_DDL',
    'ASSURANCE_SCHEDULE_STATE_DDL',
    'ASSURANCE_RECOVERY_STATE_DDL',
    'ASSURANCE_RECOVERY_POLICY_DDL',
    'ASSURANCE_REPAIRS_DDL',
    'ASSURANCE_SCANS_DDL',
    'CHAIN_ANCHORS_DDL',
    'CHECKPOINTS_DDL',
    'EXPECTED_ENCRYPTED_META_INDEXES',
    'EXPECTED_ENCRYPTED_META_TABLES',
    'EXPECTED_ASSURANCE_COLUMNS',
    'EXPECTED_ASSURANCE_PRIMARY_KEYS',
    'EncryptedMetaSchemaMismatchError',
    'ENCRYPTED_META_SCHEMA_VERSION',
    'INDEX_DDL',
    'MERKLE_ROOTS_DDL',
    'META_DDL',
    'init_encrypted_meta_schema',
    'validate_encrypted_meta_schema',
]
