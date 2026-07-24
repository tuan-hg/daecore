"""Single source of truth for the current encrypted memory-store schema.

Store open is deliberately non-migrating. A fresh database is provisioned at
the current schema; any other schema is refused.
"""

from __future__ import annotations

import re
from typing import Any

from daecore.operations.context import require_operation_authority
from daecore.operations.contract import Authority, Effect
from daecore.schema_versions import MEMORY_SCHEMA_VERSION

ENCRYPTED_SCHEMA_VERSION = 4


def _table_name(value: str) -> str:
    if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", value) is None:
        raise ValueError(f"invalid SQL table name: {value!r}")
    return value


RECORD_COLUMNS = (
    "id",
    "content",
    "tier",
    "attention",
    "origin",
    "origin_subtype",
    "strength",
    "base_half_life_hours",
    "created_at",
    "updated_at",
    "last_activated_at",
    "recall_count",
    "successful_use_count",
    "validated_use_count",
    "conflict_count",
    "activation_count",
    "superseded_by",
    "correction_revision_identity",
    "content_type",
    "content_types",
    "facet_confidence",
    "zone",
    "valid_at",
    "invalid_at",
    "observed_at",
    "superseded_at",
    "schema_version",
    "payload",
)


def records_ddl(table: str = "records", *, if_not_exists: bool = True) -> str:
    """Render the checked current records table for a validated identifier."""

    table = _table_name(table)
    existence = "IF NOT EXISTS " if if_not_exists else ""
    return f"""
CREATE TABLE {existence}{table} (
    id                           TEXT PRIMARY KEY,
    content                      TEXT NOT NULL,
    tier                         TEXT NOT NULL CHECK (tier IN ('short', 'long')),
    attention                    TEXT NOT NULL CHECK (
        attention IN ('candidate', 'established', 'dormant')
    ),
    origin                       TEXT NOT NULL CHECK (
        origin IN ('declared', 'discovered', 'authored', 'imported', 'derived')
    ),
    origin_subtype               TEXT,
    strength                     REAL NOT NULL CHECK (strength BETWEEN 0.0 AND 1.0),
    base_half_life_hours         REAL NOT NULL CHECK (base_half_life_hours >= 1.0),
    created_at                   TEXT NOT NULL,
    updated_at                   TEXT NOT NULL,
    last_activated_at            TEXT,
    recall_count                 INTEGER NOT NULL DEFAULT 0 CHECK (recall_count >= 0),
    successful_use_count         INTEGER NOT NULL DEFAULT 0 CHECK (
        successful_use_count >= 0
    ),
    validated_use_count          INTEGER NOT NULL DEFAULT 0 CHECK (
        validated_use_count >= 0
    ),
    conflict_count               INTEGER NOT NULL DEFAULT 0 CHECK (conflict_count >= 0),
    activation_count             INTEGER NOT NULL DEFAULT 0 CHECK (activation_count >= 0),
    superseded_by                TEXT,
    correction_revision_identity TEXT NOT NULL CHECK (
        length(correction_revision_identity) = 64
        AND correction_revision_identity NOT GLOB '*[^0-9a-f]*'
    ),
    content_type                 TEXT NOT NULL CHECK (
        content_type IN (
            'trap', 'decision', 'constraint', 'mechanism', 'procedure', 'observation'
        )
    ),
    content_types                TEXT NOT NULL,
    facet_confidence             REAL CHECK (
        facet_confidence IS NULL OR facet_confidence BETWEEN 0.0 AND 1.0
    ),
    zone                         TEXT NOT NULL,
    valid_at                     TEXT NOT NULL,
    invalid_at                   TEXT,
    observed_at                  TEXT NOT NULL,
    superseded_at                TEXT,
    schema_version               INTEGER NOT NULL CHECK (
        schema_version = {MEMORY_SCHEMA_VERSION}
    ),
    payload                      TEXT NOT NULL,
    CHECK (
        (origin = 'declared' AND origin_subtype IS NULL)
        OR (origin = 'discovered' AND origin_subtype IN ('cascade', 'convention'))
        OR (origin = 'derived' AND origin_subtype = 'coactivation')
        OR (
            origin IN ('authored', 'imported')
            AND origin_subtype IS NOT NULL
            AND length(origin_subtype) BETWEEN 1 AND 64
            AND origin_subtype NOT GLOB '*[^a-z0-9_-]*'
            AND substr(origin_subtype, 1, 1) GLOB '[a-z]'
        )
    ),
    CHECK (invalid_at IS NULL OR invalid_at >= valid_at),
    CHECK (
        (superseded_by IS NULL AND superseded_at IS NULL)
        OR (superseded_by IS NOT NULL AND superseded_at IS NOT NULL)
    )
)
"""


RECORDS_DDL = records_ddl()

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
    created_at       TEXT NOT NULL,
    updated_at       TEXT NOT NULL,
    schema_version   INTEGER NOT NULL,
    payload          TEXT NOT NULL
)
"""

ARCHON_PER_PROJECT_DDL = """
CREATE TABLE IF NOT EXISTS archon_per_project (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp  TEXT NOT NULL,
    kind       TEXT NOT NULL,
    payload    TEXT NOT NULL
)
"""

META_DDL = """
CREATE TABLE IF NOT EXISTS daecore_meta (
    key   TEXT PRIMARY KEY,
    value TEXT
)
"""

PROJECTION_OUTBOX_DDL = """
CREATE TABLE IF NOT EXISTS projection_outbox (
    seq          INTEGER PRIMARY KEY AUTOINCREMENT,
    record_id    TEXT NOT NULL UNIQUE,
    op           TEXT NOT NULL CHECK(op IN ('upsert', 'delete')),
    enqueued_at  TEXT NOT NULL,
    attempts     INTEGER NOT NULL DEFAULT 0,
    last_error   TEXT
)
"""

STAMP_LEDGER_DDL = """
CREATE TABLE IF NOT EXISTS stamp_ledger (
    seq        INTEGER PRIMARY KEY AUTOINCREMENT,
    ts         TEXT NOT NULL,
    record_id  TEXT NOT NULL,
    payload    TEXT NOT NULL
)
"""

RECORD_HOLDS_DDL = """
CREATE TABLE IF NOT EXISTS record_holds (
    record_id               TEXT PRIMARY KEY,
    payload_sha256          TEXT NOT NULL CHECK (
        length(payload_sha256) = 64 AND payload_sha256 NOT GLOB '*[^0-9a-f]*'
    ),
    hold_type               TEXT NOT NULL CHECK (hold_type = 'quarantined'),
    reason_code             TEXT NOT NULL,
    validator_identity      TEXT NOT NULL,
    runtime_identity        TEXT NOT NULL,
    record_schema_version   INTEGER,
    created_at              TEXT NOT NULL,
    last_checked_at         TEXT NOT NULL
)
"""

COACTIVATION_EDGES_DDL = """
CREATE TABLE IF NOT EXISTS coactivation_edges (
    edge_id               TEXT PRIMARY KEY,
    source_id             TEXT NOT NULL,
    target_id             TEXT NOT NULL,
    edge_type             TEXT NOT NULL CHECK (edge_type = 'coactivated'),
    weight                REAL NOT NULL CHECK (weight >= 0.0),
    activation_count      INTEGER NOT NULL CHECK (activation_count >= 0),
    created_at            TEXT NOT NULL,
    updated_at            TEXT NOT NULL,
    last_activated_at     TEXT,
    schema_version        INTEGER NOT NULL,
    payload               TEXT NOT NULL
)
"""

RELATION_ENDPOINTS_DDL = """
CREATE TABLE IF NOT EXISTS relation_endpoints (
    endpoint_id             TEXT PRIMARY KEY,
    endpoint_type           TEXT NOT NULL CHECK (
        endpoint_type IN ('memory', 'document_revision', 'section', 'atom')
    ),
    logical_identity        TEXT NOT NULL,
    revision_occurrence_id  TEXT,
    content_identity        TEXT,
    created_at              TEXT NOT NULL,
    UNIQUE(endpoint_type, logical_identity, revision_occurrence_id, content_identity)
)
"""

RELATIONS_DDL = """
CREATE TABLE IF NOT EXISTS relations (
    relation_id             TEXT PRIMARY KEY,
    source_endpoint_id      TEXT NOT NULL,
    target_endpoint_id      TEXT NOT NULL,
    relation_type           TEXT NOT NULL,
    provenance              TEXT NOT NULL CHECK (
        provenance IN ('deterministic', 'event', 'adaptive', 'legacy')
    ),
    evidence_ref            TEXT,
    provisional             INTEGER NOT NULL CHECK (provisional IN (0, 1)),
    traversable             INTEGER NOT NULL CHECK (traversable IN (0, 1)),
    created_served_at       TEXT,
    promoted_served_at      TEXT,
    closed_served_at        TEXT
)
"""

ATTENTION_QUERY_REPRESENTATIVES_DDL = """
CREATE TABLE IF NOT EXISTS attention_query_representatives (
    record_id               TEXT NOT NULL,
    policy_id               TEXT NOT NULL,
    cluster_id              TEXT NOT NULL,
    embedding               BLOB NOT NULL,
    created_at              TEXT NOT NULL,
    PRIMARY KEY (record_id, policy_id, cluster_id)
)
"""

ATTENTION_EVENTS_DDL = """
CREATE TABLE IF NOT EXISTS attention_events (
    event_id                     TEXT PRIMARY KEY,
    record_id                    TEXT NOT NULL,
    event_type                   TEXT NOT NULL CHECK (
        event_type IN (
            'delivered_recall', 'delivered_brief', 'dormancy',
            'operator_revival', 'operator_used', 'operator_validated',
            'evidence_promoted',
            'hold_created', 'hold_released'
        )
    ),
    created_at                   TEXT NOT NULL,
    receipt_id                   TEXT UNIQUE,
    promotion_eligible           INTEGER NOT NULL CHECK (promotion_eligible IN (0, 1)),
    no_credit_reason             TEXT,
    session_fingerprint          TEXT,
    fingerprint_policy_id        TEXT,
    query_policy_id              TEXT,
    query_cluster_id             TEXT,
    original_query_fingerprint   TEXT,
    representative_checksum      TEXT,
    comparison_scores            TEXT,
    payload                      TEXT NOT NULL,
    CHECK (
        event_type NOT IN ('delivered_recall', 'delivered_brief')
        OR promotion_eligible = 0
    )
)
"""

MIRROR_RECONCILE_STATE_DDL = """
CREATE TABLE IF NOT EXISTS mirror_reconcile_state (
    record_id                TEXT PRIMARY KEY,
    missing_readable_epochs  INTEGER NOT NULL DEFAULT 0 CHECK (
        missing_readable_epochs BETWEEN 0 AND 2
    ),
    last_missing_epoch_id    TEXT,
    last_missing_at          TEXT,
    transient_unavailable    INTEGER NOT NULL DEFAULT 0 CHECK (
        transient_unavailable IN (0, 1)
    )
)
"""

RUNTIME_STATE_DDL = """
CREATE TABLE IF NOT EXISTS runtime_state (
    key                      TEXT PRIMARY KEY,
    value                    TEXT NOT NULL
)
"""

CURRENT_DDL = (
    EVENTS_DDL,
    BINDINGS_DDL,
    CONVERSATIONS_DDL,
    ARCHON_PER_PROJECT_DDL,
    META_DDL,
    PROJECTION_OUTBOX_DDL,
    STAMP_LEDGER_DDL,
    RECORD_HOLDS_DDL,
    COACTIVATION_EDGES_DDL,
    RELATION_ENDPOINTS_DDL,
    RELATIONS_DDL,
    ATTENTION_QUERY_REPRESENTATIVES_DDL,
    ATTENTION_EVENTS_DDL,
    MIRROR_RECONCILE_STATE_DDL,
    RUNTIME_STATE_DDL,
)

INDEX_DDL = (
    "CREATE INDEX IF NOT EXISTS idx_records_attention ON records(attention)",
    "CREATE INDEX IF NOT EXISTS idx_records_origin ON records(origin, origin_subtype)",
    "CREATE INDEX IF NOT EXISTS idx_records_superseded_by ON records(superseded_by)",
    "CREATE INDEX IF NOT EXISTS idx_events_record_id ON events(record_id)",
    "CREATE INDEX IF NOT EXISTS idx_events_created_at ON events(created_at)",
    "CREATE INDEX IF NOT EXISTS idx_coactivation_edges_source "
    "ON coactivation_edges(source_id)",
    "CREATE INDEX IF NOT EXISTS idx_coactivation_edges_target "
    "ON coactivation_edges(target_id)",
    "CREATE INDEX IF NOT EXISTS idx_relations_source ON relations(source_endpoint_id)",
    "CREATE INDEX IF NOT EXISTS idx_relations_target ON relations(target_endpoint_id)",
    "CREATE INDEX IF NOT EXISTS idx_bindings_record_id ON memory_source_bindings(record_id)",
    "CREATE INDEX IF NOT EXISTS idx_bindings_source_path ON memory_source_bindings(source_path)",
    "CREATE INDEX IF NOT EXISTS idx_archon_per_project_timestamp ON archon_per_project(timestamp)",
    "CREATE INDEX IF NOT EXISTS idx_projection_outbox_enqueued ON projection_outbox(enqueued_at, seq)",
    "CREATE INDEX IF NOT EXISTS idx_stamp_ledger_record_id ON stamp_ledger(record_id)",
    "CREATE UNIQUE INDEX IF NOT EXISTS idx_archon_per_project_decision_id "
    "ON archon_per_project(json_extract(payload, '$._archon_meta.decision_id')) "
    "WHERE json_extract(payload, '$._archon_meta.decision_id') IS NOT NULL",
)

EXPECTED_ENCRYPTED_TABLES = frozenset(
    {
        "records",
        "events",
        "memory_source_bindings",
        "conversations",
        "archon_per_project",
        "daecore_meta",
        "projection_outbox",
        "stamp_ledger",
        "record_holds",
        "coactivation_edges",
        "relation_endpoints",
        "relations",
        "attention_query_representatives",
        "attention_events",
        "mirror_reconcile_state",
        "runtime_state",
    }
)
EXPECTED_ENCRYPTED_INDEXES = frozenset(
    statement.split(" ON ", 1)[0].rsplit(" ", 1)[-1] for statement in INDEX_DDL
)


class EncryptedSchemaMismatchError(RuntimeError):
    """Existing encrypted store does not match the current runtime schema."""


def _schema_inventory(conn: Any) -> tuple[set[str], set[str]]:
    tables = {
        str(row[0])
        for row in conn.execute(
            "SELECT name FROM sqlite_master WHERE type = 'table'"
        ).fetchall()
    }
    indexes = {
        str(row[0])
        for row in conn.execute(
            "SELECT name FROM sqlite_master WHERE type = 'index'"
        ).fetchall()
    }
    return tables, indexes


def validate_encrypted_schema(conn: Any) -> None:
    """Validate the exact current store without changing durable state."""

    tables, indexes = _schema_inventory(conn)
    missing_tables = sorted(EXPECTED_ENCRYPTED_TABLES - tables)
    if missing_tables:
        raise EncryptedSchemaMismatchError(
            "encrypted store is missing required tables: " + ", ".join(missing_tables)
        )
    row = conn.execute(
        "SELECT value FROM daecore_meta WHERE key = 'encrypted_schema_version'"
    ).fetchone()
    actual_version = None if row is None else str(row[0]).strip()
    if actual_version != str(ENCRYPTED_SCHEMA_VERSION):
        raise EncryptedSchemaMismatchError(
            "encrypted store schema version mismatch: "
            f"runtime={ENCRYPTED_SCHEMA_VERSION}, store={actual_version or 'missing'}"
            "; this runtime only opens the current store schema"
        )
    columns = {
        str(row[1]) for row in conn.execute("PRAGMA table_info(records)").fetchall()
    }
    if columns != set(RECORD_COLUMNS):
        raise EncryptedSchemaMismatchError(
            "encrypted records table does not match the current coordinate schema"
        )
    missing_indexes = sorted(EXPECTED_ENCRYPTED_INDEXES - indexes)
    if missing_indexes:
        raise EncryptedSchemaMismatchError(
            "encrypted store is missing required indexes: " + ", ".join(missing_indexes)
        )


def init_encrypted_schema(conn: Any) -> None:
    """Provision a fresh store or verify an already-current one.

    This function never self-migrates or replaces an existing records table.
    """

    require_operation_authority(Authority.CANONICAL_STORE, Effect.MUTATE)
    tables, _indexes = _schema_inventory(conn)
    if "records" in tables:
        validate_encrypted_schema(conn)
        return

    cur = conn.cursor()
    cur.execute(RECORDS_DDL)
    for statement in CURRENT_DDL:
        cur.execute(statement)
    for statement in INDEX_DDL:
        cur.execute(statement)
    cur.execute(
        "INSERT INTO daecore_meta(key, value) VALUES (?, ?)",
        ("encrypted_schema_version", str(ENCRYPTED_SCHEMA_VERSION)),
    )
    cur.execute(
        "INSERT INTO daecore_meta(key, value) VALUES (?, ?)",
        ("memory_schema_version", str(MEMORY_SCHEMA_VERSION)),
    )
    for key, value in (
        ("receipt_producer", "disabled"),
        ("semantic_query_policy", "disabled"),
        ("evidence_promoted_producer", "disabled"),
        ("relation_query_projection", "disabled"),
    ):
        cur.execute("INSERT INTO runtime_state(key, value) VALUES (?, ?)", (key, value))
    conn.commit()
    validate_encrypted_schema(conn)


__all__ = [
    "ARCHON_PER_PROJECT_DDL",
    "ATTENTION_EVENTS_DDL",
    "ATTENTION_QUERY_REPRESENTATIVES_DDL",
    "BINDINGS_DDL",
    "CONVERSATIONS_DDL",
    "COACTIVATION_EDGES_DDL",
    "CURRENT_DDL",
    "ENCRYPTED_SCHEMA_VERSION",
    "EVENTS_DDL",
    "EXPECTED_ENCRYPTED_INDEXES",
    "EXPECTED_ENCRYPTED_TABLES",
    "EncryptedSchemaMismatchError",
    "INDEX_DDL",
    "META_DDL",
    "MIRROR_RECONCILE_STATE_DDL",
    "PROJECTION_OUTBOX_DDL",
    "RECORD_COLUMNS",
    "RECORD_HOLDS_DDL",
    "RECORDS_DDL",
    "RELATION_ENDPOINTS_DDL",
    "RELATIONS_DDL",
    "RUNTIME_STATE_DDL",
    "STAMP_LEDGER_DDL",
    "init_encrypted_schema",
    "records_ddl",
    "validate_encrypted_schema",
]
