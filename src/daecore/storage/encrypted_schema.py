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

ENCRYPTED_SCHEMA_VERSION = 7

_SQL_TOKEN = re.compile(
    r"""
    (?P<space>\s+)
    |(?P<line_comment>--[^\r\n]*)
    |(?P<block_comment>/\*.*?\*/)
    |(?P<string>'(?:''|[^'])*')
    |(?P<double>"(?:""|[^"])*")
    |(?P<backtick>`(?:``|[^`])*`)
    |(?P<bracket>\[(?:\]\]|[^\]])*\])
    |(?P<word>[A-Za-z_][A-Za-z0-9_$]*)
    |(?P<number>(?:\d+\.\d*|\.\d+|\d+)(?:[eE][+-]?\d+)?)
    |(?P<operator><>|!=|<=|>=|==|\|\||<<|>>|[-+*/%<>=~(),.;])
    """,
    re.VERBOSE | re.DOTALL,
)


def _table_name(value: str) -> str:
    if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", value) is None:
        raise ValueError(f"invalid SQL table name: {value!r}")
    return value


def _sql_contract_tokens(sql: str) -> tuple[str, ...]:
    """Return formatting-insensitive tokens for one SQLite schema statement.

    ``sqlite_master.sql`` is normalized by SQLite, not preserved byte for
    byte. In particular, the supported create/copy/rename table operation
    stores the renamed table identifier in double quotes. The checked schema
    contract therefore compares SQL tokens: whitespace, comments, identifier
    quoting, and a trailing semicolon are irrelevant, while every constraint,
    literal, operator, and token order remains exact.
    """

    tokens: list[str] = []
    position = 0
    while position < len(sql):
        match = _SQL_TOKEN.match(sql, position)
        if match is None:
            raise ValueError(
                f'unrecognized SQL contract text at offset {position}'
            )
        position = match.end()
        kind = match.lastgroup
        value = match.group(0)
        if kind in {'space', 'line_comment', 'block_comment'}:
            continue
        if kind == 'word':
            tokens.append(value.casefold())
        elif kind == 'double':
            tokens.append(value[1:-1].replace('""', '"').casefold())
        elif kind == 'backtick':
            tokens.append(value[1:-1].replace('``', '`').casefold())
        elif kind == 'bracket':
            tokens.append(value[1:-1].replace(']]', ']').casefold())
        else:
            tokens.append(value)
    if tokens and tokens[-1] == ';':
        tokens.pop()
    return tuple(tokens)


RECORD_COLUMNS = (
    "id",
    "content",
    "origin",
    "origin_subtype",
    "created_at",
    "updated_at",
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
    "tier_mode",
    "dormant_at",
    "auto_long_until",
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
    origin                       TEXT NOT NULL CHECK (
        origin IN ('declared', 'discovered', 'authored', 'imported', 'derived')
    ),
    origin_subtype               TEXT,
    created_at                   TEXT NOT NULL,
    updated_at                   TEXT NOT NULL,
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
    tier_mode                    TEXT CHECK (
        tier_mode IS NULL
        OR tier_mode IN ('auto', 'pinned_long')
    ),
    dormant_at                   TEXT,
    auto_long_until              TEXT,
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
    CHECK (
        (
            origin IN ('authored', 'derived')
            AND tier_mode IS NOT NULL
            AND dormant_at IS NOT NULL
        )
        OR (
            origin NOT IN ('authored', 'derived')
            AND tier_mode IS NULL
            AND dormant_at IS NULL
            AND auto_long_until IS NULL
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
    event_id             TEXT NOT NULL UNIQUE,
    record_id            TEXT NOT NULL,
    event_type           TEXT NOT NULL,
    created_at           TEXT NOT NULL,
    reason               TEXT,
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

# Trusted-delivery settlement ledger: one row per committed receipt. The
# uniqueness constraint is what makes duplicate acknowledgement a successful
# no-op, and the row survives later query-occurrence erasure so a replayed
# acknowledgement can never recreate deleted evidence.
DELIVERY_RECEIPTS_DDL = """
CREATE TABLE IF NOT EXISTS delivery_receipts (
    receipt_id   TEXT PRIMARY KEY,
    committed_at TEXT NOT NULL
)
"""

# Encrypted delivered-query evidence: one occurrence per acknowledged
# delivery, written only at the trusted post-flush acknowledgement boundary.
QUERY_OCCURRENCES_DDL = """
CREATE TABLE IF NOT EXISTS query_occurrences (
    occurrence_id       TEXT PRIMARY KEY,
    query               TEXT NOT NULL,
    focus               TEXT,
    created_at          TEXT NOT NULL,
    requester           TEXT,
    retrieval_identity  TEXT,
    receipt_id          TEXT NOT NULL UNIQUE,
    schema_version      INTEGER NOT NULL,
    payload             TEXT NOT NULL
)
"""

# One row per actually delivered result of an occurrence: exact public
# memory identity, kind, final visible rank, and score identity.
# ``lifecycle_credit`` marks the rows that earned a qualifying DELIVERED
# lifecycle event (exact owned current revisions at ranks 1-5).
QUERY_RESULT_LINKS_DDL = """
CREATE TABLE IF NOT EXISTS query_result_links (
    link_id            INTEGER PRIMARY KEY AUTOINCREMENT,
    occurrence_id      TEXT NOT NULL,
    memory_id          TEXT NOT NULL,
    revision_identity  TEXT,
    kind               TEXT NOT NULL CHECK (
        kind IN ('owned_memory', 'source_projection')
    ),
    final_rank         INTEGER NOT NULL CHECK (final_rank >= 1),
    score_kind         TEXT,
    lifecycle_credit   INTEGER NOT NULL CHECK (lifecycle_credit IN (0, 1))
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
    META_DDL,
    PROJECTION_OUTBOX_DDL,
    STAMP_LEDGER_DDL,
    RECORD_HOLDS_DDL,
    COACTIVATION_EDGES_DDL,
    RELATION_ENDPOINTS_DDL,
    RELATIONS_DDL,
    DELIVERY_RECEIPTS_DDL,
    QUERY_OCCURRENCES_DDL,
    QUERY_RESULT_LINKS_DDL,
    MIRROR_RECONCILE_STATE_DDL,
    RUNTIME_STATE_DDL,
)

INDEX_DDL = (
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
    "CREATE INDEX IF NOT EXISTS idx_projection_outbox_enqueued ON projection_outbox(enqueued_at, seq)",
    "CREATE INDEX IF NOT EXISTS idx_stamp_ledger_record_id ON stamp_ledger(record_id)",
    "CREATE INDEX IF NOT EXISTS idx_query_result_links_occurrence "
    "ON query_result_links(occurrence_id)",
    "CREATE INDEX IF NOT EXISTS idx_query_result_links_memory "
    "ON query_result_links(memory_id)",
)

EXPECTED_ENCRYPTED_TABLES = frozenset(
    {
        "records",
        "events",
        "memory_source_bindings",
        "conversations",
        "daecore_meta",
        "projection_outbox",
        "stamp_ledger",
        "record_holds",
        "coactivation_edges",
        "relation_endpoints",
        "relations",
        "delivery_receipts",
        "query_occurrences",
        "query_result_links",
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
    # Version first. A predecessor store also fails the table and column
    # checks, but those describe symptoms; the version names the actual
    # condition. Store open never mutates or carries legacy migration logic.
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
    missing_tables = sorted(EXPECTED_ENCRYPTED_TABLES - tables)
    if missing_tables:
        raise EncryptedSchemaMismatchError(
            "encrypted store is missing required tables: " + ", ".join(missing_tables)
        )
    columns = {
        str(row[1]) for row in conn.execute("PRAGMA table_info(records)").fetchall()
    }
    if columns != set(RECORD_COLUMNS):
        raise EncryptedSchemaMismatchError(
            "encrypted records table does not match the current coordinate schema"
        )
    records_row = conn.execute(
        "SELECT sql FROM sqlite_master WHERE type = 'table' AND name = 'records'"
    ).fetchone()
    actual_records_ddl = None if records_row is None else str(records_row[0])
    try:
        matches_checked_contract = (
            actual_records_ddl is not None
            and _sql_contract_tokens(actual_records_ddl)
            == _sql_contract_tokens(records_ddl(if_not_exists=False))
        )
    except ValueError:
        matches_checked_contract = False
    if not matches_checked_contract:
        raise EncryptedSchemaMismatchError(
            "encrypted records table does not match the current checked contract"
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
        ("delivery_receipt_epoch", "1"),
    ):
        cur.execute("INSERT INTO runtime_state(key, value) VALUES (?, ?)", (key, value))
    conn.commit()
    validate_encrypted_schema(conn)


__all__ = [
    "BINDINGS_DDL",
    "CONVERSATIONS_DDL",
    "COACTIVATION_EDGES_DDL",
    "CURRENT_DDL",
    "DELIVERY_RECEIPTS_DDL",
    "ENCRYPTED_SCHEMA_VERSION",
    "EVENTS_DDL",
    "EXPECTED_ENCRYPTED_INDEXES",
    "EXPECTED_ENCRYPTED_TABLES",
    "EncryptedSchemaMismatchError",
    "INDEX_DDL",
    "META_DDL",
    "MIRROR_RECONCILE_STATE_DDL",
    "PROJECTION_OUTBOX_DDL",
    "QUERY_OCCURRENCES_DDL",
    "QUERY_RESULT_LINKS_DDL",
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
