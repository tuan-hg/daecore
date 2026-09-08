"""Single source of truth for the current encrypted memory-store schema.

Store open is deliberately non-migrating. A fresh database is provisioned at
the current schema; any other schema is refused.
"""

from __future__ import annotations

import re
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from daecore.evidence_identity import (
    EvidenceKind,
    sql_reference_check,
)
from daecore.operations.context import require_operation_authority
from daecore.operations.contract import Authority, Effect
from daecore.schema_versions import MEMORY_SCHEMA_VERSION
from daecore.sqlite_identity import sql_contract_tokens
from daecore.storage.query_projection import (
    EVENT_ACTIVITY_DDL, QUERY_DDL, QUERY_INDEX_DDL, QUERY_INDEXES, QUERY_TABLES, QUERY_TRIGGERS,
    RECORD_QUERIES_DDL, RECORDS_FTS_DDL,
)

# Version 12 adds indexed chronology. Canonical record/event payloads and
# incarnation identities are unchanged; the updater owns conversion from 11.
ENCRYPTED_SCHEMA_VERSION = 12

def _table_name(value: str) -> str:
    if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", value) is None:
        raise ValueError(f"invalid SQL table name: {value!r}")
    return value


RECORD_COLUMNS = (
    "id",
    "incarnation_id",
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

_MEMORY_KINDS = (EvidenceKind.MEMORY, EvidenceKind.IMPORTED)
"""Both namespaces that name a row in ``records``."""

_RESULT_KINDS = (*_MEMORY_KINDS, EvidenceKind.CORPUS)
"""Namespaces that may be delivered and settled as a query result."""


def records_ddl(table: str = "records", *, if_not_exists: bool = True) -> str:
    """Render the checked current records table for a validated identifier."""

    table = _table_name(table)
    existence = "IF NOT EXISTS " if if_not_exists else ""
    # Owned and imported memory share this table, so the row's own identity —
    # not its placement — states which authority may change it.
    _ID_CHECK = sql_reference_check("id", (EvidenceKind.MEMORY, EvidenceKind.IMPORTED))
    _SUPERSEDED_CHECK = sql_reference_check("superseded_by", EvidenceKind.MEMORY)
    return f"""
CREATE TABLE {existence}{table} (
    id                           TEXT PRIMARY KEY CHECK (
        {_ID_CHECK}
    ),
    incarnation_id               TEXT NOT NULL UNIQUE CHECK (
        length(incarnation_id) = 64
        AND incarnation_id NOT GLOB '*[^0-9a-f]*'
    ),
    content                      TEXT NOT NULL,
    origin                       TEXT NOT NULL CHECK (
        origin IN ('authored', 'imported', 'derived')
    ),
    origin_subtype               TEXT,
    created_at                   TEXT NOT NULL,
    updated_at                   TEXT NOT NULL,
    superseded_by                TEXT CHECK (
        superseded_by IS NULL OR ({_SUPERSEDED_CHECK})
    ),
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
        (origin = 'derived' AND origin_subtype = 'coactivation')
        OR (
            origin IN ('authored', 'imported')
            AND origin_subtype IS NOT NULL
            AND length(origin_subtype) BETWEEN 1 AND 64
            AND origin_subtype NOT GLOB '*[^a-z0-9_-]*'
            AND substr(origin_subtype, 1, 1) GLOB '[a-z]'
        )
    ),
    CHECK (
        (origin IN ('authored', 'derived') AND substr(id, 1, 4) = 'mem_')
        OR (origin = 'imported' AND substr(id, 1, 4) = 'imp_')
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


def events_ddl(table: str = "events", *, if_not_exists: bool = True) -> str:
    """Render the checked current events table for a validated identifier."""

    from daecore.memory.schema import MemoryEventType

    table = _table_name(table)
    existence = "IF NOT EXISTS " if if_not_exists else ""
    event_types = ",\n            ".join(
        f"'{event_type.value}'" for event_type in MemoryEventType
    )
    return f"""
CREATE TABLE {existence}{table} (
    rowid                INTEGER PRIMARY KEY AUTOINCREMENT,
    event_id             TEXT NOT NULL UNIQUE CHECK (
        {sql_reference_check("event_id", EvidenceKind.EVENT)}
    ),
    record_id            TEXT NOT NULL CHECK (
        {sql_reference_check("record_id", (EvidenceKind.MEMORY, EvidenceKind.IMPORTED))}
    ),
    event_type           TEXT NOT NULL CHECK (
        event_type IN (
            {event_types}
        )
    ),
    created_at           TEXT NOT NULL,
    reason               TEXT,
    schema_version       INTEGER NOT NULL CHECK (
        schema_version = {MEMORY_SCHEMA_VERSION}
    ),
    payload              TEXT NOT NULL
)
"""


EVENTS_DDL = events_ddl()

def bindings_ddl(
    table: str = "memory_source_bindings", *, if_not_exists: bool = True
) -> str:
    table = _table_name(table)
    existence = "IF NOT EXISTS " if if_not_exists else ""
    return f"""
CREATE TABLE {existence}{table} (
    binding_id     TEXT PRIMARY KEY,
    record_id      TEXT NOT NULL CHECK (
        {sql_reference_check("record_id", _MEMORY_KINDS)}
    ),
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

def projection_outbox_ddl(
    table: str = "projection_outbox", *, if_not_exists: bool = True
) -> str:
    table = _table_name(table)
    existence = "IF NOT EXISTS " if if_not_exists else ""
    return f"""
CREATE TABLE {existence}{table} (
    seq          INTEGER PRIMARY KEY AUTOINCREMENT,
    record_id    TEXT NOT NULL UNIQUE CHECK (
        {sql_reference_check("record_id", _MEMORY_KINDS)}
    ),
    op           TEXT NOT NULL CHECK(op IN ('upsert', 'delete')),
    enqueued_at  TEXT NOT NULL,
    attempts     INTEGER NOT NULL DEFAULT 0,
    last_error   TEXT
)
"""

def stamp_ledger_ddl(
    table: str = "stamp_ledger", *, if_not_exists: bool = True
) -> str:
    table = _table_name(table)
    existence = "IF NOT EXISTS " if if_not_exists else ""
    return f"""
CREATE TABLE {existence}{table} (
    seq        INTEGER PRIMARY KEY AUTOINCREMENT,
    ts         TEXT NOT NULL,
    record_id  TEXT NOT NULL CHECK (
        {sql_reference_check("record_id", _MEMORY_KINDS)}
    ),
    payload    TEXT NOT NULL
)
"""

def record_holds_ddl(
    table: str = "record_holds", *, if_not_exists: bool = True
) -> str:
    table = _table_name(table)
    existence = "IF NOT EXISTS " if if_not_exists else ""
    return f"""
CREATE TABLE {existence}{table} (
    record_id               TEXT PRIMARY KEY CHECK (
        {sql_reference_check("record_id", _MEMORY_KINDS)}
    ),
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

def coactivation_edges_ddl(
    table: str = "coactivation_edges", *, if_not_exists: bool = True
) -> str:
    """Render the checked current edges table for a validated identifier."""

    table = _table_name(table)
    existence = "IF NOT EXISTS " if if_not_exists else ""
    return f"""
CREATE TABLE {existence}{table} (
    edge_id               TEXT PRIMARY KEY CHECK (
        {sql_reference_check("edge_id", EvidenceKind.RELATION_EDGE)}
    ),
    source_id             TEXT NOT NULL CHECK (
        {sql_reference_check("source_id", _MEMORY_KINDS)}
    ),
    target_id             TEXT NOT NULL CHECK (
        {sql_reference_check("target_id", _MEMORY_KINDS)}
    ),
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


COACTIVATION_EDGES_DDL = coactivation_edges_ddl()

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
def query_result_links_ddl(
    table: str = "query_result_links", *, if_not_exists: bool = True
) -> str:
    table = _table_name(table)
    existence = "IF NOT EXISTS " if if_not_exists else ""
    return f"""
CREATE TABLE {existence}{table} (
    link_id            INTEGER PRIMARY KEY AUTOINCREMENT,
    occurrence_id      TEXT NOT NULL,
    memory_id          TEXT NOT NULL CHECK (
        {sql_reference_check("memory_id", _RESULT_KINDS)}
    ),
    revision_identity  TEXT,
    kind               TEXT NOT NULL CHECK (
        kind IN ('owned_memory', 'source_projection')
    ),
    final_rank         INTEGER NOT NULL CHECK (final_rank >= 1),
    score_kind         TEXT,
    lifecycle_credit   INTEGER NOT NULL CHECK (lifecycle_credit IN (0, 1)),
    CHECK (
        (kind = 'owned_memory' AND substr(memory_id, 1, 4) = 'mem_')
        OR (
            kind = 'source_projection'
            AND (
                substr(memory_id, 1, 4) = 'imp_'
                OR substr(memory_id, 1, 5) = 'corp_'
            )
        )
    )
)
"""


QUERY_RESULT_LINKS_DDL = query_result_links_ddl()


RECORD_HOLDS_DDL = record_holds_ddl()


STAMP_LEDGER_DDL = stamp_ledger_ddl()


PROJECTION_OUTBOX_DDL = projection_outbox_ddl()


BINDINGS_DDL = bindings_ddl()

def mirror_reconcile_state_ddl(
    table: str = "mirror_reconcile_state", *, if_not_exists: bool = True
) -> str:
    table = _table_name(table)
    existence = "IF NOT EXISTS " if if_not_exists else ""
    return f"""
CREATE TABLE {existence}{table} (
    record_id                TEXT PRIMARY KEY CHECK (
        {sql_reference_check("record_id", _MEMORY_KINDS)}
    ),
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


MIRROR_RECONCILE_STATE_DDL = mirror_reconcile_state_ddl()


def durable_reference_index_ddl(
    table: str = "durable_reference_index", *, if_not_exists: bool = True
) -> str:
    """Render the reverse index for structured owned-memory references.

    Record and event payloads can name another owned memory in metadata,
    lineage, annotation evidence, or merge state. Permanent erasure uses this
    index to find only affected survivors instead of decoding the whole store
    while holding the writer transaction.
    """

    table = _table_name(table)
    existence = "IF NOT EXISTS " if if_not_exists else ""
    return f"""
CREATE TABLE {existence}{table} (
    owner_kind TEXT NOT NULL CHECK (owner_kind IN ('record', 'event')),
    owner_id   TEXT NOT NULL,
    target_id  TEXT NOT NULL CHECK (
        {sql_reference_check("target_id", EvidenceKind.MEMORY)}
    ),
    PRIMARY KEY (owner_kind, owner_id, target_id),
    CHECK (
        (owner_kind = 'record' AND (
            {sql_reference_check("owner_id", _MEMORY_KINDS)}
        ))
        OR (owner_kind = 'event' AND (
            {sql_reference_check("owner_id", EvidenceKind.EVENT)}
        ))
    )
)
"""


DURABLE_REFERENCE_INDEX_DDL = durable_reference_index_ddl()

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
    DELIVERY_RECEIPTS_DDL,
    QUERY_OCCURRENCES_DDL,
    QUERY_RESULT_LINKS_DDL,
    MIRROR_RECONCILE_STATE_DDL,
    DURABLE_REFERENCE_INDEX_DDL,
    RUNTIME_STATE_DDL,
    *QUERY_DDL,
)

INDEX_DDL = (
    *QUERY_INDEX_DDL,
    "CREATE INDEX IF NOT EXISTS idx_records_origin ON records(origin, origin_subtype)",
    "CREATE INDEX IF NOT EXISTS idx_records_superseded_by ON records(superseded_by)",
    "CREATE INDEX IF NOT EXISTS idx_events_record_id ON events(record_id)",
    "CREATE INDEX IF NOT EXISTS idx_events_created_at ON events(created_at)",
    "CREATE INDEX IF NOT EXISTS idx_coactivation_edges_source "
    "ON coactivation_edges(source_id)",
    "CREATE INDEX IF NOT EXISTS idx_coactivation_edges_target "
    "ON coactivation_edges(target_id)",
    "CREATE INDEX IF NOT EXISTS idx_bindings_record_id ON memory_source_bindings(record_id)",
    "CREATE INDEX IF NOT EXISTS idx_bindings_source_path ON memory_source_bindings(source_path)",
    "CREATE INDEX IF NOT EXISTS idx_projection_outbox_enqueued ON projection_outbox(enqueued_at, seq)",
    "CREATE INDEX IF NOT EXISTS idx_stamp_ledger_record_id ON stamp_ledger(record_id)",
    "CREATE INDEX IF NOT EXISTS idx_query_result_links_occurrence "
    "ON query_result_links(occurrence_id)",
    "CREATE INDEX IF NOT EXISTS idx_query_result_links_memory "
    "ON query_result_links(memory_id)",
    "CREATE INDEX IF NOT EXISTS idx_durable_reference_target "
    "ON durable_reference_index(target_id, owner_kind, owner_id)",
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
        "delivery_receipts",
        "query_occurrences",
        "query_result_links",
        "mirror_reconcile_state",
        "durable_reference_index",
        "runtime_state",
        *QUERY_TABLES,
    }
)
EXPECTED_ENCRYPTED_INDEXES = frozenset(
    statement.split(" ON ", 1)[0].rsplit(" ", 1)[-1] for statement in INDEX_DDL
)


class EncryptedSchemaMismatchError(RuntimeError):
    """Existing encrypted store does not match the current runtime schema."""


@contextmanager
def open_store_snapshot(path: Path, key: bytes):
    """Inspect one validated, read-only store snapshot through checkpoint reads."""
    from daecore.storage.encrypted import open_encrypted_db

    conn = open_encrypted_db(path, key, mode='recovery-ro')
    try:
        conn.execute('BEGIN')
        validate_checkpoint_schema(conn)
        yield conn
    finally:
        try:
            conn.rollback()
        finally:
            conn.close()


def read_encrypted_store_identity(conn: Any) -> dict[str, object]:
    """Read identity and counts from the caller's validated transaction."""
    from daecore.sqlite_identity import semantic_database_digest

    if not conn.in_transaction:
        raise RuntimeError('store identity requires a read transaction')
    schema_row = conn.execute(
        "SELECT value FROM daecore_meta WHERE key='encrypted_schema_version'",
    ).fetchone()
    if schema_row is None or not str(schema_row[0]).strip():
        raise RuntimeError('encrypted store schema identity is missing')
    record_count = int(conn.execute('SELECT COUNT(*) FROM records').fetchone()[0])
    outbox_row = conn.execute(
        'SELECT COUNT(*), COALESCE(MAX(seq), 0) FROM projection_outbox',
    ).fetchone()
    return {
        'semantic_sha256': semantic_database_digest(conn, exclude_tables=QUERY_TABLES),
        'schema_version': str(schema_row[0]),
        'record_count': record_count,
        'projection_outbox_count': int(outbox_row[0]),
        'projection_outbox_max_seq': int(outbox_row[1]),
    }


def _schema_inventory(
    conn: Any,
) -> tuple[set[str], set[str], set[str], set[str]]:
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
    triggers = {
        str(row[0])
        for row in conn.execute(
            "SELECT name FROM sqlite_master WHERE type = 'trigger'"
        ).fetchall()
    }
    views = {
        str(row[0])
        for row in conn.execute(
            "SELECT name FROM sqlite_master WHERE type = 'view'"
        ).fetchall()
    }
    return tables, indexes, triggers, views


def validate_encrypted_schema(conn: Any) -> None:
    """Validate the exact current store without changing durable state."""

    _validate_schema(conn, version=ENCRYPTED_SCHEMA_VERSION, projection=True)


def validate_checkpoint_schema(conn: Any) -> None:
    """Inspect current stores and the named rollback predecessor, read-only."""
    from daecore.storage.query_projection import PREDECESSOR_SCHEMA, PROGRESS_KEY

    if conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='daecore_meta'").fetchone() is None:
        raise EncryptedSchemaMismatchError('encrypted store is missing required table: daecore_meta')
    row = conn.execute("SELECT value FROM daecore_meta WHERE key='encrypted_schema_version'").fetchone()
    if row is not None and str(row[0]) == str(PREDECESSOR_SCHEMA):
        pending = conn.execute('SELECT 1 FROM daecore_meta WHERE key=?', (PROGRESS_KEY,)).fetchone()
        _validate_schema(conn, version=PREDECESSOR_SCHEMA, projection=pending is not None)
    else:
        validate_encrypted_schema(conn)


def _validate_schema(conn: Any, *, version: int, projection: bool) -> None:

    tables, indexes, triggers, views = _schema_inventory(conn)
    # Serving admits only the current schema. Checkpoint inspection and the
    # fenced updater additionally recognize the named rollback predecessor.
    if 'daecore_meta' not in tables:
        raise EncryptedSchemaMismatchError(
            'encrypted store is missing required table: daecore_meta'
        )
    row = conn.execute(
        "SELECT value FROM daecore_meta WHERE key = 'encrypted_schema_version'"
    ).fetchone()
    actual_version = None if row is None else str(row[0]).strip()
    if actual_version != str(version):
        raise EncryptedSchemaMismatchError(
            "encrypted store schema version mismatch: "
            f"runtime={version}, store={actual_version or 'missing'}"
            "; this runtime only opens the current store schema. Convert the "
            "store before starting this runtime; the failed open did not change it"
        )
    expected_tables = EXPECTED_ENCRYPTED_TABLES if projection else EXPECTED_ENCRYPTED_TABLES - QUERY_TABLES
    missing_tables = sorted(expected_tables - tables)
    if missing_tables:
        raise EncryptedSchemaMismatchError(
            "encrypted store is missing required tables: " + ", ".join(missing_tables)
        )
    unexpected_tables = sorted(
        tables - expected_tables - {'sqlite_sequence'}
    )
    if unexpected_tables:
        raise EncryptedSchemaMismatchError(
            'encrypted store contains tables outside the current contract: '
            + ', '.join(unexpected_tables)
        )
    expected_triggers = {
        sql_contract_tokens(statement.replace('IF NOT EXISTS ', '', 1))[2]: statement
        for statement in (QUERY_TRIGGERS if projection else ())
    }
    if triggers != set(expected_triggers):
        raise EncryptedSchemaMismatchError(
            'encrypted store triggers differ from the current contract: '
            + ', '.join(sorted(triggers ^ set(expected_triggers)))
        )
    for name, statement in expected_triggers.items():
        actual = conn.execute('SELECT sql FROM sqlite_master WHERE name=?', (name,)).fetchone()[0]
        if sql_contract_tokens(actual) != sql_contract_tokens(statement.replace('IF NOT EXISTS ', '', 1)):
            raise EncryptedSchemaMismatchError(f'encrypted store trigger differs from its contract: {name}')
    if views:
        raise EncryptedSchemaMismatchError(
            'encrypted store contains views outside the current contract: '
            + ', '.join(sorted(views))
        )
    columns = {
        str(row[1]) for row in conn.execute("PRAGMA table_info(records)").fetchall()
    }
    if columns != set(RECORD_COLUMNS):
        raise EncryptedSchemaMismatchError(
            "encrypted records table does not match the current coordinate schema"
        )
    # Every table whose contract carries identity checks is compared, not
    # only records: the version gate above is the primary fence, and this is
    # the defense behind it, so a store stamped current cannot smuggle one
    # unconstrained identity table past a records-only comparison.
    checked_contracts = (
        ("records", records_ddl(if_not_exists=False)),
        ("events", events_ddl(if_not_exists=False)),
        ("records_fts", RECORDS_FTS_DDL.replace('IF NOT EXISTS ', '', 1)),
        ("record_queries", RECORD_QUERIES_DDL.replace('IF NOT EXISTS ', '', 1)),
        ("event_activity", EVENT_ACTIVITY_DDL.replace('IF NOT EXISTS ', '', 1)),
        ("memory_source_bindings", bindings_ddl(if_not_exists=False)),
        ("projection_outbox", projection_outbox_ddl(if_not_exists=False)),
        ("stamp_ledger", stamp_ledger_ddl(if_not_exists=False)),
        ("record_holds", record_holds_ddl(if_not_exists=False)),
        ("coactivation_edges", coactivation_edges_ddl(if_not_exists=False)),
        ("query_result_links", query_result_links_ddl(if_not_exists=False)),
        (
            "mirror_reconcile_state",
            mirror_reconcile_state_ddl(if_not_exists=False),
        ),
        (
            "durable_reference_index",
            durable_reference_index_ddl(if_not_exists=False),
        ),
    )
    for name, expected_ddl in checked_contracts:
        if not projection and name in QUERY_TABLES:
            continue
        actual_row = conn.execute(
            "SELECT sql FROM sqlite_master WHERE type = 'table' AND name = ?",
            (name,),
        ).fetchone()
        actual_ddl = None if actual_row is None else str(actual_row[0])
        try:
            matches_checked_contract = (
                actual_ddl is not None
                and sql_contract_tokens(actual_ddl)
                == sql_contract_tokens(expected_ddl)
            )
        except ValueError:
            matches_checked_contract = False
        if not matches_checked_contract:
            raise EncryptedSchemaMismatchError(
                f"encrypted {name} table does not match the current checked "
                "contract"
            )
    expected_indexes = EXPECTED_ENCRYPTED_INDEXES if projection else EXPECTED_ENCRYPTED_INDEXES - QUERY_INDEXES
    missing_indexes = sorted(expected_indexes - indexes)
    if missing_indexes:
        raise EncryptedSchemaMismatchError(
            "encrypted store is missing required indexes: " + ", ".join(missing_indexes)
        )
    unexpected_indexes = sorted(
        index
        for index in indexes - expected_indexes
        if not index.startswith('sqlite_autoindex_')
    )
    if unexpected_indexes:
        raise EncryptedSchemaMismatchError(
            'encrypted store contains indexes outside the current contract: '
            + ', '.join(unexpected_indexes)
        )
    for statement in INDEX_DDL:
        name = statement.split(' ON ', 1)[0].rsplit(' ', 1)[-1]
        if name not in expected_indexes:
            continue
        actual = conn.execute('SELECT sql FROM sqlite_master WHERE type=? AND name=?', ('index', name)).fetchone()[0]
        if sql_contract_tokens(actual) != sql_contract_tokens(statement.replace('IF NOT EXISTS ', '', 1)):
            raise EncryptedSchemaMismatchError(f'encrypted store index differs from its contract: {name}')
    # This was historically called one line after schema validation by the
    # backend. Keeping it inside the validator makes the public contract true:
    # callers cannot accidentally prove only DDL while skipping existing rows
    # that violate those exact CHECK constraints. It adds no store-open work.
    from daecore.sqlite_identity import require_database_integrity

    require_database_integrity(conn)


def init_encrypted_schema(conn: Any) -> None:
    """Provision a fresh store or verify an already-current one.

    This function never self-migrates or replaces an existing records table.
    """

    require_operation_authority(Authority.CANONICAL_STORE, Effect.MUTATE)
    tables, _indexes, _triggers, _views = _schema_inventory(conn)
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
    "DURABLE_REFERENCE_INDEX_DDL",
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
    "RUNTIME_STATE_DDL",
    "STAMP_LEDGER_DDL",
    "bindings_ddl",
    "durable_reference_index_ddl",
    "coactivation_edges_ddl",
    "events_ddl",
    "init_encrypted_schema",
    "mirror_reconcile_state_ddl",
    "open_store_snapshot",
    "projection_outbox_ddl",
    "query_result_links_ddl",
    "record_holds_ddl",
    "records_ddl",
    "read_encrypted_store_identity",
    "stamp_ledger_ddl",
    "validate_encrypted_schema",
]
