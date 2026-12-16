"""Single source of truth for the current encrypted memory-store schema.

Store open is deliberately non-migrating. A fresh database is provisioned at
the current schema; any other schema is refused.
"""

from __future__ import annotations

import re
import secrets
from collections.abc import Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from daecore.evidence_identity import (
    EvidenceKind,
    sql_reference_check,
)
from daecore.memory.canonical._returns import DISTINCT_RANK_MAX
from daecore.memory.canonical.citation_index import CITATION_INDEX_DDL
from daecore.memory.canonical.correction_schema import CORRECTION_INDEXES, CORRECTION_TABLES
from daecore.memory.canonical.imported_file_schema import IMPORTED_FILE_TABLES
from daecore.memory.canonical.name_schema import NAME_HISTORY_INDEXES, NAME_HISTORY_TABLES
from daecore.memory.canonical.query_projection import (
    EVENT_ACTIVITY_DDL,
    NOTES_FTS_DDL,
    QUERY_DDL,
    QUERY_INDEX_DDL,
    QUERY_TABLES,
    QUERY_TRIGGERS,
    RECORD_QUERIES_DDL,
    RECORDS_FTS_DDL,
    padded_time_sql,
)
from daecore.memory.canonical.retry_outcome_schema import INVOCATION_INDEX_DDL, INVOCATION_TABLES
from daecore.operations.context import require_operation_authority
from daecore.operations.contract import Authority, Effect
from daecore.schema_versions import MEMORY_SCHEMA_VERSION
from daecore.sqlite_identity import sql_contract_tokens

# Store 20 adds exact effective correction ownership. It requires payload 16.
# Local edit revisions and the publication epoch remain separate from exported
# memory bodies and their content identity. Records carry no classifier labels: each
# record keeps only the fingerprint of the text the classifier reads, and labels
# live in their own tables. It keeps store 16's exact-text owned identity and
# revision rules. Unused predecessor tables are absent. Intermediate development
# layouts are not supported store formats; one-time preparation is external to
# the runtime.
# Store 24 requires the payload-20 canceled correction representation.
# Store 26 keeps no query text in delivered-query occurrences.
# Store 27 requires the payload-21 notes, which no event records.
# Store 28 uses runtime identity alone for held-record revalidation.
# Store 29 retains assertion-bound, machine-local name observations.
# Store 30 retains the visibility rules behind name observations across rebuilds.
# Store 31 separates retained coverage from the latest checked scan's coverage.
# Store 32 accepts every nonempty canonical set of supported name kinds.
# Store 33 retains readers' acknowledgments of disappeared names.
# Store 34 retains every physical file candidate for a name observation, and
# requires the payload-22 correction events, whose reasons cite nothing.
# Store 35 indexes the memory IDs written in text and the words of notes.
# Store 36 keeps corrections, their participants, effects and cancellations as canonical rows.
# Store 37 records carried dates on standing corrections, routes on targets and undo time and attribution.
# Store 38 retains project descriptors and confirmed links across folder removal.
# Store 40 keeps no memory states and no return events; each delivered result
# says whether it counted as a distinct recall return. It requires payload 24.
ENCRYPTED_SCHEMA_VERSION = 40

def _table_name(value: str) -> str:
    if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", value) is None:
        raise ValueError(f"invalid SQL table name: {value!r}")
    return value


RECORD_COLUMNS = (
    "id",
    "incarnation_id",
    "state_revision",
    "content",
    "origin",
    "origin_subtype",
    "created_at",
    "updated_at",
    "superseded_by",
    "correction_revision_identity",
    "classifier_input_digest",
    "invalid_at",
    "closed_by",
    "closing_operation_key",
    "route_state",
    "route_incarnation_id",
    "pending_winner_for",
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
    _PENDING_CHECK = sql_reference_check("pending_winner_for", EvidenceKind.MEMORY)
    _CLOSED_BY_CHECK = sql_reference_check("closed_by", EvidenceKind.CORRECTION)
    return f"""
CREATE TABLE {existence}{table} (
    id                           TEXT PRIMARY KEY CHECK (
        {_ID_CHECK}
    ),
    incarnation_id               TEXT NOT NULL UNIQUE CHECK (
        length(incarnation_id) = 64
        AND incarnation_id NOT GLOB '*[^0-9a-f]*'
    ),
    state_revision               INTEGER NOT NULL DEFAULT 1 CHECK (
        typeof(state_revision) = 'integer' AND state_revision >= 1
    ),
    content                      TEXT NOT NULL,
    origin                       TEXT NOT NULL CHECK (
        origin IN ('authored', 'imported')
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
    classifier_input_digest      BLOB NOT NULL CHECK (
        typeof(classifier_input_digest) = 'blob' AND length(classifier_input_digest) = 32
    ),
    invalid_at                   TEXT,
    closed_by                    TEXT CHECK (
        closed_by IS NULL OR ({_CLOSED_BY_CHECK})
    ),
    closing_operation_key        INTEGER REFERENCES correction_operations(operation_key)
                                 ON DELETE SET NULL DEFERRABLE INITIALLY DEFERRED,
    route_state                  TEXT CHECK (route_state IN ('terminal','successor','unavailable')),
    route_incarnation_id         TEXT CHECK (route_incarnation_id IS NULL OR
                                 (length(route_incarnation_id)=64 AND route_incarnation_id NOT GLOB '*[^0-9a-f]*')),
    pending_winner_for           TEXT CHECK (
        pending_winner_for IS NULL OR ({_PENDING_CHECK})
    ),
    schema_version               INTEGER NOT NULL CHECK (
        schema_version = {MEMORY_SCHEMA_VERSION}
    ),
    payload                      TEXT NOT NULL,
    document                     TEXT GENERATED ALWAYS AS (
        CASE WHEN json_valid(payload) THEN
            json_set(payload, '$.invalid_at', invalid_at, '$.closed_by', closed_by, '$.superseded_by', superseded_by,
                '$.succession', json(CASE WHEN route_state IS NULL THEN NULL
                    WHEN superseded_by IS NULL THEN json_object('state', route_state)
                    ELSE json_object('state', route_state, 'target_id', superseded_by,
                                     'target_incarnation_id', route_incarnation_id) END))
        ELSE payload END
    ) VIRTUAL,
    CHECK (
        origin_subtype IS NOT NULL
        AND length(origin_subtype) BETWEEN 1 AND 64
        AND origin_subtype NOT GLOB '*[^a-z0-9_-]*'
        AND substr(origin_subtype, 1, 1) GLOB '[a-z]'
    ),
    CHECK (
        (origin = 'authored' AND substr(id, 1, 4) = 'mem_')
        OR (origin = 'imported' AND substr(id, 1, 4) = 'imp_')
    ),
    CHECK (pending_winner_for IS NULL OR (invalid_at IS NULL AND superseded_by IS NULL)),
    CHECK (closed_by IS NULL OR (origin = 'authored' AND invalid_at IS NOT NULL AND pending_winner_for IS NULL))
)
"""


RECORDS_DDL = records_ddl()


def events_ddl(table: str = "events", *, if_not_exists: bool = True) -> str:
    # rowid is durable append order. Payload/reason scrubs amend the existing
    # row, never append it again across a receipt or history boundary.
    """Render the checked current events table for a validated identifier."""

    from daecore.memory.records.contracts import MemoryEventType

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
    op           TEXT NOT NULL CHECK(op IN ('upsert', 'delete', 'links')),
    enqueued_at  TEXT NOT NULL,
    attempts     INTEGER NOT NULL DEFAULT 0,
    last_error   TEXT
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
    runtime_identity        TEXT NOT NULL,
    record_schema_version   INTEGER,
    created_at              TEXT NOT NULL,
    last_checked_at         TEXT NOT NULL
)
"""

# Response-write ledger: one row per committed completion. The
# uniqueness constraint makes duplicate completion a successful
# no-op, and the row survives later query-occurrence erasure so a replayed
# completion can never recreate deleted evidence.
RESPONSE_WRITES_DDL = """
CREATE TABLE IF NOT EXISTS response_writes (
    response_id  TEXT PRIMARY KEY,
    committed_at TEXT NOT NULL
)
"""

# Delivery evidence: one occurrence per completed response write, saying when,
# with which focus and for which requester a recall was answered. It keeps no
# query text; the query log is the only record of what was asked.
QUERY_OCCURRENCES_DDL = """
CREATE TABLE IF NOT EXISTS query_occurrences (
    occurrence_id       TEXT PRIMARY KEY,
    focus               TEXT,
    created_at          TEXT NOT NULL,
    requester           TEXT,
    retrieval_identity  TEXT,
    response_id         TEXT NOT NULL UNIQUE,
    schema_version      INTEGER NOT NULL,
    payload             TEXT NOT NULL
)
"""

# One row per actually delivered result of an occurrence: exact public
# memory identity, kind, final visible rank, and score identity.
# ``counted`` marks a distinct recall return: the current wording of a saved
# memory, marked confident at a top rank, a day after its previous one.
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
    final_rank         INTEGER NOT NULL CHECK (typeof(final_rank) = 'integer' AND final_rank >= 1),
    score_kind         TEXT,
    counted            INTEGER NOT NULL CHECK (typeof(counted) = 'integer' AND counted IN (0, 1)),
    CHECK (counted = 0 OR (
        kind = 'owned_memory' AND final_rank <= {DISTINCT_RANK_MAX}
        AND revision_identity IS NOT NULL AND length(revision_identity) = 64
        AND revision_identity NOT GLOB '*[^0-9a-f]*'
    )),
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


PROJECTION_OUTBOX_DDL = projection_outbox_ddl()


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


def durable_reference_index_ddl(table: str = "durable_reference_index", *, if_not_exists: bool = True) -> str:
    """Render the reverse index for structured memory references.

    Record and event payloads can name another owned memory in metadata,
    lineage, or merge state, and can cite owned or mirrored memory.
    Permanent erasure and native-source disconnect use this index to
    find only affected survivors instead of decoding the whole store while
    holding the writer transaction. ``owner`` says which part of the
    row's record or event makes the reference: a body's citations, any
    other structural pointer, an exact succession binding, or a memory ID
    its decoded text spells, shortened or not, which only marks text for a
    reader to parse. Erasure never rewrites text, so it leaves those rows.

    Each correction is indexed under its internal key in decimal.
    """

    table = _table_name(table)
    existence = "IF NOT EXISTS " if if_not_exists else ""
    return f"""
CREATE TABLE {existence}{table} (
    owner_kind TEXT NOT NULL CHECK (owner_kind IN ('record', 'event', 'operation')),
    owner_id   TEXT NOT NULL,
    owner      TEXT NOT NULL CHECK (
        owner IN ('body', 'structure', 'succession', 'written')
    ),
    target_id  TEXT NOT NULL CHECK (
        (owner='written' AND {sql_reference_check("target_id", EvidenceKind.MEMORY, lookup=True)})
        OR (owner!='written' AND {sql_reference_check("target_id", _MEMORY_KINDS)})
    ),
    target_incarnation_id TEXT NOT NULL DEFAULT '' CHECK (
        (owner='succession' AND length(target_incarnation_id)=64
         AND target_incarnation_id NOT GLOB '*[^0-9a-f]*')
        OR (owner!='succession' AND target_incarnation_id='')
    ),
    PRIMARY KEY (owner_kind, owner_id, owner, target_id, target_incarnation_id),
    CHECK (owner!='succession' OR ({sql_reference_check('target_id', EvidenceKind.MEMORY)})),
    CHECK (
        (owner_kind = 'record' AND (
            {sql_reference_check("owner_id", _MEMORY_KINDS)}
        ))
        OR (owner_kind = 'event' AND (
            {sql_reference_check("owner_id", EvidenceKind.EVENT)}
        ))
        OR (owner_kind = 'operation' AND owner != 'body'
            AND owner_id = CAST(CAST(owner_id AS INTEGER) AS TEXT)
            AND CAST(owner_id AS INTEGER) > 0)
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

_INPUT_DIGEST_CHECK = "typeof(input_digest) = 'blob' AND length(input_digest) = 32"
_CONTRACT_CHECK = "length(contract) = 64 AND contract NOT GLOB '*[^0-9a-f]*'"

# Classifier labels are derived data keyed by the text they describe, never a
# property of a record or passage: one row per (input fingerprint, classifier
# contract), written once and never replaced. Retry rows only delay work; a
# missing label row is what makes an input owed.
FACET_LABELS_DDL = f"""
CREATE TABLE IF NOT EXISTS facet_labels (
    input_digest        BLOB NOT NULL CHECK ({_INPUT_DIGEST_CHECK}),
    contract            TEXT NOT NULL CHECK ({_CONTRACT_CHECK}),
    content_types       TEXT NOT NULL,
    posteriors          TEXT NOT NULL,
    classifier_version  TEXT NOT NULL,
    tau_version         TEXT NOT NULL,
    labeled_at          TEXT NOT NULL,
    PRIMARY KEY (input_digest, contract)
) WITHOUT ROWID
"""

FACET_LABEL_ATTEMPTS_DDL = f"""
CREATE TABLE IF NOT EXISTS facet_label_attempts (
    input_digest     BLOB NOT NULL CHECK ({_INPUT_DIGEST_CHECK}),
    contract         TEXT NOT NULL CHECK ({_CONTRACT_CHECK}),
    attempts         INTEGER NOT NULL CHECK (attempts >= 1),
    next_attempt_at  TEXT NOT NULL,
    last_error       TEXT NOT NULL,
    PRIMARY KEY (input_digest, contract)
) WITHOUT ROWID
"""

WORKSPACE_ALIASES_DDL = """
CREATE TABLE IF NOT EXISTS workspace_aliases (
    original_id TEXT PRIMARY KEY NOT NULL,
    display_name TEXT NOT NULL CHECK(length(display_name) > 0),
    remote TEXT,
    from_label TEXT NOT NULL CHECK(length(from_label) > 0),
    first_export_id TEXT,
    linked_id TEXT REFERENCES workspace_aliases(original_id),
    minted_here INTEGER NOT NULL CHECK(minted_here IN (0, 1)),
    CHECK(linked_id IS NULL OR linked_id <> original_id),
    CHECK((first_export_id IS NULL) = (minted_here = 1))
)
""".strip()

CURRENT_DDL = (
    WORKSPACE_ALIASES_DDL,
    EVENTS_DDL,
    META_DDL,
    PROJECTION_OUTBOX_DDL,
    RECORD_HOLDS_DDL,
    RESPONSE_WRITES_DDL,
    QUERY_OCCURRENCES_DDL,
    QUERY_RESULT_LINKS_DDL,
    MIRROR_RECONCILE_STATE_DDL,
    DURABLE_REFERENCE_INDEX_DDL,
    RUNTIME_STATE_DDL,
    FACET_LABELS_DDL,
    FACET_LABEL_ATTEMPTS_DDL,
    *NAME_HISTORY_TABLES.values(),
    *IMPORTED_FILE_TABLES.values(),
    *INVOCATION_TABLES.values(),
    *CORRECTION_TABLES.values(),
    *QUERY_DDL,
)

REFERENCE_INDEXES = (
    "CREATE INDEX IF NOT EXISTS idx_durable_reference_target "
    "ON durable_reference_index(target_id, owner_kind, owner_id)",
    "CREATE INDEX IF NOT EXISTS idx_durable_succession_instance "
    "ON durable_reference_index(target_id, target_incarnation_id, owner_kind, owner_id) WHERE owner='succession'",
)

INDEX_DDL = (
    "CREATE INDEX IF NOT EXISTS idx_workspace_aliases_linked ON workspace_aliases(linked_id)",
    *REFERENCE_INDEXES,
    *CORRECTION_INDEXES,
    *QUERY_INDEX_DDL,
    *INVOCATION_INDEX_DDL,
    *NAME_HISTORY_INDEXES,
    "CREATE INDEX IF NOT EXISTS idx_records_origin ON records(origin, origin_subtype)",
    "CREATE INDEX IF NOT EXISTS idx_records_superseded_by ON records(superseded_by, id)",
    "CREATE INDEX IF NOT EXISTS idx_records_classifier_input ON records(classifier_input_digest)",
    "CREATE INDEX IF NOT EXISTS idx_events_record_id ON events(record_id, event_type)",
    "CREATE INDEX IF NOT EXISTS idx_events_created_at ON events(created_at)",
    f"CREATE INDEX IF NOT EXISTS idx_events_record_time ON events(record_id, {padded_time_sql('created_at')} DESC)",
    "CREATE INDEX IF NOT EXISTS idx_projection_outbox_enqueued ON projection_outbox(enqueued_at, seq)",
    "CREATE INDEX IF NOT EXISTS idx_query_result_links_occurrence "
    "ON query_result_links(occurrence_id)",
    "CREATE INDEX IF NOT EXISTS idx_query_result_links_memory "
    "ON query_result_links(memory_id)",
    # A memory's distinct returns, read inside each recording transaction:
    # their number stays small however often recall returns the memory.
    "CREATE INDEX IF NOT EXISTS idx_query_result_links_counted "
    "ON query_result_links(memory_id, occurrence_id) WHERE counted = 1",
)

EXPECTED_ENCRYPTED_TABLES = frozenset(
    {
        "workspace_aliases",
        "records",
        "events",
        "daecore_meta",
        "projection_outbox",
        "record_holds",
        "response_writes",
        "query_occurrences",
        "query_result_links",
        "mirror_reconcile_state",
        "durable_reference_index",
        "runtime_state",
        "facet_labels",
        "facet_label_attempts",
        *NAME_HISTORY_TABLES,
        *IMPORTED_FILE_TABLES,
        *CORRECTION_TABLES,
        *INVOCATION_TABLES,
        *QUERY_TABLES,
    }
)
EXPECTED_ENCRYPTED_INDEXES = frozenset(
    statement.split(" ON ", 1)[0].rsplit(" ", 1)[-1] for statement in INDEX_DDL
)


# Bookkeeping and derived tables. Labels are derived from the restored text
# and dropped after a restore, so labeling never makes a store worth a new
# checkpoint or counts as restorable content.
NON_RESTORABLE_TABLES = frozenset(
    {"daecore_meta", "projection_outbox", "imported_file_publications", "runtime_state", "facet_labels",
     "facet_label_attempts"}
)


class EncryptedSchemaMismatchError(RuntimeError):
    """Existing encrypted store does not match the current runtime schema."""


@dataclass(frozen=True)
class StoreRead:
    """One whole read of a store, kept by a caller that holds the store unchanged."""

    path: Path
    identity: Mapping[str, object]


@contextmanager
def open_store_snapshot(path: Path, key: bytes, *, immutable: bool = False, prove_rows: bool = True):
    """Inspect one validated, read-only store snapshot through checkpoint reads.

    ``immutable`` is only for caller-held, self-contained checkpoint files;
    it avoids sidecar writes and refuses any uncheckpointed WAL. With
    ``prove_rows=False`` only the store's structure is validated.
    """
    from daecore.storage.database import open_encrypted_db

    conn = open_encrypted_db(path, key, mode='snapshot-ro' if immutable else 'recovery-ro')
    try:
        conn.execute('BEGIN')
        (validate_encrypted_schema if prove_rows else validate_encrypted_structure)(conn)
        yield conn
    finally:
        try:
            conn.rollback()
        finally:
            conn.close()


def _canonical_row_count(conn: Any) -> int:
    tables = tuple(
        str(row[0])
        for row in conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' "
            "AND name NOT LIKE 'sqlite_%' ORDER BY name"
        ).fetchall()
        if str(row[0]) not in NON_RESTORABLE_TABLES | QUERY_TABLES
    )
    total = 0
    for table in tables:
        quoted = '"' + table.replace('"', '""') + '"'
        total += int(conn.execute(f"SELECT COUNT(*) FROM {quoted}").fetchone()[0])
    return total


def read_encrypted_store_identity(conn: Any) -> dict[str, object]:
    """Read identity and counts from the caller's validated transaction.

    One pass over the rows gives every digest: ``whole_sha256`` covers all
    tables, ``semantic_sha256`` leaves out what queries derive, and
    ``change_sha256`` holds only what a restore brings back.
    """
    from daecore.sqlite_identity import DigestView, semantic_database_digests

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
    floor_row = conn.execute(
        "SELECT value FROM daecore_meta WHERE key='erasure_generation_floor'",
    ).fetchone()
    whole, semantic, change = semantic_database_digests(conn, (
        DigestView(),
        DigestView(QUERY_TABLES),
        DigestView(NON_RESTORABLE_TABLES | QUERY_TABLES, schemas=False),
    ))
    return {
        'semantic_sha256': semantic,
        'whole_sha256': whole,
        'change_sha256': change,
        'schema_version': str(schema_row[0]),
        'record_count': record_count,
        'canonical_row_count': _canonical_row_count(conn),
        'projection_outbox_count': int(outbox_row[0]),
        'projection_outbox_max_seq': int(outbox_row[1]),
        'erasure_generation_floor': None if floor_row is None else floor_row[0],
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
    """Validate the exact current store without changing durable state: its structure, then
    SQLite's own checks of every row.

    The row proof lives here rather than with callers, so no caller proves only the
    declared structure by accident while existing rows break those exact CHECK constraints.
    """
    validate_encrypted_structure(conn)
    from daecore.sqlite_identity import require_database_integrity

    require_database_integrity(conn)


def validate_encrypted_structure(conn: Any) -> None:
    """Validate the current store's versions, tables, columns, indexes and triggers without
    proving its rows, which takes longer as the store grows.

    Three readers call this alone: counts shown at a glance, the background service's
    five-minute memory inspection, beside its hourly proof of every row, and the first reads
    after a planned stop, beside the proof they run ahead of. Every other reader is admitted
    by :func:`validate_encrypted_schema`.
    """
    tables, indexes, triggers, views = _schema_inventory(conn)
    # Serving and checkpoint inspection admit the same current schema.
    if 'daecore_meta' not in tables:
        raise EncryptedSchemaMismatchError(
            'encrypted store is missing required table: daecore_meta'
        )
    versions = dict(conn.execute(
        "SELECT key, value FROM daecore_meta WHERE key IN "
        "('encrypted_schema_version', 'memory_schema_version')",
    ))
    for key, version, label in (
        ('encrypted_schema_version', ENCRYPTED_SCHEMA_VERSION, 'encrypted store'),
        ('memory_schema_version', MEMORY_SCHEMA_VERSION, 'memory payload'),
    ):
        actual_version = str(versions.get(key, '')).strip()
        if actual_version != str(version):
            raise EncryptedSchemaMismatchError(
                f"{label} schema version mismatch: "
                f"runtime={version}, store={actual_version or 'missing'}"
                "; this runtime only opens the current store schema. Convert the "
                "store before starting this runtime; the failed open did not change it"
            )
    from daecore.memory.canonical._revisions import PUBLICATION_EPOCH_KEY, checked_epoch
    from daecore.memory.canonical.errors import MemoryStoreIntegrityError

    revision = conn.execute("SELECT value FROM daecore_meta WHERE key='project_link_revision'").fetchone()
    if revision is None or not isinstance(revision[0], str) or not revision[0].isascii() or not revision[0].isdecimal():
        raise EncryptedSchemaMismatchError('encrypted store has an invalid project link revision')
    epoch = conn.execute('SELECT value FROM daecore_meta WHERE key=?', (PUBLICATION_EPOCH_KEY,)).fetchone()
    try:
        checked_epoch(epoch[0] if epoch is not None else None)
    except MemoryStoreIntegrityError as exc:
        raise EncryptedSchemaMismatchError(str(exc)) from exc
    expected_tables = EXPECTED_ENCRYPTED_TABLES
    missing_tables = sorted(expected_tables - tables)
    if missing_tables:
        raise EncryptedSchemaMismatchError(
            "encrypted store is missing required tables: " + ", ".join(missing_tables)
        )
    unexpected_tables = sorted(
        # These are engine-owned bookkeeping, not application format changes.
        tables - expected_tables - {'sqlite_sequence', 'sqlite_stat1', 'sqlite_stat4'}
    )
    if unexpected_tables:
        raise EncryptedSchemaMismatchError(
            'encrypted store contains tables outside the current contract: '
            + ', '.join(unexpected_tables)
        )
    expected_triggers = {
        sql_contract_tokens(statement.replace('IF NOT EXISTS ', '', 1))[2]: statement
        for statement in QUERY_TRIGGERS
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
        *((name, ddl.replace('IF NOT EXISTS ', '', 1)) for name, ddl in CORRECTION_TABLES.items()),
        *((name, ddl.replace('IF NOT EXISTS ', '', 1)) for name, ddl in NAME_HISTORY_TABLES.items()),
        *((name, ddl.replace('IF NOT EXISTS ', '', 1)) for name, ddl in IMPORTED_FILE_TABLES.items()),
        *((name, ddl.replace('IF NOT EXISTS ', '', 1)) for name, ddl in INVOCATION_TABLES.items()),
        ("records", records_ddl(if_not_exists=False)),
        ("events", events_ddl(if_not_exists=False)),
        ("records_fts", RECORDS_FTS_DDL.replace('IF NOT EXISTS ', '', 1)),
        ("notes_fts", NOTES_FTS_DDL.replace('IF NOT EXISTS ', '', 1)),
        ("record_queries", RECORD_QUERIES_DDL.replace('IF NOT EXISTS ', '', 1)),
        ("event_activity", EVENT_ACTIVITY_DDL.replace('IF NOT EXISTS ', '', 1)),
        ("workspace_aliases", WORKSPACE_ALIASES_DDL.replace('IF NOT EXISTS ', '', 1)),
        ("canonical_citations", CITATION_INDEX_DDL.replace('IF NOT EXISTS ', '', 1)),
        ("projection_outbox", projection_outbox_ddl(if_not_exists=False)),
        ("facet_labels", FACET_LABELS_DDL.replace('IF NOT EXISTS ', '', 1)),
        ("facet_label_attempts", FACET_LABEL_ATTEMPTS_DDL.replace('IF NOT EXISTS ', '', 1)),
        ("record_holds", record_holds_ddl(if_not_exists=False)),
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
    expected_indexes = EXPECTED_ENCRYPTED_INDEXES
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


def init_encrypted_schema(conn: Any) -> None:
    """Provision a fresh store or verify an already-current one.

    This function never self-migrates or replaces an existing records table.
    """

    require_operation_authority(Authority.CANONICAL_STORE, Effect.MUTATE)
    _initialize_schema(conn)


def _initialize_schema(conn: Any) -> None:
    """Provision or validate the connection admitted by its live or disposable writer."""
    from daecore.memory.canonical._revisions import PUBLICATION_EPOCH_KEY
    from daecore.sqlite_space import install_pointer_map

    if conn.execute('SELECT 1 FROM sqlite_master LIMIT 1').fetchone() is None:
        install_pointer_map(conn)
    conn.execute('BEGIN IMMEDIATE')
    try:
        tables, indexes, triggers, views = _schema_inventory(conn)
        if tables - {'sqlite_sequence'} or indexes or triggers or views:
            validate_encrypted_schema(conn)
        else:
            conn.execute(RECORDS_DDL)
            for statement in CURRENT_DDL:
                conn.execute(statement)
            for statement in INDEX_DDL:
                conn.execute(statement)
            conn.executemany(
                "INSERT INTO daecore_meta(key, value) VALUES (?, ?)",
                (("encrypted_schema_version", str(ENCRYPTED_SCHEMA_VERSION)),
                 ("memory_schema_version", str(MEMORY_SCHEMA_VERSION)),
                 ("project_link_revision", "0"),
                 (PUBLICATION_EPOCH_KEY, secrets.token_hex(32))),
            )
            validate_encrypted_schema(conn)
        conn.commit()
    except BaseException:
        conn.rollback()
        raise


__all__ = [
    "CURRENT_DDL",
    "RESPONSE_WRITES_DDL",
    "DURABLE_REFERENCE_INDEX_DDL",
    "ENCRYPTED_SCHEMA_VERSION",
    "EVENTS_DDL",
    "EXPECTED_ENCRYPTED_INDEXES",
    "EXPECTED_ENCRYPTED_TABLES",
    "EncryptedSchemaMismatchError",
    "INDEX_DDL",
    "REFERENCE_INDEXES",
    "META_DDL",
    "MIRROR_RECONCILE_STATE_DDL",
    "PROJECTION_OUTBOX_DDL",
    "QUERY_OCCURRENCES_DDL",
    "QUERY_RESULT_LINKS_DDL",
    "RECORD_COLUMNS",
    "RECORD_HOLDS_DDL",
    "RECORDS_DDL",
    "RUNTIME_STATE_DDL",
    "durable_reference_index_ddl",
    "events_ddl",
    "NON_RESTORABLE_TABLES",
    "StoreRead",
    "init_encrypted_schema",
    "mirror_reconcile_state_ddl",
    "open_store_snapshot",
    "projection_outbox_ddl",
    "query_result_links_ddl",
    "record_holds_ddl",
    "records_ddl",
    "read_encrypted_store_identity",
    "validate_encrypted_schema",
    "validate_encrypted_structure",
]
