"""Single source of truth for the current retrieval-index schema."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path

from daecore.evidence_identity import EvidenceKind, sql_reference_check
from daecore.schema_versions import INDEX_SCHEMA_VERSION as SCHEMA_VERSION

PROJECTION_IDENTITY_SCHEMA = "stable-projection-identity.v1"
PROJECTION_VERSION = "corpus-projection.v1"
INGESTION_REPORT_SCHEMA = "ingestion-report.v1"


@dataclass(frozen=True)
class CorpusRevisionIdentity:
    source_uid: str
    revision_occurrence_id: str
    content_revision_id: str
    content_blob_id: str


@dataclass(frozen=True)
class MemoryProjectionIdentity:
    source_uid: str
    revision_occurrence_id: str
    content_revision_id: str
    content_blob_id: str
    atom_identity: str
    passage_content_hash: str
    qrel_target_id: str

# SHA-256 identities are stored as 32 bytes and exposed under these names as
# lowercase hex through virtual columns, so readers keep the hex form while
# the table and its indexes hold half the bytes. Writers, indexes and lookups
# use the stored column; a virtual column has no index and hides from
# ``PRAGMA table_info``.
CHUNK_DIGEST_COLUMNS = (
    "qrel_target_id",
    "source_uid",
    "revision_occurrence_id",
    "content_revision_id",
    "content_blob_id",
    "atom_identity",
    "passage_content_hash",
    "parent_qrel_target_id",
    "parent_content_hash",
    "content_ref",
)


def digest_column(name: str) -> str:
    """The stored 32-byte column behind one hex identity column."""
    return name + "_bytes"


CHUNK_DIGEST_STORAGE = tuple(digest_column(name) for name in CHUNK_DIGEST_COLUMNS)


def drop_digest_storage(row: dict) -> dict:
    """Remove the stored digest bytes from a whole chunk row; the hex identities stay."""
    for column in CHUNK_DIGEST_STORAGE:
        row.pop(column, None)
    return row


_DIGEST_HEX = re.compile(r"[0-9a-f]{64}")


def digest_bytes(name: str, value: object) -> bytes:
    """The 32 bytes of one lowercase hex SHA-256 identity, refused otherwise."""
    if not isinstance(value, str) or _DIGEST_HEX.fullmatch(value) is None:
        raise ValueError(f"{name} must be a lowercase SHA-256 hex digest")
    return bytes.fromhex(value)


def _digest_column_ddl(name: str, *, unique: bool = False) -> str:
    stored = digest_column(name)
    constraint = " UNIQUE" if unique else ""
    return (
        f"{stored:<28} BLOB NOT NULL{constraint} CHECK (\n"
        f"        typeof({stored}) = 'blob' AND length({stored}) = 32\n"
        f"    ),\n"
        f"    {name:<28} TEXT GENERATED ALWAYS AS (lower(hex({stored}))) VIRTUAL"
    )


# The stored columns in canonical order: the insert list, the layout check
# and the publication membership digest all read this tuple.
CHUNK_COLUMNS = (
    "id",
    "qrel_target_id_bytes",
    "source_uid_bytes",
    "revision_occurrence_id_bytes",
    "content_revision_id_bytes",
    "content_blob_id_bytes",
    "atom_identity_bytes",
    "passage_content_hash_bytes",
    "projection_version",
    "geometry_version",
    "parent_id",
    "parent_qrel_target_id_bytes",
    "parent_content_hash_bytes",
    "passage_ordinal",
    "passage_count",
    "source",
    "source_path",
    "section_path",
    "content_ref_bytes",
    "content_length",
    "header_length",
    "date",
    "type",
    "title",
    "metadata",
    "content_type",
    "content_types",
    "facet_confidence",
    "facet_posteriors",
    "classifier_version",
    "tau_version",
    "memory_id",
    "correction_revision_identity",
    "workspace_id",
    "origin",
    "origin_subtype",
    "corpus_state",
    "corpus_state_reason",
    "zone",
    "valid_at",
    "invalid_at",
    "corpus_date",
    "source_authored_at",
    "observed_at",
    "served_from",
    "served_to",
    "edit_episode_id",
    "edit_episode_policy_id",
    "edit_episode_last_change_at",
    "edit_episode_closed_at",
    "edit_episode_close_reason",
    "edit_episode_successor_id",
    "coverage_state",
    "coverage_gap_evidence",
    "clock_confidence",
    "provisional",
    "created_at",
    "updated_at",
)
assert set(CHUNK_DIGEST_STORAGE) <= set(CHUNK_COLUMNS)

# The classifier-owned facet stamp columns. Deferred (candidate-build) staging
# leaves these NULL on insert and PRESERVES existing values on upsert: a
# resumed re-walk over an already-classified candidate must not erase durable
# inference work when a row's identity (content/path/section/workspace) is
# unchanged. The facet pass and passage inheritance write exactly this set.
FACET_STAMP_COLUMNS = (
    "content_type",
    "content_types",
    "facet_confidence",
    "corpus_date",
    "facet_posteriors",
    "classifier_version",
    "tau_version",
    "zone",
)


INGESTION_REPORTS_DDL = """
CREATE TABLE IF NOT EXISTS ingestion_reports (
    workspace_id                  TEXT PRIMARY KEY,
    report_schema                 TEXT NOT NULL,
    admission_snapshot_sha256     TEXT CHECK (
        admission_snapshot_sha256 IS NULL OR (
            length(admission_snapshot_sha256) = 64
            AND admission_snapshot_sha256 NOT GLOB '*[^0-9a-f]*'
        )
    ),
    source_snapshot_sha256        TEXT CHECK (
        source_snapshot_sha256 IS NULL OR (
            length(source_snapshot_sha256) = 64
            AND source_snapshot_sha256 NOT GLOB '*[^0-9a-f]*'
        )
    ),
    ignore_sha256                 TEXT CHECK (
        ignore_sha256 IS NULL OR (
            length(ignore_sha256) = 64
            AND ignore_sha256 NOT GLOB '*[^0-9a-f]*'
        )
    ),
    source_manifest_sha256        TEXT NOT NULL CHECK (
        length(source_manifest_sha256) = 64
        AND source_manifest_sha256 NOT GLOB '*[^0-9a-f]*'
    ),
    enumeration_complete          INTEGER NOT NULL CHECK (enumeration_complete IN (0, 1)),
    enumeration_error             TEXT,
    directories_seen              INTEGER NOT NULL CHECK (directories_seen >= 0),
    files_seen                    INTEGER NOT NULL CHECK (files_seen >= 0),
    prototype_fingerprint         TEXT,
    embedder_fingerprint          TEXT,
    student_fingerprint           TEXT,
    entry_accumulator             TEXT NOT NULL CHECK (
        length(entry_accumulator) = 768
        AND entry_accumulator NOT GLOB '*[^0-9a-f]*'
    ),
    source_accumulator            TEXT NOT NULL CHECK (
        length(source_accumulator) = 768
        AND source_accumulator NOT GLOB '*[^0-9a-f]*'
    ),
    admission_candidates          INTEGER NOT NULL DEFAULT 0 CHECK (admission_candidates >= 0),
    admitted_files                INTEGER NOT NULL DEFAULT 0 CHECK (admitted_files >= 0),
    rejected_files                INTEGER NOT NULL DEFAULT 0 CHECK (rejected_files >= 0),
    flagged_files                 INTEGER NOT NULL DEFAULT 0 CHECK (flagged_files >= 0),
    walker_excluded               INTEGER NOT NULL DEFAULT 0 CHECK (walker_excluded >= 0),
    parser_files                  INTEGER NOT NULL DEFAULT 0 CHECK (parser_files >= 0),
    nonparsed_files               INTEGER NOT NULL DEFAULT 0 CHECK (nonparsed_files >= 0),
    zero_chunk_files              INTEGER NOT NULL DEFAULT 0 CHECK (zero_chunk_files >= 0),
    emitted_chunks                INTEGER NOT NULL DEFAULT 0 CHECK (emitted_chunks >= 0),
    complete                      INTEGER NOT NULL DEFAULT 0 CHECK (complete IN (0, 1)),
    report_sha256                 TEXT CHECK (
        report_sha256 IS NULL OR (
            length(report_sha256) = 64
            AND report_sha256 NOT GLOB '*[^0-9a-f]*'
        )
    ),
    finalized_at                  TEXT
)
"""


INGESTION_REPORT_ENTRIES_DDL = """
CREATE TABLE IF NOT EXISTS ingestion_report_entries (
    workspace_id                  TEXT NOT NULL,
    entry_kind                    TEXT NOT NULL CHECK (
        entry_kind IN ('admission', 'walker', 'parser')
    ),
    source_name                   TEXT NOT NULL DEFAULT '',
    source_path                   TEXT NOT NULL,
    origin                        TEXT CHECK (origin IN ('declared', 'discovered')),
    origin_subtype                TEXT CHECK (
        origin_subtype IS NULL OR origin_subtype IN ('cascade', 'convention')
    ),
    verdict                       TEXT CHECK (verdict IS NULL OR verdict IN ('admit', 'reject')),
    stage                         TEXT,
    reason                        TEXT NOT NULL,
    flagged                       INTEGER NOT NULL DEFAULT 0 CHECK (flagged IN (0, 1)),
    margin                        REAL,
    parser_name                   TEXT,
    parser_shape                  TEXT,
    parser_band                   TEXT,
    parser_disposition            TEXT CHECK (
        parser_disposition IS NULL OR parser_disposition IN (
            'parsed', 'empty', 'unreadable', 'malformed', 'unsupported'
        )
    ),
    input_content_sha256          TEXT CHECK (
        input_content_sha256 IS NULL OR (
            length(input_content_sha256) = 64
            AND input_content_sha256 NOT GLOB '*[^0-9a-f]*'
        )
    ),
    input_bytes                   INTEGER CHECK (input_bytes IS NULL OR input_bytes >= 0),
    records_seen                  INTEGER NOT NULL DEFAULT 0 CHECK (records_seen >= 0),
    records_emitted               INTEGER NOT NULL DEFAULT 0 CHECK (records_emitted >= 0),
    skipped_records               INTEGER NOT NULL DEFAULT 0 CHECK (skipped_records >= 0),
    malformed_records             INTEGER NOT NULL DEFAULT 0 CHECK (malformed_records >= 0),
    chunk_count                   INTEGER CHECK (chunk_count IS NULL OR chunk_count >= 0),
    entry_sha256                  TEXT NOT NULL CHECK (
        length(entry_sha256) = 64
        AND entry_sha256 NOT GLOB '*[^0-9a-f]*'
    ),
    PRIMARY KEY (workspace_id, entry_kind, source_name, source_path),
    FOREIGN KEY (workspace_id) REFERENCES ingestion_reports(workspace_id) ON DELETE CASCADE
)
"""

INGESTION_REPORT_PATH_INDEX_DDL = """
CREATE INDEX IF NOT EXISTS idx_ingestion_report_path_workspace
ON ingestion_report_entries(source_path, workspace_id)
"""


def chunks_ddl(table: str = "chunks", *, if_not_exists: bool = True) -> str:
    """Render the checked current chunks table for a validated SQL identifier."""

    if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", table) is None:
        raise ValueError(f"invalid chunks table name: {table!r}")
    existence = "IF NOT EXISTS " if if_not_exists else ""
    # A corpus row is addressed as corpus evidence; a memory projection row
    # keeps the reference it mirrors. Imported memory is projected exactly as
    # owned memory is -- it is searchable evidence -- so both memory
    # namespaces are admitted here, while WHO may change the record stays a
    # question for the record's own authority, not for the index.
    _MEMORY_KINDS = (EvidenceKind.MEMORY, EvidenceKind.IMPORTED)
    _ID_CHECK = sql_reference_check("id", (EvidenceKind.CORPUS, *_MEMORY_KINDS))
    _PARENT_CHECK = sql_reference_check("parent_id", EvidenceKind.CORPUS)
    _MEMORY_CHECK = sql_reference_check("memory_id", _MEMORY_KINDS)
    return f"""
CREATE TABLE {existence}{table} (
    id                           TEXT PRIMARY KEY CHECK (
        {_ID_CHECK}
    ),
    {_digest_column_ddl("qrel_target_id", unique=True)},
    {_digest_column_ddl("source_uid")},
    {_digest_column_ddl("revision_occurrence_id")},
    {_digest_column_ddl("content_revision_id")},
    {_digest_column_ddl("content_blob_id")},
    {_digest_column_ddl("atom_identity")},
    {_digest_column_ddl("passage_content_hash")},
    projection_version           TEXT NOT NULL,
    geometry_version             TEXT NOT NULL,
    parent_id                    TEXT NOT NULL,
    {_digest_column_ddl("parent_qrel_target_id")},
    {_digest_column_ddl("parent_content_hash")},
    passage_ordinal              INTEGER NOT NULL CHECK (passage_ordinal >= 0),
    passage_count                INTEGER NOT NULL CHECK (
        passage_count >= 1 AND passage_ordinal < passage_count
    ),
    source                       TEXT NOT NULL,
    source_path                  TEXT,
    section_path                 TEXT,
    {_digest_column_ddl("content_ref")},
    content_length               INTEGER NOT NULL CHECK(content_length>=0),
    -- The frame (title, description, heading lines) the parser prepended to
    -- the passage; the passage's own text starts at this character offset.
    header_length                INTEGER NOT NULL CHECK(
        typeof(header_length) = 'integer' AND header_length >= 0 AND header_length <= content_length
    ),
    date                         TEXT,
    type                         TEXT,
    title                        TEXT,
    metadata                     TEXT,
    -- NULL content_type/content_types exist only inside an unserved candidate
    -- between row staging and the facet pass; finalize_build_state refuses to
    -- seal (and therefore to publish) any corpus row still NULL.
    content_type                 TEXT CHECK (
        content_type IS NULL
        OR content_type IN ('trap', 'decision', 'constraint', 'mechanism', 'procedure', 'observation')
    ),
    content_types                TEXT,
    facet_confidence             REAL CHECK (
        facet_confidence IS NULL
        OR (facet_confidence >= 0.0 AND facet_confidence <= 1.0)
    ),
    facet_posteriors             TEXT,
    classifier_version           TEXT,
    tau_version                  TEXT,
    memory_id                    TEXT CHECK (
        memory_id IS NULL OR ({_MEMORY_CHECK})
    ),
    correction_revision_identity TEXT,
    workspace_id                 TEXT,
    origin                       TEXT NOT NULL CHECK (
        origin IN ('declared', 'discovered', 'authored', 'imported')
    ),
    origin_subtype               TEXT,
    corpus_state                 TEXT CHECK (corpus_state IN ('live', 'sealed')),
    corpus_state_reason          TEXT,
    zone                         TEXT,
    valid_at                     TEXT,
    invalid_at                   TEXT,
    corpus_date                  TEXT,
    source_authored_at           TEXT,
    observed_at                  TEXT NOT NULL,
    served_from                  TEXT NOT NULL,
    served_to                    TEXT,
    edit_episode_id              TEXT,
    edit_episode_policy_id       TEXT,
    edit_episode_last_change_at  TEXT,
    edit_episode_closed_at       TEXT,
    edit_episode_close_reason    TEXT,
    edit_episode_successor_id    TEXT,
    coverage_state               TEXT CHECK (
        coverage_state IN ('complete', 'gap', 'unknown')
    ),
    coverage_gap_evidence        TEXT,
    clock_confidence             TEXT CHECK (
        clock_confidence IN ('high', 'low', 'unknown')
    ),
    provisional                  INTEGER NOT NULL CHECK (provisional IN (0, 1)),
    created_at                   INTEGER NOT NULL,
    updated_at                   INTEGER NOT NULL,
    CHECK (
        (origin = 'declared' AND origin_subtype IS NULL)
        OR (origin = 'discovered' AND origin_subtype IN ('cascade', 'convention'))
        OR (
            origin IN ('authored', 'imported')
            AND origin_subtype IS NOT NULL
            AND length(origin_subtype) BETWEEN 1 AND 64
            AND origin_subtype NOT GLOB '*[^a-z0-9_-]*'
            AND substr(origin_subtype, 1, 1) GLOB '[a-z]'
        )
    ),
    CHECK (
        (corpus_state = 'live' AND corpus_state_reason IS NULL)
        OR (corpus_state = 'sealed' AND corpus_state_reason IS NOT NULL)
        OR corpus_state IS NULL
    ),
    CHECK (
        (memory_id IS NULL AND corpus_state IS NOT NULL
         AND correction_revision_identity IS NULL AND coverage_state IS NOT NULL
         AND clock_confidence IS NOT NULL)
        OR (memory_id IS NOT NULL AND corpus_state IS NULL
            AND correction_revision_identity IS NOT NULL AND coverage_state IS NULL
            AND clock_confidence IS NULL)
    ),
    CHECK (
        (memory_id IS NULL AND ({_PARENT_CHECK}))
        OR (memory_id IS NOT NULL AND parent_id = id)
    ),
    CHECK (
        (coverage_state = 'complete' AND coverage_gap_evidence IS NULL)
        OR (coverage_state IN ('gap', 'unknown') AND coverage_gap_evidence IS NOT NULL)
        OR coverage_state IS NULL
    )
)
"""


def canonical_json(value: object) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def sha256_file(path: Path | str) -> str:
    """Stream a file's SHA-256 without loading it fully into RAM."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while block := handle.read(1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def normalize_path(value: str) -> str:
    path = str(value or "").strip().replace("\\", "/")
    while path.startswith("./"):
        path = path[2:]
    return re.sub(r"/+", "/", path)


def normalize_content(value: str) -> str:
    return str(value).replace("\r\n", "\n").replace("\r", "\n").strip()


def stable_source_uid(workspace_id: str | None, source_path: str) -> str:
    return sha256_text(
        "source_uid.v1\n"
        + str(workspace_id or "installation-global")
        + "\n"
        + normalize_path(source_path)
    )


def corpus_revision_identity(
    *,
    workspace_id: str | None,
    source_path: str,
    normalized_source_content: str,
    occurrence_boundary: str,
) -> CorpusRevisionIdentity:
    """Construct projection-independent corpus revision identities."""

    source_uid = stable_source_uid(workspace_id, source_path)
    normalized = normalize_content(normalized_source_content)
    content_revision_id = sha256_text("content_revision.v1\n" + normalized)
    content_blob_id = sha256_text("content_blob.v1\n" + normalized)
    revision_occurrence_id = sha256_text(
        "revision_occurrence.v1\n"
        + source_uid
        + "\n"
        + content_revision_id
        + "\n"
        + occurrence_boundary
    )
    return CorpusRevisionIdentity(
        source_uid=source_uid,
        revision_occurrence_id=revision_occurrence_id,
        content_revision_id=content_revision_id,
        content_blob_id=content_blob_id,
    )


def normalized_source_projection(chunks: list[dict[str, object]]) -> str:
    """Canonical content identity for one parser-produced source revision."""

    if not chunks:
        raise ValueError("a source revision must contain at least one chunk")
    return canonical_json(
        [
            {
                "section_path": str(chunk.get("section_path") or ""),
                "content": normalize_content(str(chunk.get("content") or "")),
            }
            for chunk in chunks
        ]
    )


def stable_atom_identity(source_uid: str, section_path: str | None, ordinal: int) -> str:
    return sha256_text(
        f"atom_identity.v1\n{source_uid}\n{str(section_path or '').strip()}\n{ordinal}"
    )


def passage_content_hash(content: str) -> str:
    return sha256_text(normalize_content(content))


def memory_projection_identity(
    *,
    memory_id: str,
    correction_revision_identity: str,
    content: str,
) -> MemoryProjectionIdentity:
    """Build generation-independent identities for one memory revision."""

    if not str(memory_id).strip():
        raise ValueError("memory_id must not be empty")
    if re.fullmatch(r"[0-9a-f]{64}", correction_revision_identity) is None:
        raise ValueError("correction_revision_identity must be a SHA-256 digest")
    normalized = normalize_content(content)
    source_uid = sha256_text(f"memory_source_uid.v1\n{memory_id}")
    content_revision_id = sha256_text("content_revision.v1\n" + normalized)
    content_blob_id = sha256_text("content_blob.v1\n" + normalized)
    revision_occurrence_id = sha256_text(
        "memory_revision_occurrence.v1\n"
        + memory_id
        + "\n"
        + correction_revision_identity
    )
    atom_identity = sha256_text(
        "memory_atom_identity.v1\n"
        + memory_id
        + "\n"
        + correction_revision_identity
    )
    # Value-identical to passage_content_hash(content): normalize_content is
    # idempotent, so hashing the already-normalized text skips a second pass.
    content_hash = sha256_text(normalized)
    qrel_target_id = stable_qrel_target_id(
        source_uid=source_uid,
        revision_occurrence_id=revision_occurrence_id,
        atom_identity=atom_identity,
        passage_hash=content_hash,
        memory_id=memory_id,
        correction_revision_identity=correction_revision_identity,
    )
    return MemoryProjectionIdentity(
        source_uid=source_uid,
        revision_occurrence_id=revision_occurrence_id,
        content_revision_id=content_revision_id,
        content_blob_id=content_blob_id,
        atom_identity=atom_identity,
        passage_content_hash=content_hash,
        qrel_target_id=qrel_target_id,
    )


def stable_qrel_target_id(
    *,
    source_uid: str,
    revision_occurrence_id: str,
    atom_identity: str,
    passage_hash: str,
    passage_ordinal: int | None = None,
    memory_id: str | None = None,
    correction_revision_identity: str | None = None,
) -> str:
    """Return the projection-independent retrieval-judgment identity."""

    for label, value in (
        ("source_uid", source_uid),
        ("revision_occurrence_id", revision_occurrence_id),
        ("atom_identity", atom_identity),
        ("passage_hash", passage_hash),
    ):
        if re.fullmatch(r"[0-9a-f]{64}", str(value or "")) is None:
            raise ValueError(f"{label} must be a SHA-256 hex digest")
    if memory_id is None:
        if correction_revision_identity is not None:
            raise ValueError("corpus identity cannot carry a correction identity")
        payload = {
            "identity_schema": "qrel-target.corpus.v1",
            "source_uid": source_uid,
            "revision_occurrence_id": revision_occurrence_id,
            "atom_identity": atom_identity,
            "passage_content_hash": passage_hash,
        }
        if passage_ordinal is not None:
            if passage_ordinal < 0:
                raise ValueError("passage_ordinal must be non-negative")
            payload = {
                **payload,
                "identity_schema": "qrel-target.corpus-passage.v1",
                "passage_ordinal": passage_ordinal,
            }
    else:
        if passage_ordinal is not None:
            raise ValueError("memory identity cannot carry a passage ordinal")
        if not memory_id.strip() or not str(correction_revision_identity or "").strip():
            raise ValueError("memory identity requires memory and correction identities")
        payload = {
            "identity_schema": "qrel-target.memory.v1",
            "memory_id": memory_id,
            "correction_revision_identity": correction_revision_identity,
            "passage_content_hash": passage_hash,
        }
    return sha256_text(canonical_json(payload))


__all__ = [
    "CHUNK_COLUMNS",
    "CHUNK_DIGEST_COLUMNS",
    "CHUNK_DIGEST_STORAGE",
    "CorpusRevisionIdentity",
    "FACET_STAMP_COLUMNS",
    "INGESTION_REPORT_ENTRIES_DDL",
    "INGESTION_REPORT_PATH_INDEX_DDL",
    "INGESTION_REPORT_SCHEMA",
    "INGESTION_REPORTS_DDL",
    "MemoryProjectionIdentity",
    "PROJECTION_IDENTITY_SCHEMA",
    "PROJECTION_VERSION",
    "SCHEMA_VERSION",
    "canonical_json",
    "chunks_ddl",
    "corpus_revision_identity",
    "digest_bytes",
    "digest_column",
    "drop_digest_storage",
    "normalize_content",
    "normalize_path",
    "normalized_source_projection",
    "passage_content_hash",
    "memory_projection_identity",
    "sha256_file",
    "sha256_text",
    "stable_atom_identity",
    "stable_qrel_target_id",
    "stable_source_uid",
]
