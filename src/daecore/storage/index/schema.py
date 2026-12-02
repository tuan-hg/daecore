"""Single source of truth for the current retrieval-index schema."""

from __future__ import annotations

import re
import sqlite3
from dataclasses import dataclass

from daecore.chunk_identity import (
    canonical_json,
    normalize_content,
    sha256_text,
    stable_qrel_target_id,
)
from daecore.digests import is_sha256
from daecore.documents.identity import normalize_path
from daecore.evidence_identity import EvidenceKind, sql_reference_check
from daecore.schema_versions import INDEX_SCHEMA_VERSION as SCHEMA_VERSION

PROJECTION_IDENTITY_SCHEMA = "stable-projection-identity.v1"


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




def digest_bytes(name: str, value: object) -> bytes:
    """The 32 bytes of one lowercase hex SHA-256 identity, refused otherwise."""
    if not is_sha256(value):
        raise ValueError(f"{name} must be a lowercase SHA-256 hex digest")
    return bytes.fromhex(value)


def _digest_column_ddl(name: str) -> str:
    stored = digest_column(name)
    return (
        f"{stored:<28} BLOB NOT NULL CHECK (\n"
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
    "section_occurrence",
    "position",
    "source_map",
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
    "classifier_input_digest",
    "memory_id",
    "correction_revision_identity",
    "workspace_id",
    "origin",
    "origin_subtype",
    "corpus_state",
    "invalid_at",
    "corpus_date",
    "updated_at",
    "created_at",
    "written_at",
)
assert set(CHUNK_DIGEST_STORAGE) <= set(CHUNK_COLUMNS)
CURRENT_CHUNK_COLUMNS = frozenset((*CHUNK_COLUMNS, *CHUNK_DIGEST_COLUMNS))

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
    _MEMORY_CHECK = sql_reference_check("memory_id", _MEMORY_KINDS)
    return f"""
CREATE TABLE {existence}{table} (
    id                           TEXT PRIMARY KEY CHECK (
        {_ID_CHECK}
    ),
    -- Equal passages in one section instance share their relevance target.
    {_digest_column_ddl("qrel_target_id")},
    {_digest_column_ddl("source_uid")},
    {_digest_column_ddl("revision_occurrence_id")},
    {_digest_column_ddl("content_revision_id")},
    {_digest_column_ddl("content_blob_id")},
    {_digest_column_ddl("atom_identity")},
    {_digest_column_ddl("passage_content_hash")},
    -- A passage's section instance: its heading path, and which of the equal
    -- paths in its file it falls under. A memory row has none.
    section_occurrence           INTEGER CHECK (
        section_occurrence IS NULL OR (typeof(section_occurrence) = 'integer' AND section_occurrence >= 0)
    ),
    -- The passage's place among its file's passages, in reading order.
    position                     INTEGER NOT NULL CHECK (typeof(position) = 'integer' AND position >= 0),
    -- Where each run of the passage's own text lies in the document text:
    -- [passage start, passage end, document start, document end] in characters.
    source_map                   TEXT CHECK (
        source_map IS NULL OR (json_valid(source_map) AND json_type(source_map) = 'array')
    ),
    source                       TEXT NOT NULL,
    source_path                  TEXT,
    section_path                 TEXT,
    {_digest_column_ddl("content_ref")},
    content_length               INTEGER NOT NULL CHECK(content_length>=0),
    -- The frame (the file's title lead and heading path) the packer prepended to
    -- the passage; the passage's own text starts at this character offset.
    header_length                INTEGER NOT NULL CHECK(
        typeof(header_length) = 'integer' AND header_length >= 0 AND header_length <= content_length
    ),
    date                         TEXT,
    type                         TEXT,
    title                        TEXT,
    metadata                     TEXT,
    classifier_input_digest      BLOB NOT NULL CHECK (
        typeof(classifier_input_digest) = 'blob' AND length(classifier_input_digest) = 32
    ),
    memory_id                    TEXT CHECK (
        memory_id IS NULL OR ({_MEMORY_CHECK})
    ),
    correction_revision_identity TEXT,
    workspace_id                 TEXT,
    origin                       TEXT NOT NULL CHECK (
        origin IN ('declared', 'discovered', 'authored', 'imported')
    ),
    origin_subtype               TEXT,
    corpus_state                 TEXT CHECK (corpus_state = 'live'),
    invalid_at                   TEXT,
    -- The document's own date: a day, or a UTC instant where one exists.
    corpus_date                  TEXT,
    -- When this revision of a source was first seen (a memory row: when the
    -- record was written); carried forward while the source is unchanged.
    updated_at                   TEXT NOT NULL,
    -- Epoch seconds when this row was first inserted and last written.
    created_at                   INTEGER NOT NULL,
    written_at                   INTEGER NOT NULL,
    CHECK (
        (origin = 'declared' AND origin_subtype IS NULL)
        OR (origin = 'discovered' AND origin_subtype IS 'convention')
        OR (
            origin IN ('authored', 'imported')
            AND origin_subtype IS NOT NULL
            AND length(origin_subtype) BETWEEN 1 AND 64
            AND origin_subtype NOT GLOB '*[^a-z0-9_-]*'
            AND substr(origin_subtype, 1, 1) GLOB '[a-z]'
        )
    ),
    CHECK (
        (memory_id IS NULL AND corpus_state IS NOT NULL
         AND correction_revision_identity IS NULL)
        OR (memory_id IS NOT NULL AND corpus_state IS NULL
            AND correction_revision_identity IS NOT NULL
            AND section_occurrence IS NULL AND source_map IS NULL)
    )
)
"""


def schema_version_fault(conn: sqlite3.Connection) -> str | None:
    """Why this index's layout version is not the one this runtime reads, or None."""
    from daecore.storage.index.metadata import get_meta

    existing_version = get_meta(conn, 'schema_version')
    if existing_version == str(SCHEMA_VERSION):
        return None
    return (f'Index schema_version is {existing_version or "pre-versioned"} but '
            f'this daecore expects v{SCHEMA_VERSION}. Run `daecore refresh --all` to rebuild.')


def current_layout_fault(conn: sqlite3.Connection) -> str | None:
    """Why a reader may not read this index as the current layout, or None: its version, or passage columns that
    a layout built while this version was being developed can lack under the same number."""
    if fault := schema_version_fault(conn):
        return fault
    missing, unexpected = chunk_column_diff(conn.cursor())
    if missing or unexpected:
        return (f'Index passages do not have the v{SCHEMA_VERSION} columns (missing={missing}, '
                f'unexpected={unexpected}). Run `daecore refresh --all` to rebuild.')
    return None


def chunk_column_diff(cur: sqlite3.Cursor) -> tuple[list[str], list[str]]:
    """Required passage columns absent or in the wrong storage mode, and extra names."""
    # Generated hex identities are part of the read contract too.
    actual = {row[1]: row[6] for row in cur.execute("PRAGMA table_xinfo(chunks)")}
    return (
        sorted(name for name in CURRENT_CHUNK_COLUMNS
               if actual.get(name) != (2 if name in CHUNK_DIGEST_COLUMNS else 0)),
        sorted(actual.keys() - CURRENT_CHUNK_COLUMNS),
    )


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


def memory_projection_identity(
    *,
    memory_id: str,
    correction_revision_identity: str,
    content: str,
) -> MemoryProjectionIdentity:
    """Build generation-independent identities for one memory revision."""

    if not str(memory_id).strip():
        raise ValueError("memory_id must not be empty")
    if not is_sha256(correction_revision_identity):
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


__all__ = [
    "CHUNK_COLUMNS",
    "CHUNK_DIGEST_COLUMNS",
    "CHUNK_DIGEST_STORAGE",
    "CURRENT_CHUNK_COLUMNS",
    "CorpusRevisionIdentity",
    "MemoryProjectionIdentity",
    "PROJECTION_IDENTITY_SCHEMA",
    "SCHEMA_VERSION",
    "chunk_column_diff",
    "current_layout_fault",
    "chunks_ddl",
    "schema_version_fault",
    "corpus_revision_identity",
    "digest_bytes",
    "digest_column",
    "drop_digest_storage",
    "normalized_source_projection",
    "memory_projection_identity",
    "stable_atom_identity",
    "stable_source_uid",
]
