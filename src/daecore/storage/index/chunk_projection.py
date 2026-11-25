"""Chunk identity, canonical field codecs, and every chunk-table writer.

Stable content-addressed ids, schema initialization, and the insert/upsert/delete paths that keep
canonical chunks, keyword publication, vectors, and sign-code partitions in step.
"""

import json
import sqlite3

from daecore import chunk_identity
from daecore.evidence_dates import CORPUS_DATE_BASIS_KEY
from daecore.evidence_identity import EvidenceKind, require_canonical_kind
from daecore.storage.index.document_schema import document_schema_faults, init_document_schema
from daecore.storage.index.errors import SchemaMismatchError
from daecore.storage.index.file_ledger import file_ledger_faults, init_file_ledger
from daecore.storage.index.model_policy import EMBED_DIM
from daecore.storage.index.name_inventory import init_name_inventory, name_inventory_faults
from daecore.storage.index.schema import (
    CHUNK_COLUMNS,
    CHUNK_DIGEST_COLUMNS,
    INGESTION_REPORT_ENTRIES_DDL,
    INGESTION_REPORT_PATH_INDEX_DDL,
    INGESTION_REPORTS_DDL,
    SCHEMA_VERSION,
    chunk_column_diff,
    chunks_ddl,
    digest_bytes,
    digest_column,
)
from daecore.storage.index.search_atoms import (
    bind_chunk_text,
    code_schema_matches,
    code_table_ddl,
    init_search_schema,
    init_vector_view,
    insert_chunk_vectors,
    replace_chunk_vector,
    search_schema_faults,
)
from daecore.storage.index.vector_encoding import pack_embedding


def chunk_id(
    content: str,
    source_path: str,
    section_path: str | None = None,
    workspace_id: str | None = None,
) -> str:
    """Storage facade over :func:`daecore.chunk_identity.chunk_id`."""
    return chunk_identity.chunk_id(
        content, source_path, section_path, workspace_id=workspace_id,
    )


def memory_chunk_id(memory_id: str) -> str:
    """Stable id for a memory record's index row.

    Deliberately NOT content-addressed: a memory record keeps one index row
    across content edits and lifecycle transitions, so the outbox can upsert
    in place instead of leaking stale rows. The typed memory reference already
    states which authority owns the row, so the index carries it unwrapped.
    """
    return require_canonical_kind(
        memory_id,
        (EvidenceKind.MEMORY, EvidenceKind.IMPORTED),
        operation='memory index projection',
    ).text


def resolve_chunk_id(chunk: dict, *, workspace_id: str | None = None) -> str:
    """Validate a geometry-issued id, falling back for unprojected callers."""

    projected = str(chunk.get("id") or "")
    if projected:
        passage_count = int(chunk.get("passage_count") or 1)
        expected = (
            chunk_identity.passage_id(
                parent_id=str(chunk.get("parent_id") or ""),
                passage_ordinal=int(chunk.get("passage_ordinal") or 0),
                passage_content_hash=str(chunk.get("passage_content_hash") or ""),
            )
            if passage_count > 1
            else chunk_identity.canonical_parent_id(
                source_uid=str(chunk.get("source_uid") or ""),
                atom_identity=str(chunk.get("atom_identity") or ""),
                parent_content_hash=str(
                    chunk.get("parent_content_hash")
                    or chunk.get("passage_content_hash")
                    or ""
                ),
            )
        )
        if projected != expected:
            raise ValueError("projected chunk id does not match its geometry identity")
        return projected
    return chunk_identity.chunk_id(
        str(chunk.get("content") or ""),
        str(chunk.get("source_path") or ""),
        chunk.get("section_path"),
        workspace_id=workspace_id or chunk.get("workspace_id"),
    )


def _vec_chunks_ddl() -> str:
    """One immutable vector reference per text; metadata owns its geometry."""
    return (
        'CREATE TABLE IF NOT EXISTS vec_chunks ('
        'rowid INTEGER PRIMARY KEY, embedding_ref BLOB NOT NULL '
        "CHECK(typeof(embedding_ref)='blob' AND length(embedding_ref)=32))"
    )


def vector_schema_matches(conn, embed_dim: int, *, for_reuse: bool = False) -> bool:
    """Check the vector and sign-code width constraints without reading payloads."""
    from daecore.sqlite_identity import sql_contract_tokens

    row = conn.execute("SELECT sql FROM sqlite_master WHERE type='table' AND name='vec_chunks'").fetchone()
    expected = _vec_chunks_ddl().replace(' IF NOT EXISTS', '')
    dimension = conn.execute("SELECT value FROM daecore_meta WHERE key='embedder_dim'").fetchone()
    return bool(
        row and row[0] and sql_contract_tokens(row[0]) == sql_contract_tokens(expected)
        and dimension is not None and dimension[0] == str(embed_dim)
        and code_schema_matches(conn, embed_dim, for_reuse=for_reuse)
    )


def init_schema(conn: sqlite3.Connection, embed_dim: int = EMBED_DIM) -> None:
    """Create the current schema idempotently without migrating old layouts."""
    cur = conn.cursor()
    chunks_exists = bool(cur.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='chunks'"
    ).fetchone())
    meta_exists = bool(cur.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='daecore_meta'"
    ).fetchone())
    existing_version = None
    if meta_exists:
        row = cur.execute(
            "SELECT value FROM daecore_meta WHERE key='schema_version'"
        ).fetchone()
        existing_version = row[0] if row is not None else None

    # Inspect before any DDL so an unsupported database is refused unchanged.
    parents_exists = bool(
        cur.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='chunk_parents'"
        ).fetchone()
    )
    existing_layout = chunks_exists or parents_exists
    needs_rebuild = existing_layout and (
        not chunks_exists
        or not parents_exists
        or existing_version != str(SCHEMA_VERSION)
        or any(chunk_column_diff(cur))
        or any(chunk_column_diff(cur, 'chunk_parents'))
        or bool(search_schema_faults(conn))
        or bool(document_schema_faults(conn))
        or bool(name_inventory_faults(conn))
        or bool(file_ledger_faults(conn))
    )
    if needs_rebuild:
        raise SchemaMismatchError(
            "the index schema does not match this runtime; ordinary "
            "initialization cannot rewrite it. Rebuild it with a cold "
            "`daecore refresh --all` so a fresh generation replaces it."
        )

    cur.execute(chunks_ddl())
    cur.execute(chunks_ddl("chunk_parents"))
    cur.execute(INGESTION_REPORTS_DDL)
    cur.execute(INGESTION_REPORT_ENTRIES_DDL)
    cur.execute(INGESTION_REPORT_PATH_INDEX_DDL)
    cur.executescript("""
    CREATE INDEX IF NOT EXISTS idx_chunks_memory_id ON chunks(memory_id)
        WHERE memory_id IS NOT NULL;
    CREATE INDEX IF NOT EXISTS idx_chunks_source ON chunks(source);
    CREATE INDEX IF NOT EXISTS idx_chunks_workspace_id ON chunks(workspace_id)
        WHERE workspace_id IS NOT NULL;
    CREATE INDEX IF NOT EXISTS idx_chunks_source_uid ON chunks(source_uid_bytes);
    CREATE INDEX IF NOT EXISTS idx_chunks_revision_occurrence
        ON chunks(revision_occurrence_id_bytes, atom_identity_bytes);
    CREATE INDEX IF NOT EXISTS idx_chunks_corpus_state ON chunks(corpus_state)
        WHERE corpus_state IS NOT NULL;
    CREATE INDEX IF NOT EXISTS idx_chunks_parent_id ON chunks(parent_id);
    DROP INDEX IF EXISTS idx_chunk_parents_source_uid;
    CREATE INDEX IF NOT EXISTS idx_chunk_parents_workspace_source
        ON chunk_parents(workspace_id, source_path);
    CREATE INDEX IF NOT EXISTS idx_chunks_workspace_source
        ON chunks(workspace_id, source_path);
    """)

    cur.execute(_vec_chunks_ddl())
    for statement in code_table_ddl(embed_dim):
        cur.execute(statement)

    init_search_schema(conn)
    init_document_schema(conn)
    init_name_inventory(conn)
    init_file_ledger(conn)
    from daecore.storage.index.payloads import initialize_retention

    initialize_retention(conn)

    conn.commit()
    # `set_meta` resolves on its module at call time; tests patch
    # `metadata.set_meta` and must intercept these writes.
    from daecore.storage.index import metadata

    metadata.set_meta(conn, 'schema_version', str(SCHEMA_VERSION))
    metadata.set_meta(conn, 'embedder_dim', str(embed_dim))
    # set_meta's INSERT opens an implicit tx (Python sqlite3 default mode);
    # close it so callers can open their own explicit BEGIN later.
    conn.commit()


def recreate_vec_chunks(conn: sqlite3.Connection, embed_dim: int = EMBED_DIM) -> None:
    """DROP + CREATE the dense-vector and sign-code tables at ``embed_dim``,
    leaving chunks / FTS / references untouched.

    Recreating the tables also replaces their width constraints. Callers insert
    through the chunk-to-text mapping using ``chunks.rowid``. Does not commit;
    the caller owns the transaction and any resumable replacement boundary.
    """
    cur = conn.cursor()
    if cur.execute("SELECT 1 FROM sqlite_master WHERE name='vec_chunks'").fetchone():
        # DROP TABLE does not run row-delete triggers. Retire its payload
        # references in this same transaction before replacing the geometry.
        cur.execute('INSERT OR IGNORE INTO payload_withdrawals '
                    'SELECT lower(hex(embedding_ref)) FROM vec_chunks')
    cur.execute('DROP VIEW IF EXISTS chunk_vectors')
    cur.execute('DROP TABLE IF EXISTS search_scope_codes')
    cur.execute('DROP TABLE IF EXISTS vec_codes')
    cur.execute('DROP TABLE IF EXISTS vec_chunks')
    cur.execute(_vec_chunks_ddl())
    for statement in code_table_ddl(embed_dim):
        cur.execute(statement)
    init_vector_view(conn)
    from daecore.storage.index.payloads import initialize_retention

    initialize_retention(conn)
    from daecore.storage.index import metadata
    from daecore.storage.index.search_atoms import advance_search_revision

    metadata.set_meta(conn, 'embedder_dim', str(embed_dim))
    advance_search_revision(conn)


def insert_vector_batch(
    conn: sqlite3.Connection,
    rows,
) -> int:
    """Insert packed vectors and return the number of shared entries written."""
    return insert_chunk_vectors(conn, rows)


def _chunk_row_values(
    chunk: dict,
    *,
    chunk_id_value: str,
    now_epoch: int,
) -> tuple:
    """Serialize one fully projected chunk in the canonical column order."""
    from daecore.chunking.structural import validate_header_length
    from daecore.time_utils import sortable_time

    row = dict(chunk)
    if not isinstance(row.get('content'), str):
        raise ValueError('chunk content must be a string')
    from daecore.storage.index.search_atoms import exact_text_sha256

    row['content_ref'] = exact_text_sha256(row['content'])
    row['content_length'] = len(row['content'])
    row['header_length'] = validate_header_length(row['content'], row.get('header_length', 0))
    row["id"] = chunk_id_value
    row.setdefault("parent_id", chunk_id_value)
    row.setdefault("parent_qrel_target_id", row.get("qrel_target_id"))
    row.setdefault("parent_content_hash", row.get("passage_content_hash"))
    row.setdefault("passage_ordinal", 0)
    row.setdefault("passage_count", 1)
    if CORPUS_DATE_BASIS_KEY in row and isinstance(row.get("metadata") or {}, dict):
        # A stamped chunk stores where its date came from beside the date.
        dated = {key: value for key, value in (row.get("metadata") or {}).items()
                 if key != CORPUS_DATE_BASIS_KEY}
        if row[CORPUS_DATE_BASIS_KEY] is not None:
            dated[CORPUS_DATE_BASIS_KEY] = row[CORPUS_DATE_BASIS_KEY]
        row["metadata"] = dated
    row["metadata"] = (
        json.dumps(row["metadata"], sort_keys=True, separators=(",", ":"))
        if row.get("metadata")
        else None
    )
    row["created_at"] = int(row.get("created_at") or now_epoch)
    row["written_at"] = now_epoch
    row['updated_at'] = sortable_time(row.get('updated_at'))
    required = {
        "qrel_target_id",
        "source_uid",
        "revision_occurrence_id",
        "content_revision_id",
        "content_blob_id",
        "atom_identity",
        "passage_content_hash",
        "parent_id",
        "parent_qrel_target_id",
        "parent_content_hash",
        "passage_ordinal",
        "passage_count",
        "source",
        "content",
        "classifier_input_digest",
        "origin",
        "updated_at",
    }
    missing = sorted(name for name in required if row.get(name) is None)
    if missing:
        raise ValueError(f"chunk is not fully projected; missing {missing}")
    digest = row["classifier_input_digest"]
    if not isinstance(digest, bytes) or len(digest) != 32:
        raise ValueError("classifier_input_digest must be a 32-byte blob")
    for name in CHUNK_DIGEST_COLUMNS:
        if row.get(name) is not None:
            row[digest_column(name)] = digest_bytes(name, row[name])
    return tuple(row.get(column) for column in CHUNK_COLUMNS)


def _upsert_chunk_row(
    conn: sqlite3.Connection,
    *,
    chunk: dict,
    chunk_id_value: str,
    now_epoch: int,
    table: str = "chunks",
) -> int:
    """Upsert the primary row only; callers own FTS/vector sidecars."""

    if table not in {"chunks", "chunk_parents"}:
        raise ValueError(f"unsupported chunk row table: {table!r}")

    from daecore.storage.index.payloads import payloads

    values = _chunk_row_values(chunk, chunk_id_value=chunk_id_value,
                               now_epoch=now_epoch)
    reference = payloads(conn).stage(chunk['content'].encode('utf-8'))
    if reference != values[CHUNK_COLUMNS.index('content_ref_bytes')]:
        raise ValueError('search text digest matches different passage bytes')

    columns = ", ".join(CHUNK_COLUMNS)
    placeholders = ", ".join("?" for _ in CHUNK_COLUMNS)
    updated_columns = tuple(
        column for column in CHUNK_COLUMNS if column not in {"id", "created_at"}
    )
    assignments = ", ".join(
        f"{column}=excluded.{column}" for column in updated_columns
    )
    conn.execute(
        f"INSERT INTO {table} ({columns}) VALUES ({placeholders}) "
        f"ON CONFLICT(id) DO UPDATE SET {assignments}",
        values,
    )
    row = conn.execute(
        f"SELECT rowid FROM {table} WHERE id = ?",
        (chunk_id_value,),
    ).fetchone()
    if row is None:
        raise RuntimeError("chunk upsert did not produce a primary row")
    if table == 'chunks':
        bind_chunk_text(conn, chunk_id=chunk_id_value, content=str(chunk['content']))
    return int(row[0])


def stage_chunk_parent(
    conn: sqlite3.Connection,
    *,
    chunk: dict,
    now_epoch: int,
) -> int:
    """Upsert one non-searchable canonical parent retained for overflow."""
    parent_id = str(chunk.get("id") or chunk.get("parent_id") or "")
    if not parent_id:
        raise ValueError("overflow parent requires a stable parent id")
    expected_parent_id = chunk_identity.canonical_parent_id(
        source_uid=str(chunk.get("source_uid") or ""),
        atom_identity=str(chunk.get("atom_identity") or ""),
        parent_content_hash=str(chunk.get("parent_content_hash") or ""),
    )
    if parent_id != expected_parent_id:
        raise ValueError("overflow parent id does not match its geometry identity")
    return _upsert_chunk_row(
        conn,
        chunk=chunk,
        chunk_id_value=parent_id,
        now_epoch=now_epoch,
        table="chunk_parents",
    )


def stage_chunk(
    conn: sqlite3.Connection,
    *,
    chunk: dict,
    now_epoch: int,
) -> int:
    """Upsert a canonical chunk and bind its exact search text.

    Shared-text triggers keep FTS and vector ownership consistent when the
    last reference changes or disappears. The caller owns the transaction.
    """
    cid = resolve_chunk_id(chunk)
    rowid = _upsert_chunk_row(
        conn,
        chunk=chunk,
        chunk_id_value=cid,
        now_epoch=now_epoch,
    )

    return rowid


def insert_chunk(
    conn: sqlite3.Connection,
    *,
    chunk: dict,
    embedding: bytes | list[float],
    now_epoch: int,
) -> int:
    """Insert one chunk, its FTS row, and its packed embedding."""
    rowid = stage_chunk(
        conn,
        chunk=chunk,
        now_epoch=now_epoch,
    )
    insert_vector_batch(conn, [(rowid, pack_embedding(embedding))])
    return rowid


def refresh_chunk_projection(
    conn: sqlite3.Connection,
    chunk_id_val: str,
    *,
    chunk: dict,
    now_epoch: int,
    embedding: bytes | None = None,
) -> None:
    """Refresh every projected field while preserving FTS/vector sidecars.

    Chunk identity excludes derived metadata, so a source-revision or
    frontmatter-only change can keep the same row/vector while changing stable
    revision identities, provenance, temporal fields, or classifier input digests.
    Identity also leaves out part of the exact text a parse gives a passage, so
    a refresh can bind the row to another text: ``embedding`` is that text's
    vector, stored unless the text already has one. The ordinary row serializer
    remains the single writer for both rebuild and delta paths.
    """

    existing = conn.execute(
        "SELECT rowid FROM chunks WHERE id = ?", (chunk_id_val,)
    ).fetchone()
    if existing is None:
        raise KeyError(f"cannot refresh missing chunk {chunk_id_val!r}")
    rowid = _upsert_chunk_row(
        conn,
        chunk=chunk,
        chunk_id_value=chunk_id_val,
        now_epoch=now_epoch,
    )
    if embedding is not None:
        insert_vector_batch(conn, [(rowid, pack_embedding(embedding))])
    if rowid != int(existing[0]):
        raise RuntimeError("chunk projection refresh changed the SQLite rowid")


def upsert_memory_chunk(
    conn: sqlite3.Connection,
    *,
    chunk: dict,
    embedding,
    now_epoch: int,
) -> int:
    """Write one memory occurrence. A None embedding keeps its already-projected exact text vector."""

    memory_id = str(chunk["memory_id"])
    cid = memory_chunk_id(memory_id)
    rowid = _upsert_chunk_row(
        conn,
        chunk=chunk,
        chunk_id_value=cid,
        now_epoch=now_epoch,
    )
    if embedding is None:
        if conn.execute('SELECT 1 FROM chunk_vectors WHERE rowid=?', (rowid,)).fetchone() is None:
            raise ValueError('the selected shared text has no vector to reuse')
    else:
        replace_chunk_vector(conn, rowid, pack_embedding(embedding))
    return rowid


def delete_memory_chunk(conn: sqlite3.Connection, memory_id: str) -> bool:
    """Remove a memory occurrence and retire its unreferenced search data.

    The trigger retains deleted text until keyword publication at commit.
    """
    cid = memory_chunk_id(memory_id)
    return conn.execute('DELETE FROM chunks WHERE id = ?', (cid,)).rowcount == 1
