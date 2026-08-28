"""Chunk identity, canonical field codecs, and every chunk-table writer.

Stable content-addressed ids, the byte-stable JSON codecs for classifier
columns, schema initialization, and the insert/upsert/delete paths that keep
``chunks``, ``chunks_fts``, and ``vec_chunks`` in step.
"""

import json
import sqlite3

from daecore.evidence_identity import EvidenceKind, require_canonical_kind
from daecore.storage.model_policy import EMBED_DIM
from daecore.storage.profiles import SchemaMismatchError
from daecore.storage.schema import (
    CHUNK_COLUMNS,
    FACET_STAMP_COLUMNS,
    INGESTION_REPORT_ENTRIES_DDL,
    INGESTION_REPORT_PATH_INDEX_DDL,
    INGESTION_REPORTS_DDL,
    PROJECTION_IDENTITY_SCHEMA,
    SCHEMA_VERSION,
    chunks_ddl,
)


def chunk_id(
    content: str,
    source_path: str,
    section_path: str | None = None,
    workspace_id: str | None = None,
) -> str:
    """Storage facade over the geometry identity function.

    Lazy delegation, not a module-level import: loading daecore.chunking
    initializes its geometry module, which itself imports storage.schema —
    the bottom storage layer must not load the chunking compute layer at
    import time (see resolve_chunk_id).
    """
    from daecore.chunking.identity import chunk_id as _geometry_chunk_id

    return _geometry_chunk_id(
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

    # Lazy: importing daecore.chunking initializes its geometry module, which
    # itself imports storage.schema — a module-level edge would make the
    # bottom storage layer load the chunking compute layer (and re-enter
    # storage) at import time. Same rationale as
    # profiles._geometry_contract_faults.
    from daecore.chunking.identity import canonical_parent_id, chunk_id, passage_id

    projected = str(chunk.get("id") or "")
    if projected:
        passage_count = int(chunk.get("passage_count") or 1)
        expected = (
            passage_id(
                parent_id=str(chunk.get("parent_id") or ""),
                passage_ordinal=int(chunk.get("passage_ordinal") or 0),
                passage_content_hash=str(chunk.get("passage_content_hash") or ""),
            )
            if passage_count > 1
            else canonical_parent_id(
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
    return chunk_id(
        str(chunk.get("content") or ""),
        str(chunk.get("source_path") or ""),
        chunk.get("section_path"),
        workspace_id=workspace_id or chunk.get("workspace_id"),
    )


def encode_content_types(content_types: object) -> str | None:
    """Canonical JSON serialization for the content_types set column.

    Sorted, deduplicated array — byte-stable for identical sets so the column
    is comparable across rebuilds. None/empty stays NULL (unstamped).
    """
    if not content_types:
        return None
    if isinstance(content_types, str):
        content_types = [content_types]
    cleaned = sorted({str(value) for value in content_types if value})
    if not cleaned:
        return None
    return json.dumps(cleaned, separators=(',', ':'))


def decode_content_types(raw: str | None) -> list[str]:
    """Inverse of encode_content_types. NULL/garbage decodes to []."""
    if not raw:
        return []
    try:
        parsed = json.loads(raw)
    except (ValueError, TypeError):
        return []
    if not isinstance(parsed, list):
        return []
    return [str(t) for t in parsed if t]


def encode_posteriors(posteriors: object) -> str | None:
    """Canonical JSON serialization for the facet_posteriors column.

    Sorted keys, 6-decimal floats — re-thresholding reads this back, so the
    encoding must round-trip deterministically. None/empty stays NULL
    (deterministic stamp, no classifier ran).
    """
    if not posteriors or not isinstance(posteriors, dict):
        return None
    cleaned = {str(k): round(float(v), 6) for k, v in posteriors.items() if k}
    if not cleaned:
        return None
    return json.dumps(cleaned, sort_keys=True, separators=(',', ':'))


def decode_posteriors(raw: str | None) -> dict[str, float]:
    """Inverse of encode_posteriors. NULL/garbage decodes to {}."""
    if not raw:
        return {}
    try:
        parsed = json.loads(raw)
    except (ValueError, TypeError):
        return {}
    if not isinstance(parsed, dict):
        return {}
    return {str(k): float(v) for k, v in parsed.items()}


def _vec_chunks_ddl(embed_dim: int) -> str:
    """The `vec_chunks` CREATE statement at a given dim — single source of
    truth so `init_schema` and `recreate_vec_chunks` can't drift. vec0 needs
    an explicit dim; cosine metric so distance == 1 - cos_sim."""
    return (
        f"CREATE VIRTUAL TABLE IF NOT EXISTS vec_chunks USING vec0("
        f"embedding float[{embed_dim}] distance_metric=cosine)"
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
    column_names: set[str] = set()
    if chunks_exists:
        column_names = {row[1] for row in cur.execute("PRAGMA table_info(chunks)")}
    parents_exists = bool(
        cur.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='chunk_parents'"
        ).fetchone()
    )
    parent_columns = (
        {row[1] for row in cur.execute("PRAGMA table_info(chunk_parents)")}
        if parents_exists
        else set()
    )
    existing_layout = chunks_exists or parents_exists
    needs_rebuild = existing_layout and (
        not chunks_exists
        or not parents_exists
        or existing_version != str(SCHEMA_VERSION)
        or column_names != set(CHUNK_COLUMNS)
        or parent_columns != set(CHUNK_COLUMNS)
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
    CREATE INDEX IF NOT EXISTS idx_chunks_source_uid ON chunks(source_uid);
    CREATE INDEX IF NOT EXISTS idx_chunks_revision_occurrence
        ON chunks(revision_occurrence_id, atom_identity);
    CREATE INDEX IF NOT EXISTS idx_chunks_corpus_state ON chunks(corpus_state)
        WHERE corpus_state IS NOT NULL;
    CREATE INDEX IF NOT EXISTS idx_chunks_parent_id ON chunks(parent_id);
    DROP INDEX IF EXISTS idx_chunk_parents_source_uid;
    CREATE INDEX IF NOT EXISTS idx_chunk_parents_workspace_source
        ON chunk_parents(workspace_id, source_path);
    CREATE INDEX IF NOT EXISTS idx_chunks_workspace_source
        ON chunks(workspace_id, source_path);
    """)

    cur.execute(_vec_chunks_ddl(embed_dim))

    cur.execute(
        "CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5("
        "content, section_path, content='chunks', content_rowid='rowid', "
        "tokenize='unicode61')"
    )
    cur.execute(
        # fts5vocab companion powering searcher._vocab's lexical-lane preflight.
        # Derived virtual table over chunks_fts (no stored rows), so it needs no
        # schema-version bump; an index built before this simply lacks it and the
        # preflight fail-opens.
        "CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts_vocab "
        "USING fts5vocab('chunks_fts', 'row')"
    )

    conn.commit()
    # `set_meta` resolves through the package attribute at call time; tests
    # patch `storage.set_meta` and must intercept these writes.
    from daecore import storage as _pkg

    _pkg.set_meta(conn, 'schema_version', str(SCHEMA_VERSION))
    _pkg.set_meta(conn, 'graph_projection', 'disabled')
    _pkg.set_meta(conn, 'projection_identity_schema', PROJECTION_IDENTITY_SCHEMA)
    # set_meta's INSERT opens an implicit tx (Python sqlite3 default mode);
    # close it so callers can open their own explicit BEGIN later.
    conn.commit()


def recreate_vec_chunks(conn: sqlite3.Connection, embed_dim: int = EMBED_DIM) -> None:
    """DROP + CREATE the dense-vector table at ``embed_dim``, leaving chunks /
    FTS / references untouched.

    The portable way to re-vector an index in place: vec0 has no reliable
    bulk-DELETE, so a full re-embed (or a dimension change) recreates the
    table; callers then re-insert ``vec_chunks`` rows keyed by the existing
    ``chunks.rowid``. Does NOT commit — vec0 DDL is transactional, so the
    caller can wrap DROP + CREATE + re-insert + meta in one transaction for an
    all-or-nothing swap.
    """
    cur = conn.cursor()
    cur.execute('DROP TABLE IF EXISTS vec_chunks')
    cur.execute(_vec_chunks_ddl(embed_dim))


def insert_chunk_vector(
    conn: sqlite3.Connection,
    rowid: int,
    embedding: bytes | list[float],
) -> None:
    """Insert one dense vector keyed by an existing ``chunks.rowid``.

    The re-embed path recreates ``vec_chunks`` and re-vectors the existing
    chunks in place (content + FTS + facets untouched), so it needs to write a
    vec row without going through ``insert_chunk`` (which also writes chunks +
    FTS). Keeps sqlite_vec serialization inside storage."""
    insert_vector_batch(conn, [(rowid, pack_float32(embedding))])


def reset_corpus(conn: sqlite3.Connection) -> None:
    """Wipe all chunk-related tables. Used by full reindex."""
    cur = conn.cursor()
    # vec0 doesn't support DELETE without rowid filter cleanly across versions;
    # drop+recreate is the portable path. Caller runs init_schema next.
    cur.executescript("""
        DROP TABLE IF EXISTS chunks_fts;
        DROP TABLE IF EXISTS vec_chunks;
        DELETE FROM chunks;
        DELETE FROM chunk_parents;
    """)
    conn.commit()


def pack_float32(values) -> bytes:
    """Return one contiguous little-endian float32 vector.

    NumPy is imported lazily so ordinary metadata and control-plane reads do
    not pay its import cost. Existing float32 arrays take the no-conversion
    path; lists and other numeric sequences are converted once.
    """
    if isinstance(values, bytes | bytearray | memoryview):
        packed = bytes(values)
        if len(packed) % 4:
            raise ValueError('packed float32 embedding length must be divisible by 4')
        return packed

    import numpy as np

    vector = np.asarray(values, dtype=np.dtype('<f4'))
    if vector.ndim != 1:
        raise ValueError('embedding must be one-dimensional')
    return vector.tobytes(order='C')


def insert_vector_batch(
    conn: sqlite3.Connection,
    rows,
) -> None:
    """Insert pre-packed vectors for already-staged chunk rowids."""
    conn.executemany(
        'INSERT INTO vec_chunks(rowid, embedding) VALUES (?, ?)',
        ((int(rowid), sqlite3.Binary(payload)) for rowid, payload in rows),
    )


def _chunk_row_values(
    chunk: dict,
    *,
    chunk_id_value: str,
    now_epoch: int,
    deferred_facets: bool = False,
) -> tuple:
    """Serialize one fully projected chunk in the canonical column order.

    `deferred_facets` admits a NULL `content_type`: the candidate build stages
    rows before its facet pass stamps them, and `finalize_build_state` is the
    replacement gate proving no row reaches publication unstamped. Every other
    caller stamps before staging and keeps the strict check.
    """
    from daecore.chunking.contract import GEOMETRY_VERSION

    row = dict(chunk)
    row["id"] = chunk_id_value
    row.setdefault("geometry_version", GEOMETRY_VERSION)
    row.setdefault("parent_id", chunk_id_value)
    row.setdefault("parent_qrel_target_id", row.get("qrel_target_id"))
    row.setdefault("parent_content_hash", row.get("passage_content_hash"))
    row.setdefault("passage_ordinal", 0)
    row.setdefault("passage_count", 1)
    row["metadata"] = (
        json.dumps(row["metadata"], sort_keys=True, separators=(",", ":"))
        if row.get("metadata")
        else None
    )
    row["content_types"] = encode_content_types(row.get("content_types"))
    row["facet_posteriors"] = encode_posteriors(row.get("facet_posteriors"))
    row["created_at"] = int(row.get("created_at") or now_epoch)
    row["updated_at"] = now_epoch
    required = {
        "qrel_target_id",
        "source_uid",
        "revision_occurrence_id",
        "content_revision_id",
        "content_blob_id",
        "atom_identity",
        "passage_content_hash",
        "projection_version",
        "geometry_version",
        "parent_id",
        "parent_qrel_target_id",
        "parent_content_hash",
        "passage_ordinal",
        "passage_count",
        "source",
        "content",
        "origin",
        "observed_at",
        "served_from",
        "provisional",
    }
    if not deferred_facets:
        # content_types travels with content_type: the current DDL has no
        # NOT NULL (the deferred-staging NULL window), so the strict staging
        # paths must pin the pair here instead.
        required = required | {"content_type", "content_types"}
    missing = sorted(name for name in required if row.get(name) is None)
    if missing:
        raise ValueError(f"chunk is not fully projected; missing {missing}")
    return tuple(row.get(column) for column in CHUNK_COLUMNS)


def _upsert_chunk_row(
    conn: sqlite3.Connection,
    *,
    chunk: dict,
    chunk_id_value: str,
    now_epoch: int,
    table: str = "chunks",
    deferred_facets: bool = False,
) -> int:
    """Upsert the primary row only; callers own FTS/vector sidecars."""

    if table not in {"chunks", "chunk_parents"}:
        raise ValueError(f"unsupported chunk row table: {table!r}")

    columns = ", ".join(CHUNK_COLUMNS)
    placeholders = ", ".join("?" for _ in CHUNK_COLUMNS)
    updated_columns = tuple(
        column for column in CHUNK_COLUMNS if column not in {"id", "created_at"}
    )
    if deferred_facets:
        # An unstamped incoming row (content_type NULL) preserves the target
        # row's ENTIRE facet stamp: a chunk id binds the exact content/path/
        # section/workspace, so on a resumed re-walk the existing stamp is
        # still valid for the unchanged build contract — overwriting it with
        # the incoming NULLs would erase durable inference work and re-run the
        # model for every previously classified section. A stamped incoming
        # row replaces the whole stamp; the CASE keys every facet column on
        # excluded.content_type so old and new stamps never interleave.
        # (Residual: a frontmatter-only edit that leaves section content — and
        # so the chunk id — unchanged keeps its prior deterministic stamp
        # until the next fresh build or single-file delta re-stamps it.)
        facet_columns = set(FACET_STAMP_COLUMNS)
        assignments = ", ".join(
            (
                f"{column}=CASE WHEN excluded.content_type IS NULL "
                f"THEN {column} ELSE excluded.{column} END"
            )
            if column in facet_columns
            else f"{column}=excluded.{column}"
            for column in updated_columns
        )
    else:
        assignments = ", ".join(
            f"{column}=excluded.{column}" for column in updated_columns
        )
    conn.execute(
        f"INSERT INTO {table} ({columns}) VALUES ({placeholders}) "
        f"ON CONFLICT(id) DO UPDATE SET {assignments}",
        _chunk_row_values(
            chunk,
            chunk_id_value=chunk_id_value,
            now_epoch=now_epoch,
            deferred_facets=deferred_facets,
        ),
    )
    row = conn.execute(
        f"SELECT rowid FROM {table} WHERE id = ?",
        (chunk_id_value,),
    ).fetchone()
    if row is None:
        raise RuntimeError("chunk upsert did not produce a primary row")
    return int(row[0])


def stage_chunk_parent(
    conn: sqlite3.Connection,
    *,
    chunk: dict,
    now_epoch: int,
    deferred_facets: bool = False,
) -> int:
    """Upsert one non-searchable canonical parent retained for overflow."""
    from daecore.chunking.identity import canonical_parent_id

    parent_id = str(chunk.get("id") or chunk.get("parent_id") or "")
    if not parent_id:
        raise ValueError("overflow parent requires a stable parent id")
    expected_parent_id = canonical_parent_id(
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
        deferred_facets=deferred_facets,
    )


def stage_chunk(
    conn: sqlite3.Connection,
    *,
    chunk: dict,
    now_epoch: int,
    full_rebuild: bool = True,
    deferred_facets: bool = False,
) -> int:
    """Insert one chunk and its FTS row, without an embedding.

    `chunk` keys: source, source_path, section_path, content, date, type, title,
                  metadata (dict, optional).

    **Full-rebuild only.** The function does
    `INSERT … ON CONFLICT(id) DO UPDATE` for `chunks`, but an unconditional
    `INSERT` for `chunks_fts`, so a second call with the same rowid raises a
    UNIQUE constraint error.
    This is fine because `build_index` always runs `reset_corpus` first.
    Future incremental-update paths must handle FTS / vec replacement
    explicitly (e.g., DELETE-then-INSERT, or ALTER to INSERT OR REPLACE).

    full_rebuild: When True (default), the caller guarantees this rowid
        has been deleted from chunks_fts before this call
        (full-corpus rebuild semantics). When False, raises
        NotImplementedError — incremental indexing must explicitly
        DELETE the old FTS/vec rows before re-inserting. The guard
        prevents silent duplicate-row FTS corruption.
    """
    if not full_rebuild:
        raise NotImplementedError(
            "stage_chunk(full_rebuild=False) is not implemented; incremental "
            "indexing must explicitly DELETE from chunks_fts and vec_chunks "
            "before re-inserting at the same rowid."
        )
    cid = resolve_chunk_id(chunk)
    cur = conn.cursor()
    rowid = _upsert_chunk_row(
        conn,
        chunk=chunk,
        chunk_id_value=cid,
        now_epoch=now_epoch,
        deferred_facets=deferred_facets,
    )

    cur.execute(
        'INSERT INTO chunks_fts(rowid, content, section_path) VALUES (?, ?, ?)',
        (rowid, chunk['content'], chunk.get('section_path')),
    )

    return rowid


def insert_chunk(
    conn: sqlite3.Connection,
    *,
    chunk: dict,
    embedding: bytes | list[float],
    now_epoch: int,
    full_rebuild: bool = True,
) -> int:
    """Insert one chunk, its FTS row, and its packed embedding."""
    rowid = stage_chunk(
        conn,
        chunk=chunk,
        now_epoch=now_epoch,
        full_rebuild=full_rebuild,
    )
    insert_vector_batch(conn, [(rowid, pack_float32(embedding))])
    return rowid


def refresh_chunk_projection(
    conn: sqlite3.Connection,
    chunk_id_val: str,
    *,
    chunk: dict,
    now_epoch: int,
) -> None:
    """Refresh every projected field while preserving FTS/vector sidecars.

    Chunk identity excludes derived metadata, so a source-revision or
    frontmatter-only change can keep the same row/vector while changing stable
    revision identities, provenance, temporal fields, or classifier stamps.
    The ordinary row serializer remains the single writer for both rebuild and
    delta paths.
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
    if rowid != int(existing[0]):
        raise RuntimeError("chunk projection refresh changed the SQLite rowid")


def update_chunk_classifier_stamp(
    conn: sqlite3.Connection,
    chunk_id_val: str,
    *,
    content_type: str,
    content_types: list[str],
    facet_confidence: float | None,
    corpus_date: str | None,
    facet_posteriors: dict[str, float] | None,
    classifier_version: str | None,
    tau_version: str | None,
    zone: str | None,
    now_epoch: int,
    table: str = "chunks",
) -> None:
    """Update only classifier-owned metadata without touching identities.

    ``chunk_parents`` shares the chunks DDL and carries its own classifier
    stamps (canonical overflow parents), so a corpus-wide restamp must be able
    to address both tables.
    """

    if table not in {"chunks", "chunk_parents"}:
        raise ValueError(f"unsupported chunk row table: {table!r}")
    changed = conn.execute(
        f"""
        UPDATE {table} SET
            content_type = ?,
            content_types = ?,
            facet_confidence = ?,
            corpus_date = ?,
            facet_posteriors = ?,
            classifier_version = ?,
            tau_version = ?,
            zone = ?,
            updated_at = ?
        WHERE id = ? AND memory_id IS NULL
        """,
        (
            content_type,
            encode_content_types(content_types),
            facet_confidence,
            corpus_date,
            encode_posteriors(facet_posteriors),
            classifier_version,
            tau_version,
            zone,
            now_epoch,
            chunk_id_val,
        ),
    )
    if changed.rowcount != 1:
        raise KeyError(
            f"cannot restamp missing corpus chunk {chunk_id_val!r} in {table}"
        )


def upsert_memory_chunk(
    conn: sqlite3.Connection,
    *,
    chunk: dict,
    embedding,
    now_epoch: int,
) -> int:
    """Insert or replace one fully projected store-owned memory row."""

    memory_id = str(chunk["memory_id"])
    cid = memory_chunk_id(memory_id)
    cur = conn.cursor()
    old = cur.execute(
        "SELECT rowid, content, section_path FROM chunks WHERE id = ?",
        (cid,),
    ).fetchone()
    if old is not None:
        cur.execute(
            "INSERT INTO chunks_fts(chunks_fts, rowid, content, section_path) "
            "VALUES('delete', ?, ?, ?)",
            (int(old[0]), old[1], old[2]),
        )
        cur.execute("DELETE FROM vec_chunks WHERE rowid = ?", (int(old[0]),))

    rowid = _upsert_chunk_row(
        conn,
        chunk=chunk,
        chunk_id_value=cid,
        now_epoch=now_epoch,
    )
    cur.execute(
        "INSERT INTO chunks_fts(rowid, content, section_path) VALUES (?, ?, ?)",
        (rowid, chunk["content"], chunk.get("section_path")),
    )
    insert_vector_batch(conn, [(rowid, pack_float32(embedding))])
    return rowid


def delete_memory_chunk(conn: sqlite3.Connection, memory_id: str) -> bool:
    """Remove a memory record's index row (all three tables). Returns True
    if a row existed. FTS delete is fed the OLD values per the
    external-content FTS5 contract."""
    cid = memory_chunk_id(memory_id)
    cur = conn.cursor()
    old = cur.execute(
        'SELECT rowid, content, section_path FROM chunks WHERE id = ?', (cid,)
    ).fetchone()
    if old is None:
        return False
    cur.execute(
        "INSERT INTO chunks_fts(chunks_fts, rowid, content, section_path) "
        "VALUES('delete', ?, ?, ?)",
        (old[0], old[1], old[2]),
    )
    cur.execute('DELETE FROM vec_chunks WHERE rowid = ?', (old[0],))
    cur.execute('DELETE FROM chunks WHERE id = ?', (cid,))
    return True
