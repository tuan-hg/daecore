"""
Daecore storage layer — SQLite + sqlite-vec + FTS5.

Single .db file at <repo_root>/.daecore/index.db by default (override via
`[index].path` in daecore.toml or the `DAECORE_INDEX` env var). Schema is the
durable contract; indexer/searcher/server all go through this module.

Tables (production):
  chunks             — full text + metadata, primary table
  chunks_fts         — FTS5 (BM25) external-content view of `chunks.content`
  vec_chunks         — sqlite-vec dense embeddings (rowid joins back to chunks)
  chunk_references   — 1-hop reference graph for cross-doc expansion
                       (ADR↔ADR, ADR↔ticket-ID, ...). Disabled by default;
                       see `SemanticSearcher.hybrid_search`.
  daecore_meta          — k/v config (embedder model id, dim, indexed_at, chunking,
                        schema_version)

Embedding dim is governed by `EMBED_DIM` below. `vec_chunks` is recreated at
the chosen dim each time `init_schema()` runs.

Stable chunk id:
  id = sha256(content + '\\x1f' + source_path + '\\x1f' + (section_path or ''))[:32]

Stability matters: cache reuse keys on this id across re-index runs.
Same text + same provenance == same id.

Schema version is bumped whenever the table layout changes. `init_schema()`
writes the current SCHEMA_VERSION on every call; callers can inspect via
`get_meta(conn, 'schema_version')`. Mismatches are diagnostic — the system
rebuilds from source on every `daecore refresh`, so there is no in-place
migration; drift is cosmetic until the next refresh closes it.
"""
import hashlib

# Single source of truth for the embedder.
#
# Default ships a fastembed-downloadable model so a fresh checkout works
# without any local LoRA bundle: `BAAI/bge-base-en-v1.5` (768-dim, MIT,
# v1.5 release notes confirm prefix-free retrieval).
#
# To opt-in to a custom LoRA fine-tune produced outside the shipped CLI:
#   DAECORE_EMBED_MODEL=daecore/<your-bundle-name>
# The bundle must be present at `<repo_root>/models/<your-bundle-name>/`
# or at the path in `DAECORE_LORA_ONNX_DIR`. Any model id starting with
# `daecore/` routes through `lora_embedder.LoraOnnxEmbedder`; everything
# else through fastembed.
import sqlite3
import sys
from pathlib import Path

import sqlite_vec

from daecore import envconf

DEFAULT_EMBED_MODEL = 'BAAI/bge-base-en-v1.5'
# Env override > package default. envconf returns None for unset env so the
# env-overrides-toml chain in :func:`config.loader._build_config` works; the
# module-level constant here needs a concrete fallback for ``infer_embed_dim``.
EMBED_MODEL = envconf.get('DAECORE_EMBED_MODEL') or DEFAULT_EMBED_MODEL


# Both the LoRA and the fastembed default are bge-base (768d). bge-large
# variants are 1024d. bge-small is 384d. Keep this map in sync if the
# default ever changes.
_DIM_BY_MODEL_PREFIX = {
    'daecore/bge-base-': 768,
    'BAAI/bge-base-': 768,
    'BAAI/bge-large-': 1024,
    'BAAI/bge-small-': 384,
    'mixedbread-ai/mxbai-embed-large': 1024,
}


def infer_embed_dim(model: str) -> int:
    """Look up the embedding dim for a model id.

    Public helper so callers (indexer, searcher) can compute the correct
    dim after resolving the model id from `Config.embedder_model` rather
    than the env-time `EMBED_MODEL` constant.
    """
    for prefix, dim in _DIM_BY_MODEL_PREFIX.items():
        if model.startswith(prefix):
            return dim
    # Conservative fallback — fastembed will surface the real dim once loaded.
    return 768


# Backward-compat alias; prefer `infer_embed_dim` going forward.
_infer_embed_dim = infer_embed_dim

EMBED_DIM = infer_embed_dim(EMBED_MODEL)
EMBED_QUERY_PREFIX = ''  # bge-base/large v1.5 are both prefix-free

# Cross-encoder reranker.
#
# Default ships the publicly available Jina turbo (~137 MB,
# fastembed-downloadable) so a fresh checkout works zero-config.
#
# Opt-in to a custom reranker LoRA produced outside the shipped CLI:
#   DAECORE_RERANKER=daecore/<your-bundle-name>
# The bundle must live at `<repo_root>/models/<your-bundle-name>/` or at
# the path in `DAECORE_LORA_RERANKER_DIR`. `daecore/`-prefixed ids route
# through `LoraOnnxReranker`; everything else through
# `fastembed.TextCrossEncoder`.
DEFAULT_RERANKER_MODEL = 'jinaai/jina-reranker-v1-turbo-en'
RERANKER_MODEL = envconf.get('DAECORE_RERANKER') or DEFAULT_RERANKER_MODEL

# Vetted-by-default model id allow-list. Anything outside this list
# requires `DAECORE_ALLOW_ARBITRARY_MODELS=1`. A typo'd or typo-squatted
# HF repo id would otherwise silently download a malicious ONNX bundle
# and run it. `daecore/*` ids are always allowed because they route
# through `LoraOnnxEmbedder` / `LoraOnnxReranker` and load from a local
# `DAECORE_LORA_*_DIR` — no remote download path.
ALLOWED_EMBEDDER_MODELS = frozenset({
    'BAAI/bge-base-en-v1.5',
    'BAAI/bge-large-en-v1.5',
    'BAAI/bge-small-en-v1.5',
    'mixedbread-ai/mxbai-embed-large-v1',
})
# Keep this to the intersection of "FastEmbed TextCrossEncoder can load it"
# and "license is safe as a default-allow-listed remote download." Notably:
# - `BAAI/bge-reranker-v2-m3` is Apache-2.0 but not FastEmbed-supported yet.
# - `jinaai/jina-reranker-v2-base-multilingual` is FastEmbed-supported but
#   CC-BY-NC-4.0, so users must opt in with DAECORE_ALLOW_ARBITRARY_MODELS=1.
ALLOWED_RERANKER_MODELS = frozenset({
    'Xenova/ms-marco-MiniLM-L-6-v2',
    'Xenova/ms-marco-MiniLM-L-12-v2',
    'BAAI/bge-reranker-base',
    'jinaai/jina-reranker-v1-tiny-en',
    'jinaai/jina-reranker-v1-turbo-en',
})


def _check_model_allowed(model_id: str, allowed: frozenset, kind: str) -> None:
    """Enforce the model allow-list. Raises ValueError on violation.

    Bypassed entirely when `DAECORE_ALLOW_ARBITRARY_MODELS=1`. Local
    `daecore/*` ids are always allowed (they don't hit a remote registry).
    """
    if bool(envconf.get('DAECORE_ALLOW_ARBITRARY_MODELS')):
        return
    if model_id.startswith('daecore/'):
        return
    if model_id in allowed:
        return
    raise ValueError(
        f"{kind} model {model_id!r} is not in the vetted allow-list. "
        f"Allowed: {sorted(allowed)}. To opt out (e.g. for a private "
        f"or freshly-released model), set DAECORE_ALLOW_ARBITRARY_MODELS=1 "
        f"— this disables the typo-squat / supply-chain guard."
    )

# Schema version. Bump when table layout changes. Recorded under
# `daecore_meta.schema_version` on every `init_schema()` call so an old
# index file can be detected and rebuilt rather than read at the wrong
# shape. See docs/schema-versioning.md for how this coordinates with
# MEMORY_SCHEMA_VERSION and the migrations runner.
SCHEMA_VERSION = 11  # v11: + record_kind + record_kind_confidence (orthogonal incident|learning axis; routes recall_errors vs recall_lessons by what the record IS, not resolution-evidence). chunks are rebuild-only, so the bump forces init_schema's cold rebuild like the v9/v10 columns did

# Backward-compat alias for `searcher._load()` which still passes this name
# to `init_schema()`. Tracks `EMBED_DIM` so a model swap stays consistent.
PHASE1_EMBED_DIM = EMBED_DIM


def _count_rows(conn: sqlite3.Connection, table: str) -> int:
    row = conn.execute(f'SELECT COUNT(*) AS n FROM {table}').fetchone()
    return int(row['n']) if row else 0


def _ensure_meta_table(conn: sqlite3.Connection) -> None:
    conn.execute(
        'CREATE TABLE IF NOT EXISTS daecore_meta (key TEXT PRIMARY KEY, value TEXT)'
    )


def chunk_id(content: str, source_path: str, section_path: str | None = None) -> str:
    """Stable, content-addressed id."""
    raw = content + '\x1f' + source_path + '\x1f' + (section_path or '')
    return hashlib.sha256(raw.encode('utf-8')).hexdigest()[:32]


def open_db(
    db_path: str | Path,
    *,
    encryption_key: bytes | None = None,
) -> sqlite3.Connection:
    """Open a connection with sqlite-vec loaded. Caller owns lifecycle.

    `check_same_thread=False`: the MCP server holds a singleton searcher
    whose connection is reused across asyncio worker threads. Writes are
    serialized through `_rebuild_lock` upstream; reads are concurrent
    under the GIL. Default `True` raises ProgrammingError on cross-thread
    access — surfaced to clients as "thread-isolation error".

    ``encryption_key`` (32 bytes when set) routes through
    :func:`daecore.storage.encrypted.open_encrypted_db` so the index can
    optionally share the SQLCipher substrate the memory store uses. When
    ``None`` (default), the connection is plain sqlite3 — the at-rest
    encryption flip is opt-in until the index.db migration cluster lands.

    Note: sqlite-vec loads the same way against both sqlite3 and
    sqlcipher3 connections (the latter is a CPython-level fork of the
    former that supports the same extension surface).
    """
    db_path = Path(db_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    if encryption_key is not None:
        # Lazy import to avoid forcing every storage consumer to load
        # sqlcipher3 — encryption is still opt-in for the index layer.
        from daecore.storage.encrypted import open_encrypted_db
        conn = open_encrypted_db(db_path, encryption_key)
    else:
        conn = sqlite3.connect(str(db_path), check_same_thread=False)
        conn.row_factory = sqlite3.Row
    conn.enable_load_extension(True)
    sqlite_vec.load(conn)
    conn.enable_load_extension(False)
    # WAL mode persists at the database level; idempotent on re-open.
    # synchronous=NORMAL and wal_autocheckpoint are connection-scoped; safe to
    # set every open. Together these cut fsync stalls without sacrificing
    # crash-consistency: WAL+NORMAL guarantees durability after the next
    # checkpoint even if the process is killed mid-write.
    # SQLite WAL — distinct from the application-level write buffer in
    # daecore/store/. See store/RESPONSIBILITY.md for the two-layer
    # distinction.
    conn.execute('PRAGMA journal_mode=WAL')
    conn.execute('PRAGMA synchronous=NORMAL')
    conn.execute('PRAGMA wal_autocheckpoint=1000')
    return conn


_ORPHAN_TABLES = (
    # Multi-vector / HQE retrieval lane: tables remained from a prior
    # schema after the lane was removed (it regressed MRR@10 in eval).
    # 2026-05-08 sandbox re-attempt also rejected on the augmented
    # paraphrase-stratum eval (paired CI confirms regression on overall
    # hit@5 / hit@20); the multi-vector retry sequence is retired.
    'chunk_variants_fts',
    'vec_variants',
    'chunk_variants',
    # Autonomous indexing scaffolding: tables were created but never
    # populated; the feature was deferred and the surface is dead.
    'pending_queue',
    'few_shot_anchors',
)


def _drop_orphan_tables(cur: sqlite3.Cursor) -> None:
    """Best-effort cleanup of tables removed in schema v3+.

    Idempotent — DROP TABLE IF EXISTS swallows missing tables. Runs once
    per init_schema() and reset_corpus(). New databases never see these tables.
    """
    for name in _ORPHAN_TABLES:
        cur.execute(f'DROP TABLE IF EXISTS {name}')


class SchemaMismatchError(RuntimeError):
    """Raised on a read path when on-disk schema doesn't match running code.

    Tells the caller to run `daecore refresh`. The indexer (write path) never
    raises this — it upgrades in place via `init_schema`. Readers must
    NOT call `init_schema` because it is destructive (drops chunks/FTS/vec
    on drift); readers call `verify_schema` instead.
    """


class EmbedderMismatchError(RuntimeError):
    """Raised when query embedder differs from the embedder that built the index.

    Different embedders produce vectors in incompatible latent spaces, so
    dense retrieval silently returns garbage when the active model and the
    indexed model disagree. Both BGE-base and most LoRA fine-tunes produce
    768-d vectors, so the dim check in `verify_schema` does not catch this
    — surfacing the model-id mismatch is the only legible signal.

    Recovery: rebuild the index under the active embedder
    (`daecore refresh`), or set the active embedder to match the indexed
    one, or explicitly bypass with `DAECORE_ALLOW_EMBEDDER_MISMATCH=1` for
    forensics on a known-mismatched corpus.
    """


def verify_schema(
    conn: sqlite3.Connection,
    embed_dim: int = EMBED_DIM,
    embedder_model: str | None = None,
) -> None:
    """Read-only schema check for `searcher` / `server` paths.

    Raises `SchemaMismatchError` on missing tables, version drift, legacy
    columns, or embedder-dim drift. Never mutates the database. The error
    message names the user-visible recovery action (`daecore refresh`).

    `embed_dim` is the dimension the *current* configured embedder
    produces. If the stored `embedder_dim` meta differs, the on-disk
    `vec_chunks` rows are the wrong shape for the current embedder
    and search would either crash inside sqlite-vec or return garbage
    similarities — surfacing the mismatch here keeps the failure mode
    legible.
    """
    cur = conn.cursor()
    chunks_exists = bool(cur.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='chunks'"
    ).fetchone())
    if not chunks_exists:
        raise SchemaMismatchError(
            'Index has no chunks table. Run `daecore refresh` to build the index.'
        )

    existing_version = get_meta(conn, 'schema_version')
    if existing_version != str(SCHEMA_VERSION):
        raise SchemaMismatchError(
            f'Index schema_version is {existing_version or "pre-versioned"} but '
            f'this daecore expects v{SCHEMA_VERSION}. Run `daecore refresh` to rebuild.'
        )

    column_names = {row[1] for row in cur.execute('PRAGMA table_info(chunks)')}
    legacy_cols = sorted(column_names & {'content_hash', 'context', 'context_status'})
    if legacy_cols:
        raise SchemaMismatchError(
            f'Index has legacy columns {legacy_cols} from an older schema. '
            f'Run `daecore refresh` to rebuild.'
        )

    vec_exists = bool(cur.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='vec_chunks'"
    ).fetchone())
    if not vec_exists:
        raise SchemaMismatchError(
            'Index has chunks but no vec_chunks table. Run `daecore refresh` to rebuild.'
        )

    # FTS5 virtual table for the BM25 lane. Without it the searcher
    # silently degrades to dense-only — recall drops by ~10pp and the
    # only tell is a missing column in the query plan. Surfacing it
    # here makes the failure mode legible.
    fts_exists = bool(cur.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='chunks_fts'"
    ).fetchone())
    if not fts_exists:
        raise SchemaMismatchError(
            'Index has chunks but no chunks_fts (FTS5) table. BM25 retrieval '
            'would silently degrade to dense-only. Run `daecore refresh` to rebuild.'
        )

    stored_dim_str = get_meta(conn, 'embedder_dim')
    if stored_dim_str is not None:
        try:
            stored_dim = int(stored_dim_str)
        except ValueError:
            raise SchemaMismatchError(
                f'Index meta `embedder_dim` is {stored_dim_str!r}, expected '
                f'an integer. Run `daecore refresh` to rebuild.'
            ) from None
        if stored_dim != embed_dim:
            raise SchemaMismatchError(
                f'Index was built with embedder_dim={stored_dim} but the '
                f'configured embedder produces dim={embed_dim}. The vec_chunks '
                f'rows are the wrong shape for the current model. '
                f'Run `daecore refresh` to rebuild.'
            )

    if embedder_model is not None:
        # Same-dim embedders (BGE-base 768 vs LoRA-fine-tune 768) live in
        # different latent spaces; the dim check above is not sufficient.
        # Override env exists for forensics on a known-mismatched corpus.
        stored_model = get_meta(conn, 'embedder_model')
        if (
            stored_model is not None
            and stored_model != embedder_model
            and not envconf.get('DAECORE_ALLOW_EMBEDDER_MISMATCH')
        ):
            raise EmbedderMismatchError(
                f'Index was built with embedder_model={stored_model!r} but the '
                f'active embedder is {embedder_model!r}. Dense retrieval would '
                f'return garbage. Run `daecore refresh` to rebuild under the '
                f'active model, or set the active embedder to match the index, '
                f'or set `DAECORE_ALLOW_EMBEDDER_MISMATCH=1` to bypass.'
            )



def init_schema(conn: sqlite3.Connection, embed_dim: int = EMBED_DIM) -> None:
    """Create all tables idempotently. **Destructive** on schema drift —
    indexer / write paths only. Readers call `verify_schema`.

    Cleans up tables retired in v3 (HQE multi-vector) and v4 (autonomous-
    indexing scaffolding) on existing databases. New databases never see them.

    On schema-version mismatch (existing DB built under an older daecore),
    drops the structurally-changed tables so the CREATE-IF-NOT-EXISTS pass
    below recreates them with the current shape. Drift cost: one cold rebuild.
    """
    cur = conn.cursor()
    _drop_orphan_tables(cur)

    existing_version = get_meta(conn, 'schema_version')
    chunks_exists = bool(cur.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='chunks'"
    ).fetchone())
    # Defensive shape check — schema_version meta can drift from the actual
    # chunks-table columns if a prior migration was interrupted. If chunks
    # has a column that the current schema removed, force a rebuild.
    has_legacy_columns = False
    if chunks_exists:
        column_names = {row[1] for row in cur.execute('PRAGMA table_info(chunks)')}
        has_legacy_columns = bool(column_names & {'content_hash', 'context', 'context_status'})
    needs_rebuild = chunks_exists and (
        existing_version != str(SCHEMA_VERSION) or has_legacy_columns
    )
    if needs_rebuild:
        if has_legacy_columns:
            legacy = sorted(column_names & {'content_hash', 'context', 'context_status'})
            reason = f"legacy chunks columns present {legacy}"
        else:
            reason = f"schema_version {existing_version or 'pre-versioned'} -> {SCHEMA_VERSION}"
        print(
            f"daecore: schema upgrade -- {reason}; dropping legacy tables "
            f"(full re-embed on this refresh)",
            file=sys.stderr,
        )
        cur.executescript("""
            DROP TABLE IF EXISTS chunks_fts;
            DROP TABLE IF EXISTS vec_chunks;
            DROP TABLE IF EXISTS chunk_references;
            DROP TABLE IF EXISTS chunks;
        """)
        conn.commit()

    cur.executescript("""
    CREATE TABLE IF NOT EXISTS chunks (
        id              TEXT PRIMARY KEY,
        source          TEXT NOT NULL,
        source_path     TEXT,
        section_path    TEXT,
        content         TEXT NOT NULL,
        date            TEXT,
        type            TEXT,
        title           TEXT,
        metadata        TEXT,
        -- Facet-routing columns (nullable; populated by the content-type
        -- classifier, NULL on unclassified chunks). content_type drives the
        -- fixed semantic recall tools; authority + lifecycle_state feed
        -- composite ranking; facet_confidence records the classifier margin;
        -- action_vector mirrors the memory-record axis for corpus parity.
        content_type    TEXT,
        lifecycle_state TEXT,
        authority       TEXT,
        facet_confidence REAL,
        action_vector   TEXT,
        -- Orthogonal record-kind axis (incident | learning | NULL): routes
        -- recall_errors (incident) vs recall_lessons (learning) by what the
        -- record IS, not by query-time resolution-evidence. NULL on
        -- non-experiential or abstained chunks. record_kind_confidence is the
        -- classifier margin (NULL = deterministic seed, REAL = embedding-derived).
        record_kind     TEXT,
        record_kind_confidence REAL,
        -- Per-document temporal stamp (ISO-8601 date or NULL), resolved at
        -- ingest from frontmatter > in-body marker > git commit date. Orders
        -- corpus hits in recall_timeline. NOT part of index_signature: a
        -- git-derived date can legitimately change across rebuilds.
        corpus_date     TEXT,
        created_at      INTEGER NOT NULL,
        updated_at      INTEGER NOT NULL
    );

    CREATE INDEX IF NOT EXISTS idx_chunks_source ON chunks(source);

    -- Explicit cross-reference graph for 1-hop expansion at
    -- query time. src_chunk_id → dst_source_path (file-level granularity;
    -- multiple chunks per ADR resolve at expand time via a JOIN on
    -- chunks.source_path). ref_type = 'code' | 'path' | 'slug'.
    CREATE TABLE IF NOT EXISTS chunk_references (
        src_chunk_id    TEXT NOT NULL REFERENCES chunks(id) ON DELETE CASCADE,
        dst_source_path TEXT NOT NULL,
        ref_type        TEXT NOT NULL CHECK (ref_type IN ('code', 'path', 'slug')),
        confidence      REAL NOT NULL,
        PRIMARY KEY (src_chunk_id, dst_source_path, ref_type)
    );
    CREATE INDEX IF NOT EXISTS idx_refs_src ON chunk_references(src_chunk_id);
    CREATE INDEX IF NOT EXISTS idx_refs_dst ON chunk_references(dst_source_path);
    """)

    # vec0 needs explicit dim; cosine metric so distance == 1 - cos_sim.
    cur.execute(
        f"CREATE VIRTUAL TABLE IF NOT EXISTS vec_chunks USING vec0("
        f"embedding float[{embed_dim}] distance_metric=cosine)"
    )

    cur.execute(
        "CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5("
        "content, section_path, content='chunks', content_rowid='rowid', "
        "tokenize='unicode61')"
    )

    conn.commit()
    set_meta(conn, 'schema_version', str(SCHEMA_VERSION))
    # set_meta's INSERT opens an implicit tx (Python sqlite3 default mode);
    # close it so callers can open their own explicit BEGIN later.
    conn.commit()


def reset_corpus(conn: sqlite3.Connection) -> None:
    """Wipe all chunk-related tables. Used by full reindex."""
    cur = conn.cursor()
    _drop_orphan_tables(cur)
    # vec0 doesn't support DELETE without rowid filter cleanly across versions;
    # drop+recreate is the portable path. Caller runs init_schema next.
    cur.executescript("""
        DROP TABLE IF EXISTS chunks_fts;
        DROP TABLE IF EXISTS vec_chunks;
        DELETE FROM chunk_references;
        DELETE FROM chunks;
    """)
    conn.commit()


def insert_chunk(
    conn: sqlite3.Connection,
    *,
    chunk: dict,
    embedding: list[float],
    now_epoch: int,
    full_rebuild: bool = True,
) -> int:
    """Insert one chunk + its embedding. Returns the chunks.rowid.

    `chunk` keys: source, source_path, section_path, content, date, type, title,
                  metadata (dict, optional).

    **Full-rebuild only.** The function does
    `INSERT … ON CONFLICT(id) DO UPDATE` for `chunks`, but unconditional
    `INSERT` for `chunks_fts` and `vec_chunks`, so a second call with
    the same rowid raises a UNIQUE constraint error on those tables.
    This is fine because `build_index` always runs `reset_corpus` first.
    Future incremental-update paths must handle FTS / vec replacement
    explicitly (e.g., DELETE-then-INSERT, or ALTER to INSERT OR REPLACE).

    full_rebuild: When True (default), the caller guarantees this rowid
        has been deleted from chunks_fts and vec_chunks before this call
        (full-corpus rebuild semantics). When False, raises
        NotImplementedError — incremental indexing must explicitly
        DELETE the old FTS/vec rows before re-inserting. The guard
        prevents silent duplicate-row FTS corruption.
    """
    if not full_rebuild:
        raise NotImplementedError(
            "insert_chunk(full_rebuild=False) is not implemented; incremental "
            "indexing must explicitly DELETE from chunks_fts and vec_chunks "
            "before re-inserting at the same rowid."
        )
    import json as _json

    cid = chunk_id(
        chunk['content'], chunk.get('source_path', ''), chunk.get('section_path')
    )
    metadata_json = _json.dumps(chunk['metadata']) if chunk.get('metadata') else None

    cur = conn.cursor()
    cur.execute(
        """
        INSERT INTO chunks (
            id, source, source_path, section_path,
            content, date, type, title, metadata,
            content_type, lifecycle_state, authority, facet_confidence, action_vector,
            record_kind, record_kind_confidence,
            corpus_date, created_at, updated_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(id) DO UPDATE SET
            source=excluded.source,
            source_path=excluded.source_path,
            section_path=excluded.section_path,
            content=excluded.content,
            date=excluded.date,
            type=excluded.type,
            title=excluded.title,
            metadata=excluded.metadata,
            content_type=excluded.content_type,
            lifecycle_state=excluded.lifecycle_state,
            authority=excluded.authority,
            facet_confidence=excluded.facet_confidence,
            action_vector=excluded.action_vector,
            record_kind=excluded.record_kind,
            record_kind_confidence=excluded.record_kind_confidence,
            corpus_date=excluded.corpus_date,
            updated_at=excluded.updated_at
        """,
        (
            cid,
            chunk['source'],
            chunk.get('source_path'),
            chunk.get('section_path'),
            chunk['content'],
            chunk.get('date'),
            chunk.get('type'),
            chunk.get('title'),
            metadata_json,
            chunk.get('content_type'),
            chunk.get('lifecycle_state'),
            chunk.get('authority'),
            chunk.get('facet_confidence'),
            chunk.get('action_vector'),
            chunk.get('record_kind'),
            chunk.get('record_kind_confidence'),
            chunk.get('corpus_date'),
            now_epoch,
            now_epoch,
        ),
    )
    rowid = cur.execute('SELECT rowid FROM chunks WHERE id = ?', (cid,)).fetchone()[0]

    cur.execute(
        'INSERT INTO chunks_fts(rowid, content, section_path) VALUES (?, ?, ?)',
        (rowid, chunk['content'], chunk.get('section_path')),
    )

    cur.execute(
        'INSERT INTO vec_chunks(rowid, embedding) VALUES (?, ?)',
        (rowid, sqlite_vec.serialize_float32(embedding)),
    )
    return rowid


def update_chunk_facets(
    conn: sqlite3.Connection,
    chunk_id_val: str,
    *,
    content_type: str | None,
    lifecycle_state: str | None,
    authority: str | None,
    facet_confidence: float | None,
    action_vector: str | None,
    corpus_date: str | None,
    record_kind: str | None,
    record_kind_confidence: float | None,
    now_epoch: int,
) -> None:
    """Re-stamp the facet + corpus_date columns of an already-indexed chunk.

    Touches neither `chunks_fts` nor `vec_chunks`: the chunk's content and
    embedding are unchanged (a frontmatter-only edit changes no chunk id), so
    only the derived metadata columns move. This lets the delta path propagate
    a frontmatter transition (e.g. a new `date:` or `authority:`) onto rows
    that were not re-inserted, without re-embedding them.

    `record_kind`/`record_kind_confidence` are written unconditionally like the
    other facets; the delta re-classify pass reads the existing values and
    passes them back unchanged (it does not re-classify record_kind), so an
    embedding-derived record_kind survives a content_type re-stamp.
    """
    conn.execute(
        """
        UPDATE chunks SET
            content_type = ?,
            lifecycle_state = ?,
            authority = ?,
            facet_confidence = ?,
            action_vector = ?,
            corpus_date = ?,
            record_kind = ?,
            record_kind_confidence = ?,
            updated_at = ?
        WHERE id = ?
        """,
        (
            content_type,
            lifecycle_state,
            authority,
            facet_confidence,
            action_vector,
            corpus_date,
            record_kind,
            record_kind_confidence,
            now_epoch,
            chunk_id_val,
        ),
    )


def get_chunk_count(conn: sqlite3.Connection) -> int:
    return _count_rows(conn, 'chunks')


def get_chunk_counts_by_source(conn: sqlite3.Connection) -> dict[str, int]:
    """Return ``{source_name: chunk_count}`` for every source in the index.

    Consolidates the inline ``SELECT source, COUNT(*) FROM chunks
    GROUP BY source`` pattern that appeared across CLI ``stats``,
    doctor source-quality, server inventory, and the UI server. Callers
    sort the result themselves; this helper does not impose an order.
    """
    rows = conn.execute(
        'SELECT source, COUNT(*) AS n FROM chunks GROUP BY source'
    ).fetchall()
    out: dict[str, int] = {}
    for row in rows:
        # Tolerate both Row and tuple result shapes — some callers wrap
        # connections with row_factory, others do not.
        name = row[0] if not hasattr(row, 'keys') else row['source']
        count = row[1] if not hasattr(row, 'keys') else row['n']
        out[str(name)] = int(count)
    return out


def insert_references(
    conn: sqlite3.Connection,
    src_chunk_id: str,
    refs: list[tuple[str, str, float]],
) -> int:
    """Bulk insert chunk_references for one source chunk.

    `refs` is the list returned by `graph_extract.extract_references()`:
    [(dst_source_path, ref_type, confidence), ...].

    Returns the number of rows actually inserted (deduped against existing).
    """
    if not refs:
        return 0
    cur = conn.cursor()
    n = 0
    for dst, rtype, conf in refs:
        cur.execute(
            "INSERT OR IGNORE INTO chunk_references "
            "(src_chunk_id, dst_source_path, ref_type, confidence) "
            "VALUES (?, ?, ?, ?)",
            (src_chunk_id, dst, rtype, float(conf)),
        )
        n += cur.rowcount or 0
    return n


def get_reference_count(conn: sqlite3.Connection) -> int:
    return _count_rows(conn, 'chunk_references')


def get_meta(conn: sqlite3.Connection, key: str) -> str | None:
    """Reserved for future per-DB metadata (e.g. embedder model id).

    Stored in a key/value table created on first set.
    """
    _ensure_meta_table(conn)
    row = conn.execute('SELECT value FROM daecore_meta WHERE key = ?', (key,)).fetchone()
    return row['value'] if row else None


def set_meta(conn: sqlite3.Connection, key: str, value: str) -> None:
    _ensure_meta_table(conn)
    conn.execute(
        'INSERT INTO daecore_meta(key, value) VALUES (?, ?) '
        'ON CONFLICT(key) DO UPDATE SET value = excluded.value',
        (key, value),
    )
