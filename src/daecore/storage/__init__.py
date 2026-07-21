"""
Daecore storage layer — SQLite + sqlite-vec + FTS5.

The logical global-index base defaults to ``~/.daecore/index.db`` (override
via ``[index].path`` or ``DAECORE_INDEX``). Serving resolves that base to an
immutable generation through the active pointer. Schema is the durable
contract; indexer/searcher/server all go through this module.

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
import json

# Single source of truth for the embedder.
#
# Default ships a fastembed-servable model so a fresh checkout works without
# any local bundle: `Alibaba-NLP/gte-modernbert-base` (768-dim, Apache-2.0,
# prefix-free CLS encoder; registered + staged by `inference.model_registry`).
#
# To opt-in to a custom LoRA fine-tune produced outside the shipped CLI:
#   DAECORE_EMBED_MODEL=daecore/<your-bundle-name>
# The bundle must be present at `<repo_root>/models/<your-bundle-name>/`
# or at the path in `DAECORE_LORA_ONNX_DIR`. Any model id starting with
# `daecore/` routes through `lora_embedder.LoraOnnxEmbedder`; everything
# else through fastembed.
import sqlite3
import sys
from dataclasses import dataclass
from pathlib import Path

import sqlite_vec

from daecore import envconf

DEFAULT_EMBED_MODEL = 'Alibaba-NLP/gte-modernbert-base'
# Env override > package default. envconf returns None for unset env so the
# env-overrides-toml chain in :func:`config.loader._build_config` works; the
# module-level constant here needs a concrete fallback for ``infer_embed_dim``.
EMBED_MODEL = envconf.get('DAECORE_EMBED_MODEL') or DEFAULT_EMBED_MODEL


# The default (gte-modernbert-base) and the bge-base family are 768d. bge-large
# variants are 1024d. bge-small is 384d. Keep this map in sync with the embedder
# specs in ``inference.model_registry`` (drift-guarded by its tests).
_DIM_BY_MODEL_PREFIX = {
    'Alibaba-NLP/gte-modernbert-base': 768,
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


EMBED_DIM = infer_embed_dim(EMBED_MODEL)
EMBED_QUERY_PREFIX = ''  # gte-modernbert-base (default) and bge v1.5 are prefix-free

# Cross-encoder reranker.
#
# Default ships the gte-reranker-modernbert base (int8 ONNX, torch-free),
# staged on first use from a pinned, checksum-verified HF revision so a
# fresh checkout works zero-config. A fine-tuned bundle hot-swaps in via
# DAECORE_LORA_RERANKER_DIR (or a `daecore/<name>` id) with no code change.
#
# Override with your own reranker:
#   DAECORE_RERANKER=daecore/<your-bundle-name>
# The bundle must live at `<repo_root>/models/<your-bundle-name>/` or at
# the path in `DAECORE_LORA_RERANKER_DIR`. `daecore/`-prefixed ids route
# through `LoraOnnxReranker`; everything else through
# `fastembed.TextCrossEncoder`.
DEFAULT_RERANKER_MODEL = 'daecore/gte-reranker-modernbert'
RERANKER_MODEL = envconf.get('DAECORE_RERANKER') or DEFAULT_RERANKER_MODEL

# Vetted-by-default model id allow-list. Anything outside this list
# requires `DAECORE_ALLOW_ARBITRARY_MODELS=1`. A typo'd or typo-squatted
# HF repo id would otherwise silently download a malicious ONNX bundle
# and run it. `daecore/*` ids are always allowed because they route
# through `LoraOnnxEmbedder` / `LoraOnnxReranker`: either a local
# `DAECORE_LORA_*_DIR` bundle, or an off-the-shelf bundle staged on first
# use from a pinned, checksum-verified HF revision (see lora_reranker).
ALLOWED_EMBEDDER_MODELS = frozenset({
    'Alibaba-NLP/gte-modernbert-base',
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

# Schema version. Recorded under `daecore_meta.schema_version` on every
# `init_schema()` call so an old index file can be detected and rebuilt
# rather than read at the wrong shape. See docs/schema-versioning.md for how
# this coordinates with MEMORY_SCHEMA_VERSION and the migrations runner.
#
# Versioning convention: a MAJOR/structural change (new table, new column,
# dropped column) bumps the INTEGER (e.g. 12 -> 13). A MINOR change that only
# renames or re-labels within the same shape bumps the DECIMAL — use a SINGLE
# decimal place (13.1, 13.2, …; the tenth step rolls to the next integer, so
# 13.x values never collapse under str()). Any change in the recorded string
# forces init_schema's cold rebuild.
SCHEMA_VERSION = 13.1  # v13.1: project_id -> workspace_id column rename (multi-workspace corpus — one global ~/.daecore index tags every row with the absorbed workspace it came from; NULL on single-repo/legacy rows). v13: added the multi-workspace scope column. v12: content_type goes multi-label (content_types JSON set + facet_posteriors + classifier/tau versions); record_kind dropped (content_type is the single routing axis); + memory_class/memory_id (written/imported memory records share this index) + zone + valid_at/invalid_at coordinates. Bump forces init_schema's cold rebuild

def _count_rows(conn: sqlite3.Connection, table: str) -> int:
    row = conn.execute(f'SELECT COUNT(*) AS n FROM {table}').fetchone()
    return int(row['n']) if row else 0


def _ensure_meta_table(conn: sqlite3.Connection) -> None:
    conn.execute(
        'CREATE TABLE IF NOT EXISTS daecore_meta (key TEXT PRIMARY KEY, value TEXT)'
    )


def chunk_id(
    content: str,
    source_path: str,
    section_path: str | None = None,
    workspace_id: str | None = None,
) -> str:
    """Stable, content-addressed id.

    `workspace_id` (global multi-project mode) namespaces the hash so two
    absorbed repos with an identical file at the same relative path get
    distinct ids instead of colliding in the shared index. Omitted / None
    reproduces the original single-repo id byte-for-byte.
    """
    raw = content + '\x1f' + source_path + '\x1f' + (section_path or '')
    if workspace_id:
        raw = workspace_id + '\x1f' + raw
    return hashlib.sha256(raw.encode('utf-8')).hexdigest()[:32]


def memory_chunk_id(memory_id: str) -> str:
    """Stable id for a memory record's index row.

    Deliberately NOT content-addressed: a memory record keeps one index row
    across content edits and lifecycle transitions, so the outbox can upsert
    in place instead of leaking stale rows.
    """
    return f'mem:{memory_id}'


def encode_content_types(types: object) -> str | None:
    """Canonical JSON serialization for the content_types set column.

    Sorted, deduplicated array — byte-stable for identical sets so the column
    is comparable across rebuilds. None/empty stays NULL (unstamped).
    """
    if not types:
        return None
    if isinstance(types, str):
        types = [types]
    cleaned = sorted({str(t) for t in types if t})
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

    ``encryption_key`` is an explicit 32-byte override. When omitted, the
    logical index path resolves its own posture: an activated encrypted index
    derives the installation-global index key, while a pre-cutover plaintext
    index remains readable only until the one-time migration publishes the
    irreversible encryption marker.

    Note: sqlite-vec loads the same way against both sqlite3 and
    sqlcipher3 connections (the latter is a CPython-level fork of the
    former that supports the same extension surface).

    Generational resolution: when a ``<db_path>.pointer.json`` sibling exists
    (see :mod:`daecore.storage.index_generations`), the connection opens the
    generation file the pointer names instead of ``db_path`` itself. This is
    what lets every consumer keep passing the logical ``config.index_path``
    while builds install side-by-side generations; paths without a pointer
    (legacy layout, temp/generation files, the memory store) pass through
    untouched.
    """
    from daecore.storage.index_generations import logical_index_base, resolve_index_path
    from daecore.storage.index_key import key_for_open

    requested_path = Path(db_path)
    logical_base = logical_index_base(requested_path)
    db_path = (
        requested_path
        if requested_path != logical_base
        else resolve_index_path(logical_base)
    )
    if encryption_key is None:
        encryption_key = key_for_open(
            logical_base=logical_base,
            resolved_path=db_path,
        )
    if encryption_key is not None:
        # Lazy import keeps plaintext pre-cutover and isolated-test opens from
        # importing sqlcipher3 when no index key is required.
        from daecore.storage.encrypted import open_encrypted_db
        conn = open_encrypted_db(db_path, encryption_key)
    else:
        db_path.parent.mkdir(parents=True, exist_ok=True)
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
    conn.execute('PRAGMA journal_mode=WAL')
    conn.execute('PRAGMA synchronous=NORMAL')
    conn.execute('PRAGMA wal_autocheckpoint=1000')
    # Writers retry briefly instead of failing with an immediate SQLITE_BUSY
    # when another writer (full rebuild vs the drainer's projection conn)
    # holds the write lock — freshness is not silently dropped under
    # momentary contention.
    conn.execute('PRAGMA busy_timeout=5000')
    return conn


def open_db_readonly(db_path: str | Path) -> sqlite3.Connection:
    """Open an existing index for evidence-only reads without disk mutation.

    Unlike :func:`open_db`, this boundary never creates a parent/database,
    changes journal mode, sets writer pragmas, or opens a write-capable
    connection. It is intended for planning, applicability, and diagnostic
    probes that run before operator approval.
    """
    from daecore.storage.index_generations import logical_index_base, resolve_index_path
    from daecore.storage.index_key import key_for_open

    requested_path = Path(db_path)
    logical_base = logical_index_base(requested_path)
    resolved = (
        requested_path
        if requested_path != logical_base
        else resolve_index_path(logical_base)
    ).resolve(strict=False)
    wal_path = Path(f'{resolved}-wal')
    if wal_path.exists() and wal_path.stat().st_size:
        raise sqlite3.OperationalError(
            'read-only evidence probe refused an index with uncheckpointed WAL data'
        )
    encryption_key = key_for_open(
        logical_base=logical_base,
        resolved_path=resolved,
    )
    if encryption_key is not None:
        from daecore.storage.encrypted import open_encrypted_db
        conn = open_encrypted_db(
            resolved, encryption_key, mode='recovery-ro',
        )
        try:
            conn.enable_load_extension(True)
            sqlite_vec.load(conn)
            conn.enable_load_extension(False)
            conn.execute('PRAGMA busy_timeout=5000')
        except Exception:
            conn.close()
            raise
        return conn

    # Serving generations are immutable after atomic publication. SQLite's
    # immutable URI bit is required even with mode=ro: on a WAL-mode database,
    # plain read-only open may create -wal/-shm sidecars. Refusing non-empty
    # WAL above keeps legacy/live files conservative rather than ignoring
    # uncheckpointed evidence.
    uri = f'{resolved.as_uri()}?mode=ro&immutable=1'
    conn = sqlite3.connect(
        uri,
        uri=True,
        check_same_thread=False,
    )
    conn.row_factory = sqlite3.Row
    try:
        conn.enable_load_extension(True)
        sqlite_vec.load(conn)
        conn.enable_load_extension(False)
        conn.execute('PRAGMA query_only=ON')
        conn.execute('PRAGMA busy_timeout=5000')
    except Exception:
        conn.close()
        raise
    return conn


def is_database_error(exc: BaseException) -> bool:
    """Return whether *exc* is a database-driver integrity/SQL failure.

    SQLCipher is a CPython fork of sqlite whose exception hierarchy is not a
    subclass of :mod:`sqlite3`.  Storage consumers that classify corrupt data
    must therefore use this boundary instead of an ``isinstance`` check
    against only ``sqlite3.DatabaseError``.  Key availability remains wrapped
    as ``EncryptedDbUnavailable`` and deliberately does not match.
    """
    if isinstance(exc, sqlite3.DatabaseError):
        return True
    try:
        from daecore.storage.encrypted import _sqlcipher
    except ImportError:
        return False
    return bool(
        _sqlcipher is not None
        and isinstance(exc, _sqlcipher.DatabaseError)
    )


def snapshot_index_copy(
    source_path: str | Path,
    target_path: str | Path,
    *,
    encrypt_target: bool | None = None,
) -> Path:
    """Create a self-contained index snapshot with an explicit target posture.

    The default preserves the source layout. ``encrypt_target=True`` upgrades a
    plaintext source into a database keyed with the domain-separated index key;
    this is the shared primitive for migration and restore into an encrypted
    installation. Downgrading an encrypted source is intentionally unsupported.

    Plain-to-plain uses ``VACUUM INTO``. Every encrypted target uses
    ``sqlcipher_export`` and is rejected unless its header is ciphertext and
    both page-HMAC and SQLite integrity checks pass.
    """
    from daecore.storage.index_key import (
        is_plaintext_sqlite,
        key_for_open,
    )

    source = Path(source_path).resolve(strict=True)
    target = Path(target_path).resolve(strict=False)
    if source == target:
        raise ValueError('index snapshot source and target must differ')
    target.parent.mkdir(parents=True, exist_ok=True)
    for residue in (
        target,
        Path(str(target) + '-wal'),
        Path(str(target) + '-shm'),
    ):
        residue.unlink(missing_ok=True)

    key = key_for_open(logical_base=source, resolved_path=source)
    source_encrypted = key is not None
    target_encrypted = source_encrypted if encrypt_target is None else bool(encrypt_target)
    if source_encrypted and not target_encrypted:
        raise ValueError('encrypted index snapshots cannot be downgraded to plaintext')
    if not target_encrypted:
        source_uri = f'{source.as_uri()}?mode=ro'
        conn = sqlite3.connect(source_uri, uri=True)
        try:
            escaped = str(target).replace("'", "''")
            conn.execute(f"VACUUM INTO '{escaped}'")
        finally:
            conn.close()
    else:
        from daecore.storage.encrypted import (
            _ensure_driver_loaded,
            _sqlcipher,
            open_encrypted_db,
            verify_page_integrity,
        )

        if key is None:
            from daecore.storage.index_key import resolve_index_key

            key = resolve_index_key()

        if source_encrypted:
            conn = open_encrypted_db(source, key)
        else:
            _ensure_driver_loaded()
            assert _sqlcipher is not None
            conn = _sqlcipher.connect(str(source), check_same_thread=False)
            conn.row_factory = _sqlcipher.Row
        conn.enable_load_extension(True)
        sqlite_vec.load(conn)
        conn.enable_load_extension(False)
        attached = False
        try:
            escaped = str(target).replace("'", "''")
            conn.execute(
                f"ATTACH DATABASE '{escaped}' AS snapshot "
                f"KEY \"x'{key.hex()}'\""
            )
            attached = True
            conn.execute("SELECT sqlcipher_export('snapshot')").fetchone()
            conn.execute('DETACH DATABASE snapshot')
            attached = False
        finally:
            if attached:
                try:
                    conn.execute('DETACH DATABASE snapshot')
                except Exception:
                    pass
            conn.close()
        if is_plaintext_sqlite(target):
            target.unlink(missing_ok=True)
            raise RuntimeError('encrypted index snapshot unexpectedly has a plaintext header')
        verify = open_encrypted_db(target, key, mode='recovery-ro')
        try:
            if not verify_page_integrity(verify):
                raise RuntimeError('encrypted index snapshot failed cipher integrity')
            row = verify.execute('PRAGMA quick_check').fetchone()
            if not row or str(row[0]) != 'ok':
                raise RuntimeError(
                    'encrypted index snapshot failed quick_check: '
                    f'{row[0] if row else "no result"}'
                )
        finally:
            verify.close()
    return target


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
    raises this — it updates in place via `init_schema`. Readers must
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


@dataclass(frozen=True)
class DriftReport:
    """Typed result of a read-path schema check — what serves, and how loudly.

    The typed sibling of :func:`verify_schema`'s raise-or-pass contract: a
    :func:`check_version_drift` caller reads the per-lane verdicts directly and
    never re-derives them. ``dense_usable`` / ``bm25_usable`` gate the two
    retrieval lanes independently — a structural gap in one need not sink the
    other — while ``refuse`` marks an index too broken to read at all (the
    searcher must serve neither lane). ``severity`` is the doctor/exit signal
    (``ok`` → 0, ``warn`` → 0 with a degraded tag, ``fail`` → refuse); ``kind``
    names the branch for messages and per-row tests.
    """

    kind: str
    severity: str  # 'ok' | 'warn' | 'fail'
    dense_usable: bool
    bm25_usable: bool
    refuse: bool
    message: str

    @property
    def is_ok(self) -> bool:
        return self.kind == 'ok'

    @property
    def degraded(self) -> bool:
        """Serving, but not at full fidelity — a WARN the searcher tags."""
        return not self.is_ok and not self.refuse


@dataclass(frozen=True)
class IndexProfile:
    """Identity and metadata read from one immutable serving generation."""

    index_path: Path
    resolved_index_path: Path
    generation: int | None
    exists: bool
    chunk_count: int
    embedder_model: str | None
    embedder_dim: str | None
    index_config_hash: str | None
    schema_version: str | None
    indexed_at: str | None
    last_index_duration_ms: str | None
    source_counts: dict[str, int]
    # When the pointer that published this generation was installed — i.e. the
    # last atomic flip, not when the generation FILE was written. ``None`` for a
    # pre-generational layout that has never been flipped.
    pointer_created_at: float | None = None


_OK_REPORT = DriftReport('ok', 'ok', True, True, False, 'schema current')

# The chunks columns a current-schema index carries (mirrors the `init_schema`
# DDL; pinned by `test_current_chunk_columns_matches_init_schema`). The read
# path SELECTs / scopes on these, so an index missing any is a partial or older
# layout that `check_version_drift` reports as degraded (not healthy) and the
# searcher serves best-effort — a `no such column` fault is contained into an
# empty degraded result rather than crashing recall (canon C4).
CURRENT_CHUNK_COLUMNS = frozenset({
    'id', 'source', 'source_path', 'section_path', 'content', 'date', 'type',
    'title', 'metadata', 'content_type', 'content_types', 'lifecycle_state',
    'authority', 'facet_confidence', 'action_vector', 'facet_posteriors',
    'classifier_version', 'tau_version', 'memory_class', 'memory_id',
    'workspace_id', 'zone', 'valid_at', 'invalid_at', 'corpus_date',
    'created_at', 'updated_at',
})
# The minimum a retrievable row needs; absence is a hard refusal, not a degrade.
_CORE_CHUNK_COLUMNS = frozenset({'id', 'content'})


def _table_present(cur: sqlite3.Cursor, name: str) -> bool:
    return bool(cur.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (name,),
    ).fetchone())


def _schema_is_future(existing_version: str | None) -> bool:
    """True when a dotted numeric schema version is newer than this build.

    Component-wise comparison keeps multi-digit components ordered correctly
    (``13.10`` is newer than ``13.9``). ``None``, ``'pre-versioned'``, and
    other non-numeric values are old-or-unknown, never future, and fall through
    to the ordinary degrade path.
    """
    if existing_version is None:
        return False

    def _parts(value: object) -> tuple[int, ...]:
        text = str(value)
        raw_parts = text.split('.')
        if not raw_parts or any(not part.isdigit() for part in raw_parts):
            raise ValueError(text)
        parts = [int(part) for part in raw_parts]
        while len(parts) > 1 and parts[-1] == 0:
            parts.pop()
        return tuple(parts)

    try:
        return _parts(existing_version) > _parts(SCHEMA_VERSION)
    except (ValueError, TypeError):
        return False


def check_version_drift(
    conn: sqlite3.Connection,
    embed_dim: int = EMBED_DIM,
    embedder_model: str | None = None,
) -> DriftReport:
    """Classify a read path's schema state into per-lane serving verdicts.

    The non-raising, typed sibling of :func:`verify_schema`: returns a
    :class:`DriftReport` naming which lanes still serve rather than raising an
    all-or-nothing error.

    ``refuse`` and ``severity`` are independent axes. REFUSE (both lanes off,
    ``severity='fail'``) is reserved for the genuinely unreadable: a missing
    ``chunks`` table, a schema NEWER than this daecore understands, a chunks
    table missing a CORE column (``id`` / ``content``), and a compound drift
    that leaves neither lane serviceable.

    Everything else DEGRADES rather than refusing — canon C4: reconcilable
    drift never takes recall down. A stale ``schema_version`` and a partial or
    older column layout both serve best-effort at ``severity='warn'`` (the
    doctor's "needs reconcile"). A column the reader needs but the layout lacks
    raises ``OperationalError`` at query time, which the SEARCHER contains into
    an empty degraded result — it does not crash and it does not refuse. The
    structural lane predicates (vec/FTS presence, dim, model) are computed once
    and the two lane flags derive from the COMPLETE set, so a compound drift
    can never advertise a lane it cannot serve.
    """
    cur = conn.cursor()
    if not _table_present(cur, 'chunks'):
        return DriftReport(
            'missing-chunks', 'fail', False, False, True,
            'Index has no chunks table. Run `daecore refresh` to build the index.',
        )

    existing_version = get_meta(conn, 'schema_version')
    if _schema_is_future(existing_version):
        return DriftReport(
            'schema-future', 'fail', False, False, True,
            f'Index schema_version {existing_version} is newer than this daecore '
            f'understands (v{SCHEMA_VERSION}); refusing to read it. Run `daecore update`, '
            f'or rebuild with `daecore refresh`.',
        )

    # Every structural predicate is computed once, up front, with no early
    # returns between them — the two lane flags below are derived from the
    # COMPLETE set, never from just whichever condition happens to be
    # checked first.
    column_names = {row[1] for row in cur.execute('PRAGMA table_info(chunks)')}
    legacy_cols = sorted(column_names & {'content_hash', 'context', 'context_status'})
    has_vec = _table_present(cur, 'vec_chunks')
    has_fts = _table_present(cur, 'chunks_fts')
    schema_stale = existing_version != str(SCHEMA_VERSION)

    dim_ok = True
    dim_message = None
    stored_dim_str = get_meta(conn, 'embedder_dim')
    if stored_dim_str is not None:
        try:
            stored_dim = int(stored_dim_str)
        except ValueError:
            dim_ok = False
            dim_message = (
                f'Index meta `embedder_dim` is {stored_dim_str!r}, expected an '
                f'integer; dense suppressed, serving BM25-only. Run `daecore '
                f'refresh` to rebuild.'
            )
        else:
            if stored_dim != embed_dim:
                dim_ok = False
                dim_message = (
                    f'Index was built with embedder_dim={stored_dim} but the configured '
                    f'embedder produces dim={embed_dim}; the vec_chunks rows are the wrong '
                    f'shape, dense suppressed, serving BM25-only. Run `daecore refresh` to '
                    f'rebuild.'
                )

    model_ok = True
    model_message = None
    if embedder_model is not None:
        stored_model = get_meta(conn, 'embedder_model')
        if (
            stored_model is not None
            and stored_model != embedder_model
            and not envconf.get('DAECORE_ALLOW_EMBEDDER_MISMATCH')
        ):
            model_ok = False
            model_message = (
                f'Index was built with embedder_model={stored_model!r} but the active '
                f'embedder is {embedder_model!r}; dense would return garbage, so it is '
                f'suppressed and BM25 serves. Run `daecore refresh` to rebuild under the '
                f'active model, or set `DAECORE_ALLOW_EMBEDDER_MISMATCH=1` to bypass.'
            )

    dense_usable = has_vec and not legacy_cols and dim_ok and model_ok
    bm25_usable = has_fts

    # Reader column contract. The searcher SELECTs and scopes on a fixed set of
    # `chunks` columns; a partial, interrupted, or older-layout index missing
    # one would raise `OperationalError: no such column` at query time. The
    # searcher CONTAINS that into an empty degraded result (canon C4 — drift
    # never takes recall down), but the classifier still reports the shortfall
    # so the doctor names the fix rather than reading healthy.
    missing_columns = sorted(CURRENT_CHUNK_COLUMNS - column_names)
    core_missing = sorted(_CORE_CHUNK_COLUMNS - column_names)
    if core_missing:
        return DriftReport(
            'unusable', 'fail', False, False, True,
            f'Index chunks table is missing core column(s) {core_missing}; '
            f'nothing is retrievable. Run `daecore refresh` to rebuild.',
        )

    if not dense_usable and not bm25_usable:
        reasons = []
        if legacy_cols:
            reasons.append(f'legacy columns {legacy_cols}')
        if not has_vec:
            reasons.append('no vec_chunks table')
        if not has_fts:
            reasons.append('no chunks_fts table')
        if not dim_ok:
            reasons.append('embedder_dim mismatch')
        if not model_ok:
            reasons.append('embedder_model mismatch')
        return DriftReport(
            'unusable', 'fail', False, False, True,
            f'Index is present but neither retrieval lane is serviceable '
            f'({"; ".join(reasons)}). Run `daecore refresh` to rebuild.',
        )

    if (not schema_stale and not missing_columns and not legacy_cols
            and has_vec and has_fts and dim_ok and model_ok):
        return _OK_REPORT

    # Degraded: at least one lane still serves. Canon C4 — reconcilable drift
    # DEGRADES (both lanes best-effort, tagged), it does NOT refuse: a
    # missing-column fault the reader hits at query time is contained into an
    # empty degraded result there, not a hard failure here. This priority order
    # picks the reported `kind` / message; the lane flags are ALWAYS the derived
    # `dense_usable` / `bm25_usable` from above.
    if schema_stale:
        detail = ('both lanes degraded' if dense_usable and bm25_usable
                  else 'dense-only' if dense_usable else 'lexical-only')
        return DriftReport(
            'schema-version', 'warn', dense_usable, bm25_usable, False,
            f'Index schema_version is {existing_version or "pre-versioned"} but this '
            f'daecore expects v{SCHEMA_VERSION}; serving {detail} (a column the reader '
            f'needs but the old layout lacks degrades to empty). Run `daecore refresh` '
            f'to rebuild.',
        )
    if missing_columns:
        return DriftReport(
            'partial-schema', 'warn', dense_usable, bm25_usable, False,
            f'Index chunks table is missing column(s) {missing_columns} the reader '
            f'needs (a partial or interrupted migration); affected queries degrade to '
            f'empty results. Run `daecore refresh` to rebuild.',
        )
    if legacy_cols:
        return DriftReport(
            'legacy-columns', 'warn', dense_usable, bm25_usable, False,
            f'Index has legacy columns {legacy_cols} from an older schema; serving '
            f'lexical-only. Run `daecore refresh` to rebuild.',
        )
    if not has_vec:
        return DriftReport(
            'missing-vec', 'warn', dense_usable, bm25_usable, False,
            'Index has chunks but no vec_chunks table; serving BM25-only. Run '
            '`daecore refresh` to rebuild.',
        )
    if not has_fts:
        return DriftReport(
            'missing-fts', 'warn', dense_usable, bm25_usable, False,
            'Index has chunks but no chunks_fts (FTS5) table; serving dense-only. '
            'Run `daecore refresh` to rebuild.',
        )
    if not dim_ok:
        return DriftReport('embedder-dim', 'warn', dense_usable, bm25_usable, False, dim_message)
    return DriftReport('embedder-model', 'warn', dense_usable, bm25_usable, False, model_message)



def _vec_chunks_ddl(embed_dim: int) -> str:
    """The `vec_chunks` CREATE statement at a given dim — single source of
    truth so `init_schema` and `recreate_vec_chunks` can't drift. vec0 needs
    an explicit dim; cosine metric so distance == 1 - cos_sim."""
    return (
        f"CREATE VIRTUAL TABLE IF NOT EXISTS vec_chunks USING vec0("
        f"embedding float[{embed_dim}] distance_metric=cosine)"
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
            f"daecore: schema update -- {reason}; dropping legacy tables "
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
        -- Facet-routing columns (nullable; NULL on unclassified chunks).
        -- content_types is the routing authority: a JSON array of the core
        -- facet stamps (sorted; subset of trap/decision/constraint/mechanism/
        -- procedure plus observation). content_type stays as the derived
        -- singular primary
        -- (fixed precedence) for the per-single-type consumers
        -- (action_vector, salience). authority + lifecycle_state feed
        -- composite ranking; facet_confidence records the classifier margin.
        content_type    TEXT,
        content_types   TEXT,
        lifecycle_state TEXT,
        authority       TEXT,
        facet_confidence REAL,
        action_vector   TEXT,
        -- Classifier provenance. facet_posteriors stores the FULL per-facet
        -- probability map as JSON (all facets, thresholded or not) so
        -- re-thresholding is a metadata operation, never a re-classify.
        -- classifier_version + tau_version pin which artifact and which
        -- threshold table produced the stamp. All three are NULL when the
        -- stamp came from a deterministic seed (frontmatter/override).
        facet_posteriors TEXT,
        classifier_version TEXT,
        tau_version     TEXT,
        -- Memory-class governance axis: 'corpus' rows are projections of
        -- physical docs; 'written'/'imported'/'derived' rows are projections
        -- of memory records (memory_id back-references the record). All
        -- classes share this one retrieval surface.
        memory_class    TEXT NOT NULL DEFAULT 'corpus',
        memory_id       TEXT,
        -- Workspace provenance: which absorbed workspace this row belongs to
        -- (ws-<base32>, derived from the workspace's git remote / first commit
        -- / path). NULL on single-repo indexes and legacy rows. The global
        -- ~/.daecore index stamps every row. Corpus rows may be filtered by
        -- workspace_id; generated/imported memory remains installation-global
        -- and uses workspace_id only for attribution/audit.
        workspace_id    TEXT,
        -- Spatial + bi-temporal coordinates (nullable). zone is the derived
        -- workspace area; valid_at/invalid_at bound when the content was
        -- true, enabling as-of filtering.
        zone            TEXT,
        valid_at        TEXT,
        invalid_at      TEXT,
        -- Per-document temporal stamp (ISO-8601 date or NULL), resolved at
        -- ingest from frontmatter > in-body marker > git commit date. Orders
        -- corpus hits in recall_timeline. NOT part of index_signature: a
        -- git-derived date can legitimately change across rebuilds.
        corpus_date     TEXT,
        created_at      INTEGER NOT NULL,
        updated_at      INTEGER NOT NULL
    );

    CREATE INDEX IF NOT EXISTS idx_chunks_memory_id ON chunks(memory_id)
        WHERE memory_id IS NOT NULL;

    CREATE INDEX IF NOT EXISTS idx_chunks_source ON chunks(source);

    CREATE INDEX IF NOT EXISTS idx_chunks_workspace_id ON chunks(workspace_id)
        WHERE workspace_id IS NOT NULL;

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
    set_meta(conn, 'schema_version', str(SCHEMA_VERSION))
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


def stage_chunk(
    conn: sqlite3.Connection,
    *,
    chunk: dict,
    now_epoch: int,
    full_rebuild: bool = True,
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
    import json as _json

    cid = chunk_id(
        chunk['content'], chunk.get('source_path', ''), chunk.get('section_path'),
        workspace_id=chunk.get('workspace_id'),
    )
    metadata_json = _json.dumps(chunk['metadata']) if chunk.get('metadata') else None

    cur = conn.cursor()
    cur.execute(
        """
        INSERT INTO chunks (
            id, source, source_path, section_path,
            content, date, type, title, metadata,
            content_type, content_types, lifecycle_state, authority,
            facet_confidence, action_vector,
            facet_posteriors, classifier_version, tau_version,
            memory_class, memory_id, workspace_id, zone, valid_at, invalid_at,
            corpus_date, created_at, updated_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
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
            content_types=excluded.content_types,
            lifecycle_state=excluded.lifecycle_state,
            authority=excluded.authority,
            facet_confidence=excluded.facet_confidence,
            action_vector=excluded.action_vector,
            facet_posteriors=excluded.facet_posteriors,
            classifier_version=excluded.classifier_version,
            tau_version=excluded.tau_version,
            memory_class=excluded.memory_class,
            memory_id=excluded.memory_id,
            workspace_id=excluded.workspace_id,
            zone=excluded.zone,
            valid_at=excluded.valid_at,
            invalid_at=excluded.invalid_at,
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
            encode_content_types(chunk.get('content_types')),
            chunk.get('lifecycle_state'),
            chunk.get('authority'),
            chunk.get('facet_confidence'),
            chunk.get('action_vector'),
            encode_posteriors(chunk.get('facet_posteriors')),
            chunk.get('classifier_version'),
            chunk.get('tau_version'),
            chunk.get('memory_class') or 'corpus',
            chunk.get('memory_id'),
            chunk.get('workspace_id'),
            chunk.get('zone'),
            chunk.get('valid_at'),
            chunk.get('invalid_at'),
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


def update_chunk_facets(
    conn: sqlite3.Connection,
    chunk_id_val: str,
    *,
    content_type: str | None,
    content_types: list[str] | None,
    lifecycle_state: str | None,
    authority: str | None,
    facet_confidence: float | None,
    action_vector: str | None,
    corpus_date: str | None,
    facet_posteriors: dict[str, float] | None = None,
    classifier_version: str | None = None,
    tau_version: str | None = None,
    zone: str | None = None,
    now_epoch: int,
) -> None:
    """Re-stamp the facet + corpus_date columns of an already-indexed chunk.

    Touches neither `chunks_fts` nor `vec_chunks`: the chunk's content and
    embedding are unchanged (a frontmatter-only edit changes no chunk id), so
    only the derived metadata columns move. This lets the delta path propagate
    a frontmatter transition (e.g. a new `date:` or `authority:`) onto rows
    that were not re-inserted, without re-embedding them.
    """
    conn.execute(
        """
        UPDATE chunks SET
            content_type = ?,
            content_types = ?,
            lifecycle_state = ?,
            authority = ?,
            facet_confidence = ?,
            action_vector = ?,
            corpus_date = ?,
            facet_posteriors = ?,
            classifier_version = ?,
            tau_version = ?,
            zone = ?,
            updated_at = ?
        WHERE id = ?
        """,
        (
            content_type,
            encode_content_types(content_types),
            lifecycle_state,
            authority,
            facet_confidence,
            action_vector,
            corpus_date,
            encode_posteriors(facet_posteriors),
            classifier_version,
            tau_version,
            zone,
            now_epoch,
            chunk_id_val,
        ),
    )


def upsert_memory_chunk(
    conn: sqlite3.Connection,
    *,
    chunk: dict,
    embedding,
    now_epoch: int,
) -> int:
    """Insert or replace ONE memory-record row in the hybrid index.

    Unlike `insert_chunk` (full-rebuild only), this is the incremental path:
    the row id is `memory_chunk_id(memory_id)` — stable across content edits —
    and the stale FTS/vec rows are explicitly removed before re-insert, per
    the external-content FTS5 contract (the delete command must be fed the
    OLD row values or the FTS index silently corrupts).

    `chunk` keys: memory_id (required), content (required), source,
    source_path, content_type, content_types, lifecycle_state, authority,
    facet_confidence, action_vector, facet_posteriors, classifier_version,
    tau_version, memory_class, zone, valid_at, invalid_at, corpus_date,
    metadata (dict, optional). Returns the chunks.rowid.
    """
    memory_id = chunk['memory_id']
    cid = memory_chunk_id(memory_id)
    metadata_json = json.dumps(chunk['metadata']) if chunk.get('metadata') else None

    cur = conn.cursor()
    old = cur.execute(
        'SELECT rowid, content, section_path FROM chunks WHERE id = ?', (cid,)
    ).fetchone()
    if old is not None:
        old_rowid, old_content, old_section = old[0], old[1], old[2]
        cur.execute(
            "INSERT INTO chunks_fts(chunks_fts, rowid, content, section_path) "
            "VALUES('delete', ?, ?, ?)",
            (old_rowid, old_content, old_section),
        )
        cur.execute('DELETE FROM vec_chunks WHERE rowid = ?', (old_rowid,))
        cur.execute(
            """
            UPDATE chunks SET
                source = ?, source_path = ?, section_path = ?, content = ?,
                date = ?, type = ?, title = ?, metadata = ?,
                content_type = ?, content_types = ?, lifecycle_state = ?,
                authority = ?, facet_confidence = ?, action_vector = ?,
                facet_posteriors = ?, classifier_version = ?, tau_version = ?,
                memory_class = ?, memory_id = ?, workspace_id = ?, zone = ?,
                valid_at = ?, invalid_at = ?, corpus_date = ?, updated_at = ?
            WHERE id = ?
            """,
            (
                chunk.get('source') or 'memory',
                chunk.get('source_path') or f'memory://{memory_id}',
                chunk.get('section_path'),
                chunk['content'],
                chunk.get('date'),
                chunk.get('type'),
                chunk.get('title'),
                metadata_json,
                chunk.get('content_type'),
                encode_content_types(chunk.get('content_types')),
                chunk.get('lifecycle_state'),
                chunk.get('authority'),
                chunk.get('facet_confidence'),
                chunk.get('action_vector'),
                encode_posteriors(chunk.get('facet_posteriors')),
                chunk.get('classifier_version'),
                chunk.get('tau_version'),
                chunk.get('memory_class') or 'written',
                memory_id,
                chunk.get('workspace_id'),
                chunk.get('zone'),
                chunk.get('valid_at'),
                chunk.get('invalid_at'),
                chunk.get('corpus_date'),
                now_epoch,
                cid,
            ),
        )
        rowid = old_rowid
    else:
        cur.execute(
            """
            INSERT INTO chunks (
                id, source, source_path, section_path, content,
                date, type, title, metadata,
                content_type, content_types, lifecycle_state, authority,
                facet_confidence, action_vector,
                facet_posteriors, classifier_version, tau_version,
                memory_class, memory_id, workspace_id, zone, valid_at, invalid_at,
                corpus_date, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                cid,
                chunk.get('source') or 'memory',
                chunk.get('source_path') or f'memory://{memory_id}',
                chunk.get('section_path'),
                chunk['content'],
                chunk.get('date'),
                chunk.get('type'),
                chunk.get('title'),
                metadata_json,
                chunk.get('content_type'),
                encode_content_types(chunk.get('content_types')),
                chunk.get('lifecycle_state'),
                chunk.get('authority'),
                chunk.get('facet_confidence'),
                chunk.get('action_vector'),
                encode_posteriors(chunk.get('facet_posteriors')),
                chunk.get('classifier_version'),
                chunk.get('tau_version'),
                chunk.get('memory_class') or 'written',
                memory_id,
                chunk.get('workspace_id'),
                chunk.get('zone'),
                chunk.get('valid_at'),
                chunk.get('invalid_at'),
                chunk.get('corpus_date'),
                now_epoch,
                now_epoch,
            ),
        )
        rowid = cur.execute(
            'SELECT rowid FROM chunks WHERE id = ?', (cid,)
        ).fetchone()[0]

    cur.execute(
        'INSERT INTO chunks_fts(rowid, content, section_path) VALUES (?, ?, ?)',
        (rowid, chunk['content'], chunk.get('section_path')),
    )
    cur.execute(
        'INSERT INTO vec_chunks(rowid, embedding) VALUES (?, ?)',
        (rowid, pack_float32(embedding)),
    )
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


def read_index_profile(
    index_path: str | Path,
    *,
    snapshot=None,
) -> IndexProfile:
    """Read index identity and common metadata from one stable generation.

    The function is strict once a database exists: open or metadata failures
    propagate so each operator surface can apply its own error policy without
    silently presenting a partial profile as healthy.
    """
    from daecore.storage.index_generations import (
        capture_generation_snapshot,
    )

    base = Path(index_path)
    bound = snapshot or capture_generation_snapshot(base)
    resolved = Path(bound.path)
    pointer_created_at = bound.pointer_created_at
    if not resolved.exists():
        return IndexProfile(
            index_path=base,
            resolved_index_path=resolved,
            generation=bound.generation,
            exists=False,
            chunk_count=0,
            embedder_model=None,
            embedder_dim=None,
            index_config_hash=None,
            schema_version=None,
            indexed_at=None,
            last_index_duration_ms=None,
            source_counts={},
            pointer_created_at=pointer_created_at,
        )
    # The active generation can receive committed projection writes after
    # publication. Read it through SQLite's WAL-aware path, then prohibit SQL
    # mutation on this connection. The stricter evidence-only opener remains
    # reserved for settled snapshots that must not touch the filesystem.
    conn = open_db(resolved)
    conn.execute('PRAGMA query_only=ON')
    try:
        return IndexProfile(
            index_path=base,
            resolved_index_path=resolved,
            generation=bound.generation,
            exists=True,
            chunk_count=get_chunk_count(conn),
            embedder_model=get_meta(conn, 'embedder_model'),
            embedder_dim=get_meta(conn, 'embedder_dim'),
            index_config_hash=get_meta(conn, 'config_hash'),
            schema_version=get_meta(conn, 'schema_version'),
            indexed_at=get_meta(conn, 'indexed_at'),
            last_index_duration_ms=get_meta(conn, 'last_index_duration_ms'),
            source_counts=get_chunk_counts_by_source(conn),
            pointer_created_at=pointer_created_at,
        )
    finally:
        conn.close()


def set_meta(conn: sqlite3.Connection, key: str, value: str) -> None:
    _ensure_meta_table(conn)
    conn.execute(
        'INSERT INTO daecore_meta(key, value) VALUES (?, ?) '
        'ON CONFLICT(key) DO UPDATE SET value = excluded.value',
        (key, value),
    )
