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
  daecore_meta          — k/v config (embedder model id, dim, indexed_at, chunking,
                        schema_version)

Embedding dim is governed by `EMBED_DIM` below. `vec_chunks` is recreated at
the chosen dim each time `init_schema()` runs.

Stable chunk id:
  id = sha256(content + '\\x1f' + source_path + '\\x1f' + (section_path or ''))[:32]

Stability matters: cache reuse keys on this id across re-index runs.
Same text + same provenance == same id.

Schema version is bumped whenever the table layout changes. ``init_schema``
creates only the current shape and refuses any populated non-current layout.
Milestone-specific conversion code is not part of the steady-state runtime.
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
from dataclasses import dataclass
from pathlib import Path

import sqlite_vec

from daecore import envconf
from daecore.storage.schema import (
    CHUNK_COLUMNS,
    PROJECTION_IDENTITY_SCHEMA,
    SCHEMA_VERSION,
    chunks_ddl,
)

CURRENT_CHUNK_COLUMNS = frozenset(CHUNK_COLUMNS)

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

    ``encryption_key`` is an explicit 32-byte test/recovery override. When
    omitted, the installation-global index key is resolved. Plaintext index
    artifacts are refused.

    sqlite-vec loads against the SQLCipher driver's SQLite-compatible surface.

    Generational resolution: when a ``<db_path>.pointer.json`` sibling exists
    (see :mod:`daecore.storage.index_generations`), the connection opens the
    generation file the pointer names instead of ``db_path`` itself. This is
    what lets every consumer keep passing the logical ``config.index_path``
    while builds install side-by-side generations; explicit temp/generation
    paths and direct isolated databases pass through untouched.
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
    from daecore.storage.encrypted import open_encrypted_db

    conn = open_encrypted_db(db_path, encryption_key)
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


def open_db_readonly(
    db_path: str | Path,
    *,
    encryption_key: bytes | None = None,
    allow_wal: bool = False,
) -> sqlite3.Connection:
    """Open an existing index for evidence-only reads without disk mutation.

    Unlike :func:`open_db`, this boundary never creates a parent/database,
    changes journal mode, sets writer pragmas, or opens a write-capable
    connection. It is intended for planning, applicability, and diagnostic
    probes that run before operator approval. By default it refuses a
    non-empty WAL so forensic evidence cannot silently depend on unsettled
    sidecars. ``allow_wal=True`` is for live operational telemetry that must
    read SQLite's committed WAL snapshot; the connection remains URI
    read-only and ``query_only``.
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
    if not allow_wal and wal_path.exists() and wal_path.stat().st_size:
        raise sqlite3.OperationalError(
            'read-only evidence probe refused an index with uncheckpointed WAL data'
        )
    if encryption_key is None:
        encryption_key = key_for_open(
            logical_base=logical_base,
            resolved_path=resolved,
        )
    from daecore.storage.encrypted import open_encrypted_db

    conn = open_encrypted_db(resolved, encryption_key, mode='recovery-ro')
    try:
        conn.enable_load_extension(True)
        sqlite_vec.load(conn)
        conn.enable_load_extension(False)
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
) -> Path:
    """Create and verify a self-contained encrypted index snapshot."""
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
    from daecore.storage.encrypted import open_encrypted_db, verify_page_integrity

    conn = open_encrypted_db(source, key)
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


class SchemaMismatchError(RuntimeError):
    """Raised on a read path when on-disk schema doesn't match running code.

    Tells the caller to run `daecore refresh`. Readers call
    :func:`verify_schema`; ordinary initialization also refuses a populated
    non-current layout instead of rewriting it in place.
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


def _chunk_column_diff(cur: sqlite3.Cursor) -> tuple[list[str], list[str]]:
    actual = {row[1] for row in cur.execute('PRAGMA table_info(chunks)')}
    return (
        sorted(CURRENT_CHUNK_COLUMNS - actual),
        sorted(actual - CURRENT_CHUNK_COLUMNS),
    )


def verify_schema(
    conn: sqlite3.Connection,
    embed_dim: int = EMBED_DIM,
    embedder_model: str | None = None,
) -> None:
    """Read-only schema check for `searcher` / `server` paths.

    Raises `SchemaMismatchError` on missing tables, version drift, column
    drift, or embedder-dim drift. Never mutates the database. The error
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

    missing_columns, unexpected_columns = _chunk_column_diff(cur)
    if missing_columns or unexpected_columns:
        raise SchemaMismatchError(
            'Index chunks columns do not match the current schema '
            f'(missing={missing_columns}, unexpected={unexpected_columns}). '
            'Run `daecore refresh` to rebuild.'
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
    # last atomic flip, not when the generation FILE was written. ``None`` for
    # an unactivated base database that has never been published as a generation.
    pointer_created_at: float | None = None


_OK_REPORT = DriftReport('ok', 'ok', True, True, False, 'schema current')

def _table_present(cur: sqlite3.Cursor, name: str) -> bool:
    return bool(cur.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (name,),
    ).fetchone())


def check_version_drift(
    conn: sqlite3.Connection,
    embed_dim: int = EMBED_DIM,
    embedder_model: str | None = None,
) -> DriftReport:
    """Classify a read path's schema state into per-lane serving verdicts.

    The non-raising, typed sibling of :func:`verify_schema`: returns a
    :class:`DriftReport` naming which lanes still serve rather than raising an
    all-or-nothing error.

    Persistent schema identity is opaque and exact: any token mismatch, missing
    current column, or retired column refuses both lanes. Reconciliation builds
    a fresh immutable generation; the steady-state reader never guesses that an
    older or newer layout is compatible.

    Current-layout lane faults (missing vec/FTS, embedder dimension, or model)
    may still degrade to the lane that remains serviceable. The structural lane
    predicates are computed once so compound drift never advertises a lane it
    cannot serve.
    """
    cur = conn.cursor()
    if not _table_present(cur, 'chunks'):
        return DriftReport(
            'missing-chunks', 'fail', False, False, True,
            'Index has no chunks table. Run `daecore refresh` to build the index.',
        )

    existing_version = get_meta(conn, 'schema_version')
    if existing_version != str(SCHEMA_VERSION):
        return DriftReport(
            'schema-version', 'fail', False, False, True,
            f'Index schema_version is {existing_version or "missing"} but this '
            f'daecore requires {SCHEMA_VERSION}; refusing the non-current layout. '
            'Run `daecore refresh` to build a current generation.',
        )

    # Every structural predicate is computed once, up front, with no early
    # returns between them — the two lane flags below are derived from the
    # COMPLETE set, never from just whichever condition happens to be
    # checked first.
    missing_columns, unexpected_columns = _chunk_column_diff(cur)
    if missing_columns or unexpected_columns:
        return DriftReport(
            'schema-columns', 'fail', False, False, True,
            'Index chunks columns do not match the current schema '
            f'(missing={missing_columns}, unexpected={unexpected_columns}); '
            'refusing the non-current layout. Run `daecore refresh` to rebuild.',
        )
    has_vec = _table_present(cur, 'vec_chunks')
    has_fts = _table_present(cur, 'chunks_fts')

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

    dense_usable = has_vec and dim_ok and model_ok
    bm25_usable = has_fts

    if not dense_usable and not bm25_usable:
        reasons = []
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

    if has_vec and has_fts and dim_ok and model_ok:
        return _OK_REPORT

    # Current-schema lane degradation: the payload layout is known and exact,
    # but one retrieval implementation is unavailable or incompatible.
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
        column_names = {row[1] for row in cur.execute('PRAGMA table_info(chunks)')}
    needs_rebuild = chunks_exists and (
        existing_version != str(SCHEMA_VERSION)
        or column_names != set(CHUNK_COLUMNS)
    )
    if needs_rebuild:
        raise SchemaMismatchError(
            "the index schema does not match this runtime; ordinary "
            "initialization cannot rewrite it. Rebuild it with a cold "
            "`daecore refresh --all` so a fresh generation replaces it."
        )

    cur.execute(chunks_ddl())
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
    set_meta(conn, 'graph_projection', 'disabled')
    set_meta(conn, 'projection_identity_schema', PROJECTION_IDENTITY_SCHEMA)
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


def _chunk_row_values(chunk: dict, *, chunk_id_value: str, now_epoch: int) -> tuple:
    """Serialize one fully projected chunk in the canonical column order."""

    row = dict(chunk)
    row["id"] = chunk_id_value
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
        "source",
        "content",
        "content_type",
        "origin",
        "observed_at",
        "served_from",
        "provisional",
    }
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
) -> int:
    """Upsert the primary row only; callers own FTS/vector sidecars."""

    columns = ", ".join(CHUNK_COLUMNS)
    placeholders = ", ".join("?" for _ in CHUNK_COLUMNS)
    updated_columns = tuple(
        column for column in CHUNK_COLUMNS if column not in {"id", "created_at"}
    )
    assignments = ", ".join(
        f"{column}=excluded.{column}" for column in updated_columns
    )
    conn.execute(
        f"INSERT INTO chunks ({columns}) VALUES ({placeholders}) "
        f"ON CONFLICT(id) DO UPDATE SET {assignments}",
        _chunk_row_values(
            chunk,
            chunk_id_value=chunk_id_value,
            now_epoch=now_epoch,
        ),
    )
    row = conn.execute(
        "SELECT rowid FROM chunks WHERE id = ?",
        (chunk_id_value,),
    ).fetchone()
    if row is None:
        raise RuntimeError("chunk upsert did not produce a primary row")
    return int(row[0])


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
    cid = chunk_id(
        chunk['content'], chunk.get('source_path', ''), chunk.get('section_path'),
        workspace_id=chunk.get('workspace_id'),
    )
    cur = conn.cursor()
    rowid = _upsert_chunk_row(
        conn,
        chunk=chunk,
        chunk_id_value=cid,
        now_epoch=now_epoch,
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
) -> None:
    """Update only classifier-owned metadata without touching identities."""

    changed = conn.execute(
        """
        UPDATE chunks SET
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
        raise KeyError(f"cannot restamp missing corpus chunk {chunk_id_val!r}")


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
