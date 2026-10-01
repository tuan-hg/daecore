"""Schema verification, drift classification, and index metadata reads.

Read-path guards (:func:`verify_schema`, :func:`check_version_drift`) that
keep serving failures legible, the ``daecore_meta`` key/value accessors, and
the :class:`IndexProfile` reader that reports one immutable generation's
identity.
"""
import sqlite3
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from daecore.storage.index.model_policy import EMBED_DIM
from daecore.storage.index.schema import CHUNK_COLUMNS, CHUNK_DIGEST_COLUMNS, SCHEMA_VERSION

CURRENT_CHUNK_COLUMNS = frozenset((*CHUNK_COLUMNS, *CHUNK_DIGEST_COLUMNS))
PARENT_GEOMETRY_COLUMNS = frozenset({
    "geometry_version",
    "parent_id",
    "parent_qrel_target_id_bytes",
    "parent_content_hash_bytes",
    "passage_ordinal",
    "passage_count",
})


def _count_rows(conn: sqlite3.Connection, table: str) -> int:
    row = conn.execute(f'SELECT COUNT(*) AS n FROM {table}').fetchone()
    return int(row['n']) if row else 0


def _ensure_meta_table(conn: sqlite3.Connection) -> None:
    conn.execute(
        'CREATE TABLE IF NOT EXISTS daecore_meta (key TEXT PRIMARY KEY, value TEXT)'
    )


class SchemaMismatchError(RuntimeError):
    """Raised on a read path when on-disk schema doesn't match running code.

    Tells the caller to run `daecore refresh`. Readers call
    :func:`verify_schema`; ordinary initialization also refuses a populated
    non-current layout instead of rewriting it in place.
    """


class PassageGeometryMismatchError(SchemaMismatchError):
    """The serving index and active passage geometry cannot be mixed safely.

    Live per-file updates cannot repair this whole-index contract change.  The
    distinct type lets the watcher pause once and request an authoritative full
    refresh without mistaking unrelated schema defects for geometry drift.
    """


class EmbeddingCompatibilityMismatchError(SchemaMismatchError):
    """The serving index and the active embedding realization cannot be mixed.

    The stored vectors record the compatibility contract they were embedded
    under; the active profile's realization is not approved by it (or the
    contract changed). Live per-file updates cannot repair this whole-index
    condition — the distinct type lets the watcher pause once and request an
    authoritative full refresh, exactly like a geometry contract change.
    """


class EmbedderMismatchError(RuntimeError):
    """Raised when query embedder differs from the embedder that built the index.

    Different embedders produce vectors in incompatible latent spaces, so
    dense retrieval silently returns garbage when the active model and the
    indexed model disagree. Both BGE-base and most LoRA fine-tunes produce
    768-d vectors, so the dim check in `verify_schema` does not catch this
    — surfacing the model-id mismatch is the only legible signal.

    Recovery: rebuild the index under the release embedder (`daecore refresh`).
    """


def chunk_column_diff(
    cur: sqlite3.Cursor,
    table: str = 'chunks',
) -> tuple[list[str], list[str]]:
    """Required columns absent or in the wrong storage mode, and extra names."""
    if table not in {"chunks", "chunk_parents"}:
        raise ValueError(f"unsupported chunk table: {table!r}")
    # Generated hex identities are part of the read contract too.
    actual = {row[1]: row[6] for row in cur.execute(f"PRAGMA table_xinfo({table})")}
    return (
        sorted(name for name in CURRENT_CHUNK_COLUMNS
               if actual.get(name) != (2 if name in CHUNK_DIGEST_COLUMNS else 0)),
        sorted(actual.keys() - CURRENT_CHUNK_COLUMNS),
    )


def _geometry_contract_faults(conn: sqlite3.Connection) -> list[str]:
    """Return malformed or non-current persistent passage-geometry markers."""

    # Lazy import avoids making the storage package initialize the chunking
    # package while storage itself is still loading.
    from daecore.chunking.contract import (
        CHUNKING_CONTRACT_VERSION,
        GEOMETRY_VERSION,
    )

    expected = {
        "chunking_contract_version": str(CHUNKING_CONTRACT_VERSION),
        "geometry_version": GEOMETRY_VERSION,
    }
    faults = [
        f"{key}={get_meta(conn, key)!r} (expected {value!r})"
        for key, value in expected.items()
        if get_meta(conn, key) != value
    ]
    counter_sha = get_meta(conn, "passage_counter_sha256")
    if (
        counter_sha is None
        or len(counter_sha) != 64
        or any(char not in "0123456789abcdef" for char in counter_sha)
    ):
        faults.append(f"passage_counter_sha256={counter_sha!r} (expected SHA-256)")
    total_tokens = get_meta(conn, "passage_total_tokens")
    try:
        valid_total = int(total_tokens or "") > 0
    except ValueError:
        valid_total = False
    if not valid_total:
        faults.append(f"passage_total_tokens={total_tokens!r} (expected positive integer)")
    return faults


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
    and search would compare incompatible vectors or return garbage
    similarities — surfacing the mismatch here keeps the failure mode
    legible.
    """
    cur = conn.cursor()
    chunks_exists = bool(cur.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='chunks'"
    ).fetchone())
    if not chunks_exists:
        raise SchemaMismatchError(
            'Index has no chunks table. Run `daecore refresh --all` to build the index.'
        )

    existing_version = get_meta(conn, 'schema_version')
    if existing_version != str(SCHEMA_VERSION):
        raise SchemaMismatchError(
            f'Index schema_version is {existing_version or "pre-versioned"} but '
            f'this daecore expects v{SCHEMA_VERSION}. Run `daecore refresh --all` to rebuild.'
        )

    missing_columns, unexpected_columns = chunk_column_diff(cur)
    if missing_columns or unexpected_columns:
        raise SchemaMismatchError(
            'Index chunks columns do not match the current schema '
            f'(missing={missing_columns}, unexpected={unexpected_columns}). '
            'Run `daecore refresh --all` to rebuild.'
        )

    parents_exists = bool(
        cur.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='chunk_parents'"
        ).fetchone()
    )
    if not parents_exists:
        raise SchemaMismatchError(
            "Index has no chunk_parents table. Run `daecore refresh --all` to rebuild."
        )
    missing_parent_columns, unexpected_parent_columns = chunk_column_diff(cur, "chunk_parents")
    if missing_parent_columns or unexpected_parent_columns:
        raise SchemaMismatchError(
            "Index chunk_parents columns do not match the current schema "
            f"(missing={missing_parent_columns}, "
            f"unexpected={unexpected_parent_columns}). "
            "Run `daecore refresh --all` to rebuild."
        )

    vec_exists = bool(
        cur.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='vec_chunks'"
        ).fetchone()
    )
    if not vec_exists:
        raise SchemaMismatchError(
            'Index has chunks but no vec_chunks table. Run `daecore refresh --all` to rebuild.'
        )

    from daecore.storage.index.document_state import document_schema_faults
    from daecore.storage.index.payloads import retention_schema_faults
    from daecore.storage.index.search_atoms import search_schema_faults

    search_faults = (
        search_schema_faults(conn)
        + retention_schema_faults(conn)
        + document_schema_faults(conn)
    )
    if search_faults:
        raise SchemaMismatchError(
            f'Index shared-text layout is incomplete ({", ".join(search_faults)}). '
            'Run `daecore refresh --all` to rebuild.'
        )

    stored_dim_str = get_meta(conn, 'embedder_dim')
    if stored_dim_str is not None:
        try:
            stored_dim = int(stored_dim_str)
        except ValueError:
            raise SchemaMismatchError(
                f'Index meta `embedder_dim` is {stored_dim_str!r}, expected '
                f'an integer. Run `daecore refresh --all` to rebuild.'
            ) from None
        if stored_dim != embed_dim:
            raise SchemaMismatchError(
                f'Index was built with embedder_dim={stored_dim} but the '
                f'configured embedder produces dim={embed_dim}. The vec_chunks '
                f'rows are the wrong shape for the current model. '
                f'Run `daecore refresh --all` to rebuild.'
            )

    if embedder_model is not None:
        # Same-dim embedders (BGE-base 768 vs LoRA-fine-tune 768) live in
        # different latent spaces; the dim check above is not sufficient.
        stored_model = get_meta(conn, 'embedder_model')
        if (
            stored_model is not None
            and stored_model != embedder_model
        ):
            raise EmbedderMismatchError(
                f'Index was built with embedder_model={stored_model!r} but the '
                f'active embedder is {embedder_model!r}. Dense retrieval would '
                f'return garbage. Run `daecore refresh --all` to rebuild under the '
                f'release model.'
            )

    from daecore.storage.index.chunk_projection import vector_schema_matches

    if not vector_schema_matches(conn, embed_dim):
        raise SchemaMismatchError('Index vector storage or width constraint is invalid. '
                                  'Run `daecore refresh --all` to rebuild and re-embed the index.')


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
    # Corpus occurrences exclude projected memories; unknown on unsupported layouts.
    corpus_chunk_count: int | None
    # When the pointer that published this generation was installed — i.e. the
    # last atomic flip, not when the generation FILE was written. ``None`` for
    # an unactivated base database that has never been published as a generation.
    pointer_created_at: float | None = None


@dataclass(frozen=True)
class EmbeddingCompatibilityEvidence:
    """The active execution profile's embedding identity, supplied by the caller.

    :func:`check_version_drift` compares the served generation's recorded
    identity with it, so storage never resolves execution profiles itself.
    ``approved_query_realizations`` maps each compatibility contract this
    release registers to the query realizations it approves; a stored contract
    missing from it is unknown to this release.
    """

    contract_id: str
    corpus_provider: str | None
    corpus_realization: str | None
    query_realization: str | None
    approved_query_realizations: Mapping[str, frozenset[str]]


_OK_REPORT = DriftReport('ok', 'ok', True, True, False, 'schema current')


def _table_present(cur: sqlite3.Cursor, name: str) -> bool:
    return bool(cur.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (name,),
    ).fetchone())


def check_version_drift(
    conn: sqlite3.Connection,
    embed_dim: int = EMBED_DIM,
    embedder_model: str | None = None,
    *,
    compatibility: EmbeddingCompatibilityEvidence,
) -> DriftReport:
    """Classify a read path's schema state into per-lane serving verdicts.

    The non-raising, typed sibling of :func:`verify_schema`: returns a
    :class:`DriftReport` naming which lanes still serve rather than raising an
    all-or-nothing error.

    Persistent schema identity remains exact: only the current layout may
    serve; unknown, retired, future, or partial layouts refuse both lanes and
    `daecore refresh --all` is the sole recovery.

    Current-layout lane faults (missing vec/FTS, embedder dimension, or model)
    may still degrade to the lane that remains serviceable. The structural lane
    predicates are computed once so compound drift never advertises a lane it
    cannot serve. ``compatibility`` is the active execution profile's embedding
    identity, which the served generation's recorded identity must match.
    """
    cur = conn.cursor()
    if not _table_present(cur, 'chunks'):
        return DriftReport(
            'missing-chunks', 'fail', False, False, True,
            'Index has no chunks table. Run `daecore refresh --all` to build the index.',
        )

    existing_version = get_meta(conn, 'schema_version')
    if existing_version != str(SCHEMA_VERSION):
        return DriftReport(
            'schema-version', 'fail', False, False, True,
            f'Index schema_version is {existing_version or "missing"} but this '
            f'daecore requires {SCHEMA_VERSION}; refusing the non-current layout. '
            'Run `daecore refresh --all` to build a current generation.',
        )

    # Every structural predicate is computed once, up front, with no early
    # returns between them — the two lane flags below are derived from the
    # COMPLETE set, never from just whichever condition happens to be
    # checked first.
    missing_columns, unexpected_columns = chunk_column_diff(cur)
    if missing_columns or unexpected_columns:
        return DriftReport(
            'schema-columns', 'fail', False, False, True,
            f'Index chunks columns do not match schema {existing_version} '
            f'(missing={missing_columns}, unexpected={unexpected_columns}); '
            'refusing the non-current layout. Run `daecore refresh --all` to rebuild.',
        )
    if not _table_present(cur, "chunk_parents"):
        return DriftReport(
            "schema-parents",
            "fail",
            False,
            False,
            True,
            "Index has no chunk_parents table; refusing the incomplete current "
            "layout. Run `daecore refresh --all` to rebuild.",
        )
    missing_parent_columns, unexpected_parent_columns = chunk_column_diff(
        cur, "chunk_parents",
    )
    if missing_parent_columns or unexpected_parent_columns:
        return DriftReport(
            "schema-parents",
            "fail",
            False,
            False,
            True,
            "Index chunk_parents columns do not match the current schema "
            f"(missing={missing_parent_columns}, "
            f"unexpected={unexpected_parent_columns}); refusing the incomplete "
            "layout. Run `daecore refresh --all` to rebuild.",
        )
    from daecore.storage.index.document_state import document_schema_faults
    from daecore.storage.index.payloads import retention_schema_faults
    from daecore.storage.index.search_atoms import search_schema_faults

    search_faults = (
        search_schema_faults(conn)
        + retention_schema_faults(conn)
        + document_schema_faults(conn)
    )
    if search_faults:
        return DriftReport(
            'schema-search-ownership', 'fail', False, False, True,
            f'Index shared-text layout is incomplete ({", ".join(search_faults)}). '
            'Run `daecore refresh --all` to rebuild.',
        )
    geometry_faults = _geometry_contract_faults(conn)
    if geometry_faults:
        return DriftReport(
            "geometry-contract",
            "fail",
            False,
            False,
            True,
            "Index passage-geometry metadata is missing or non-current "
            f"({'; '.join(geometry_faults)}); refusing a generation whose "
            "stored passage layout cannot be verified. Run `daecore refresh --all` "
            "to rebuild.",
        )
    has_vec = _table_present(cur, "vec_chunks")
    from daecore.storage.index.lexical import require_coverage

    try:
        require_coverage(conn)
        has_lexical = True
    except SchemaMismatchError:
        has_lexical = False
    # Dense discovery reads sign-code partitions, never the vectors directly:
    # searchable vectors without any code would serve silently empty dense
    # results, while vectors of sealed copies need no partition row.
    codes_ok = True
    if has_vec:
        from daecore.storage.index.search_atoms import scope_codes_missing

        codes_ok = _table_present(cur, "search_scope_codes") and not scope_codes_missing(conn)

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
                    f'shape, dense suppressed, serving BM25-only. Run `daecore refresh --all` to '
                    f'rebuild.'
                )

    if has_vec and dim_ok:
        from daecore.storage.index.chunk_projection import vector_schema_matches

        if not vector_schema_matches(conn, embed_dim):
            dim_ok = False
            dim_message = ('Index vector storage or width constraint is invalid; serving BM25-only. '
                           'Run `daecore refresh --all` to rebuild and re-embed the index.')

    model_ok = True
    model_message = None
    if embedder_model is not None:
        stored_model = get_meta(conn, 'embedder_model')
        if (
            stored_model is not None
            and stored_model != embedder_model
        ):
            model_ok = False
            model_message = (
                f'Index was built with embedder_model={stored_model!r} but the active '
                f'embedder is {embedder_model!r}; dense would return garbage, so it is '
                f'suppressed and BM25 serves. Run `daecore refresh --all` to rebuild under the '
                f'release model.'
            )

    # The query path must resolve against the SERVED generation's recorded
    # embedding execution identity, not this process's preferred provider:
    # dense math is only meaningful when the active query is approved and the
    # active corpus writer exactly matches the realization that produced the
    # stored vectors. Missing identity is hard drift; this unreleased schema
    # has no legacy serving mode.
    compat_ok = True
    compat_message = None
    stored_contract = get_meta(conn, 'embed_compat_contract')
    query_realization = compatibility.query_realization
    stored_corpus_provider = get_meta(conn, 'corpus_embed_provider')
    stored_corpus_realization = get_meta(conn, 'corpus_embed_realization')
    stored_query_realization = get_meta(conn, 'query_embed_realization')
    if not all((
        stored_contract,
        stored_corpus_provider,
        stored_corpus_realization,
        stored_query_realization,
    )):
        compat_ok = False
        compat_message = (
            'Index has no complete embedding execution identity; dense '
            'suppressed, serving BM25-only. Run `daecore refresh --all` to '
            'rebuild.'
        )
    else:
        approved_queries = compatibility.approved_query_realizations.get(stored_contract)
        if approved_queries is None:
            compat_ok = False
            compat_message = (
                f'Index vectors record embedding-compatibility contract '
                f'{stored_contract!r}, which this release does not register; '
                f'dense suppressed, serving BM25-only. Run `daecore refresh --all` '
                f'to rebuild under the active profile.'
            )
        elif stored_contract != compatibility.contract_id:
            compat_ok = False
            compat_message = (
                f'Index vectors were embedded under compatibility contract '
                f'{stored_contract!r} but the active profile serves '
                f'{compatibility.contract_id!r}; dense suppressed, serving '
                f'BM25-only until the pending rebuild. Run `daecore refresh --all` '
                f'to rebuild under the active profile.'
            )
        elif (
            stored_corpus_provider != compatibility.corpus_provider
            or stored_corpus_realization != compatibility.corpus_realization
        ):
            compat_ok = False
            compat_message = (
                'Index vectors were produced by corpus realization '
                f'{stored_corpus_realization!r} on {stored_corpus_provider!r}, '
                'but the active profile writes with '
                f'{compatibility.corpus_realization!r} on {compatibility.corpus_provider!r}; dense '
                'suppressed until `daecore refresh --all` rebuilds the pair.'
            )
        elif stored_query_realization != query_realization:
            compat_ok = False
            compat_message = (
                f'Index expects query realization {stored_query_realization!r} '
                f'but the active profile uses {query_realization!r}; dense '
                'suppressed until `daecore refresh --all` rebuilds the pair.'
            )
        elif query_realization not in approved_queries:
            compat_ok = False
            compat_message = (
                f'The active query-embedding realization '
                f'{query_realization!r} is not approved by the index\'s '
                f'compatibility contract {stored_contract!r}; dense '
                f'suppressed, serving BM25-only. Run `daecore refresh --all` to '
                f'rebuild.'
            )

    dense_usable = has_vec and dim_ok and model_ok and compat_ok and codes_ok
    bm25_usable = has_lexical

    if not dense_usable and not bm25_usable:
        reasons = []
        if not has_vec:
            reasons.append('no vec_chunks table')
        if not codes_ok:
            reasons.append('sign-code partitions missing')
        if not has_lexical:
            reasons.append('keyword index incomplete')
        if not dim_ok:
            reasons.append('embedder_dim mismatch')
        if not model_ok:
            reasons.append('embedder_model mismatch')
        if not compat_ok:
            reasons.append('embedding compatibility contract mismatch')
        return DriftReport(
            'unusable', 'fail', False, False, True,
            f'Index is present but neither retrieval lane is serviceable '
            f'({"; ".join(reasons)}). Run `daecore refresh --all` to rebuild.',
        )

    if has_vec and has_lexical and dim_ok and model_ok and compat_ok and codes_ok:
        return _OK_REPORT

    # Current-schema lane degradation: the payload layout is known and exact,
    # but one retrieval implementation is unavailable or incompatible.
    if not has_vec:
        return DriftReport(
            'missing-vec', 'warn', dense_usable, bm25_usable, False,
            'Index has chunks but no vec_chunks table; serving BM25-only. Run '
            '`daecore refresh --all` to rebuild.',
        )
    if not codes_ok:
        return DriftReport(
            'missing-codes', 'warn', dense_usable, bm25_usable, False,
            'Index has vectors but no sign-code partitions; serving BM25-only. Run '
            '`daecore refresh --all` to rebuild.',
        )
    if not has_lexical:
        return DriftReport(
            'missing-lexical', 'warn', dense_usable, bm25_usable, False,
            'Index keyword coverage is incomplete; serving dense-only. '
            'Run `daecore refresh --all` to rebuild.',
        )
    if not dim_ok:
        return DriftReport('embedder-dim', 'warn', dense_usable, bm25_usable, False, dim_message)
    if not model_ok:
        return DriftReport(
            'embedder-model', 'warn', dense_usable, bm25_usable, False, model_message,
        )
    return DriftReport('embed-compat', 'warn', dense_usable, bm25_usable, False, compat_message)


def get_chunk_count(conn: sqlite3.Connection) -> int:
    return _count_rows(conn, 'chunks')


def get_chunk_counts_by_source(conn: sqlite3.Connection) -> dict[str, int]:
    """Return ``{source_name: chunk_count}`` for every source in the index.

    Consolidates the inline ``SELECT source, COUNT(*) FROM chunks
    GROUP BY source`` pattern that appeared across CLI ``stats``,
    doctor source-quality, and server inventory. Callers sort the result
    themselves; this helper does not impose an order.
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
    """Read one metadata value without provisioning schema on a read path."""
    table = conn.execute(
        "SELECT 1 FROM sqlite_master "
        "WHERE type='table' AND name='daecore_meta'"
    ).fetchone()
    if table is None:
        return None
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
    from daecore.storage.index.generations import (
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
            corpus_chunk_count=0,
            pointer_created_at=pointer_created_at,
        )
    # Metadata needs the current committed WAL snapshot, but no payload
    # catalog or writer lease. Health must still work while payloads publish.
    from daecore import storage as _pkg

    conn = _pkg.open_db_readonly(resolved, allow_wal=True, metadata_only=True)
    try:
        conn.execute('BEGIN')
        columns = {row[1] for row in conn.execute('PRAGMA table_info(chunks)')}
        corpus_count = (int(conn.execute('SELECT COUNT(*) FROM chunks WHERE memory_id IS NULL').fetchone()[0])
                        if 'memory_id' in columns else None)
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
            corpus_chunk_count=corpus_count,
            pointer_created_at=pointer_created_at,
        )
    finally:
        try:
            conn.rollback()
        finally:
            conn.close()


def set_meta(conn: sqlite3.Connection, key: str, value: str) -> None:
    _ensure_meta_table(conn)
    conn.execute(
        'INSERT INTO daecore_meta(key, value) VALUES (?, ?) '
        'ON CONFLICT(key) DO UPDATE SET value = excluded.value',
        (key, value),
    )


def delete_meta(conn: sqlite3.Connection, key: str) -> None:
    """Remove one metadata value when a generation no longer owns it."""

    _ensure_meta_table(conn)
    conn.execute('DELETE FROM daecore_meta WHERE key = ?', (key,))
