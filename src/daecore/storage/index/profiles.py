"""Schema verification, drift classification, and the index profile.

Read-path guards (:func:`verify_schema`, :func:`check_version_drift`) that
keep serving failures legible, and the :class:`IndexProfile` reader that
reports one immutable generation's identity.
"""
import sqlite3
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from daecore import file_probe
from daecore.storage.index.errors import EmbedderMismatchError, SchemaMismatchError
from daecore.storage.index.metadata import get_meta
from daecore.storage.index.model_policy import EMBED_DIM
from daecore.storage.index.schema import SCHEMA_VERSION, chunk_column_diff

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


def _geometry_contract_faults(conn: sqlite3.Connection) -> list[str]:
    """Return malformed or non-current persistent passage-geometry markers."""

    # Imported when called: chunking imports the index schema at module level,
    # so a module-level import here would close a loop between the packages.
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


def _meta_layout_fault(cur: sqlite3.Cursor) -> str | None:
    """A metadata table whose columns cannot be read, before any value is read from it."""
    columns = {row[1] for row in cur.execute('PRAGMA table_info(daecore_meta)')}
    if columns and not {'key', 'value'} <= columns:
        return ('Index metadata table is malformed; refusing the non-current layout. '
                'Run `daecore refresh --all` to rebuild.')
    return None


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
    meta_fault = _meta_layout_fault(cur)
    if meta_fault is not None:
        raise SchemaMismatchError(meta_fault)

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
    """Typed result of a read-path schema check: the current layout, or its fault.

    The typed sibling of :func:`verify_schema`'s raise-or-pass contract. A
    generation serves only when both retrieval lanes can serve under the
    installed models; anything else is a fault that refuses the whole
    generation, and ``message`` names the recovery. ``kind`` names the branch
    for messages and per-row tests.
    """

    kind: str
    message: str

    @property
    def is_ok(self) -> bool:
        return self.kind == 'ok'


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
    # Current source passages: no projected memories, archived or retired passages; unknown on
    # unsupported layouts.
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


_OK_REPORT = DriftReport('ok', 'schema current')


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
    """Classify whether a generation can serve under the installed models.

    The non-raising, typed sibling of :func:`verify_schema`: only the current
    layout serves, and only with both retrieval lanes usable. An unknown,
    retired, future or partial layout, a missing or incomplete lane, or vectors
    whose dimension, model or embedding identity differ from ``compatibility``
    (the active execution profile's embedding identity) is a fault that
    refuses the generation; `daecore refresh --all` is the sole recovery.
    """
    cur = conn.cursor()
    if not _table_present(cur, 'chunks'):
        return DriftReport(
            'missing-chunks',
            'Index has no chunks table. Run `daecore refresh --all` to build the index.',
        )
    meta_fault = _meta_layout_fault(cur)
    if meta_fault is not None:
        return DriftReport('schema-meta', meta_fault)

    existing_version = get_meta(conn, 'schema_version')
    if existing_version != str(SCHEMA_VERSION):
        return DriftReport(
            'schema-version',
            f'Index schema_version is {existing_version or "missing"} but this '
            f'daecore requires {SCHEMA_VERSION}; refusing the non-current layout. '
            'Run `daecore refresh --all` to build a current generation.',
        )

    # Every lane predicate below is computed once, with no early returns
    # between them, so a fault in both lanes is reported as one.
    missing_columns, unexpected_columns = chunk_column_diff(cur)
    if missing_columns or unexpected_columns:
        return DriftReport(
            'schema-columns',
            f'Index chunks columns do not match schema {existing_version} '
            f'(missing={missing_columns}, unexpected={unexpected_columns}); '
            'refusing the non-current layout. Run `daecore refresh --all` to rebuild.',
        )
    if not _table_present(cur, "chunk_parents"):
        return DriftReport(
            "schema-parents",
            "Index has no chunk_parents table; refusing the incomplete current "
            "layout. Run `daecore refresh --all` to rebuild.",
        )
    missing_parent_columns, unexpected_parent_columns = chunk_column_diff(
        cur, "chunk_parents",
    )
    if missing_parent_columns or unexpected_parent_columns:
        return DriftReport(
            "schema-parents",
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
            'schema-search-ownership',
            f'Index shared-text layout is incomplete ({", ".join(search_faults)}). '
            'Run `daecore refresh --all` to rebuild.',
        )
    geometry_faults = _geometry_contract_faults(conn)
    if geometry_faults:
        return DriftReport(
            "geometry-contract",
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
                f'integer. Run `daecore refresh --all` to rebuild.'
            )
        else:
            if stored_dim != embed_dim:
                dim_ok = False
                dim_message = (
                    f'Index was built with embedder_dim={stored_dim} but the installed '
                    f'embedder produces dim={embed_dim}, so the vec_chunks rows are the wrong '
                    f'shape. Run `daecore refresh --all` to rebuild.'
                )

    if has_vec and dim_ok:
        from daecore.storage.index.chunk_projection import vector_schema_matches

        if not vector_schema_matches(conn, embed_dim):
            dim_ok = False
            dim_message = ('Index vector storage or width constraint is invalid. '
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
                f'Index was built with embedder_model={stored_model!r} but the installed '
                f'embedder is {embedder_model!r}, so its vectors cannot be compared with '
                f'queries. Run `daecore refresh --all` to rebuild under the release model.'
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
            'Index has no complete embedding execution identity. Run '
            '`daecore refresh --all` to rebuild.'
        )
    else:
        approved_queries = compatibility.approved_query_realizations.get(stored_contract)
        if approved_queries is None:
            compat_ok = False
            compat_message = (
                f'Index vectors record embedding-compatibility contract '
                f'{stored_contract!r}, which this release does not register. '
                f'Run `daecore refresh --all` to rebuild under the active profile.'
            )
        elif stored_contract != compatibility.contract_id:
            compat_ok = False
            compat_message = (
                f'Index vectors were embedded under compatibility contract '
                f'{stored_contract!r} but the active profile serves '
                f'{compatibility.contract_id!r}. Run `daecore refresh --all` '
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
                f'{compatibility.corpus_realization!r} on {compatibility.corpus_provider!r}. '
                'Run `daecore refresh --all` to rebuild the pair.'
            )
        elif stored_query_realization != query_realization:
            compat_ok = False
            compat_message = (
                f'Index expects query realization {stored_query_realization!r} '
                f'but the active profile uses {query_realization!r}. '
                'Run `daecore refresh --all` to rebuild the pair.'
            )
        elif query_realization not in approved_queries:
            compat_ok = False
            compat_message = (
                f'The active query-embedding realization '
                f'{query_realization!r} is not approved by the index\'s '
                f'compatibility contract {stored_contract!r}. Run '
                f'`daecore refresh --all` to rebuild.'
            )

    dense_usable = has_vec and dim_ok and model_ok and compat_ok and codes_ok
    if dense_usable and has_lexical:
        return _OK_REPORT

    if not dense_usable and not has_lexical:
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
            'unusable',
            f'Index is present but neither retrieval lane is serviceable '
            f'({"; ".join(reasons)}). Run `daecore refresh --all` to rebuild.',
        )

    # One lane faulted. The layout is current, but the other lane alone would
    # serve a partial index, so this refuses the generation too.
    if not has_vec:
        return DriftReport(
            'missing-vec',
            'Index has chunks but no vec_chunks table. Run `daecore refresh --all` to rebuild.',
        )
    if not codes_ok:
        return DriftReport(
            'missing-codes',
            'Index has vectors but no sign-code partitions. Run `daecore refresh --all` to rebuild.',
        )
    if not has_lexical:
        return DriftReport(
            'missing-lexical',
            'Index keyword coverage is incomplete. Run `daecore refresh --all` to rebuild.',
        )
    if not dim_ok:
        return DriftReport('embedder-dim', dim_message)
    if not model_ok:
        return DriftReport('embedder-model', model_message)
    return DriftReport('embed-compat', compat_message)


def get_chunk_count(conn: sqlite3.Connection) -> int:
    return _count_rows(conn, 'chunks')


def get_workspace_chunk_counts(conn: sqlite3.Connection) -> dict[str, int]:
    """Document chunks per workspace; saved and imported memory rows are apart."""
    return {str(workspace_id): int(count) for workspace_id, count in conn.execute(
        'SELECT workspace_id, COUNT(*) FROM chunks WHERE memory_id IS NULL GROUP BY workspace_id',
    )}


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
    if not file_probe.path_exists(resolved):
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
    from daecore.storage.index import connections

    conn = connections.open_db_readonly(resolved, allow_wal=True, metadata_only=True)
    try:
        conn.execute('BEGIN')
        columns = {row[1] for row in conn.execute('PRAGMA table_info(chunks)')}
        # Current live passages, archived (sealed) and retired ones left out;
        # health narrows them to the workspaces recall serves.
        corpus_count = (int(conn.execute(
            "SELECT COUNT(*) FROM chunks WHERE memory_id IS NULL AND invalid_at IS NULL AND corpus_state = 'live'"
        ).fetchone()[0]) if {'memory_id', 'invalid_at', 'corpus_state'} <= columns else None)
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
