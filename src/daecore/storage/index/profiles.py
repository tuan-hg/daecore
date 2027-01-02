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
from daecore.digests import is_sha256
from daecore.storage.index.errors import EmbedderMismatchError, SchemaMismatchError
from daecore.storage.index.metadata import get_meta
from daecore.storage.index.model_policy import EMBED_DIM
from daecore.storage.index.schema import SCHEMA_VERSION, chunk_column_diff, schema_version_fault


def _count_rows(conn: sqlite3.Connection, table: str) -> int:
    row = conn.execute(f'SELECT COUNT(*) AS n FROM {table}').fetchone()
    return int(row['n']) if row else 0


def _geometry_contract_faults(conn: sqlite3.Connection) -> list[str]:
    """Return malformed or non-current persistent passage-geometry markers."""

    # Imported when called: chunking imports the index schema at module level,
    # so a module-level import here would close a loop between the packages.
    from daecore.chunking.contract import passage_contract_meta

    faults = [
        f"{key}={get_meta(conn, key)!r} (expected {value!r})"
        for key, value in passage_contract_meta().items()
        if get_meta(conn, key) != value
    ]
    counter_sha = get_meta(conn, "passage_counter_sha256")
    if not is_sha256(counter_sha):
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


def _derived_layout_faults(conn) -> list[str]:
    """The same derived tables are required by serving and drift checks."""
    from daecore.storage.index.document_schema import document_schema_faults
    from daecore.storage.index.file_ledger import file_ledger_faults
    from daecore.storage.index.name_inventory import name_inventory_faults
    from daecore.storage.index.payloads import retention_schema_faults
    from daecore.storage.index.search_atoms import search_schema_faults

    return (search_schema_faults(conn) + retention_schema_faults(conn)
            + document_schema_faults(conn) + name_inventory_faults(conn) + file_ledger_faults(conn))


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
    if fault := _required_layout_fault(conn):
        raise SchemaMismatchError(fault)
    _require_dimension(conn, embed_dim)
    if embedder_model is not None:
        _require_model(conn, embedder_model)

    from daecore.storage.index.chunk_projection import vector_schema_matches

    if not vector_schema_matches(conn, embed_dim):
        raise SchemaMismatchError('Index vector storage or width constraint is invalid. '
                                  'Run `daecore refresh --all` to rebuild and re-embed the index.')


def _required_layout_fault(conn) -> str | None:
    """Why the stored tables are not the current layout, or None."""
    cur = conn.cursor()
    if not _table_present(cur, 'chunks'):
        return 'Index has no chunks table. Run `daecore refresh --all` to build the index.'
    if fault := _meta_layout_fault(cur) or schema_version_fault(conn):
        return fault
    missing_columns, unexpected_columns = chunk_column_diff(cur)
    if missing_columns or unexpected_columns:
        return ('Index chunks columns do not match the current schema '
                f'(missing={missing_columns}, unexpected={unexpected_columns}). '
                'Run `daecore refresh --all` to rebuild.')
    if not _table_present(cur, 'vec_chunks'):
        return 'Index has chunks but no vec_chunks table. Run `daecore refresh --all` to rebuild.'
    if search_faults := _derived_layout_faults(conn):
        return (f'Index shared-text layout is incomplete ({", ".join(search_faults)}). '
                'Run `daecore refresh --all` to rebuild.')
    return None


def _require_dimension(conn, embed_dim: int) -> None:
    stored_dim_str = get_meta(conn, 'embedder_dim')
    if stored_dim_str is None:
        return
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


def _require_model(conn, embedder_model: str) -> None:
    # Same-dim embedders (BGE-base 768 vs LoRA-fine-tune 768) live in
    # different latent spaces; the dim check alone is not sufficient.
    stored_model = get_meta(conn, 'embedder_model')
    if stored_model is not None and stored_model != embedder_model:
        raise EmbedderMismatchError(
            f'Index was built with embedder_model={stored_model!r} but the '
            f'active embedder is {embedder_model!r}. Dense retrieval would '
            f'return garbage. Run `daecore refresh --all` to rebuild under the '
            f'release model.'
        )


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
    # Whether the passages table has the columns that set source passages apart from
    # projected memories and retired passages; an older layout lacks them.
    corpus_columns: bool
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
    layout = _layout_drift(conn)
    if layout is not None:
        return layout
    # Every lane is judged before any fault is reported, so a fault in both is reported as one.
    faults = list(_lane_faults(conn, embed_dim, embedder_model, compatibility))
    if not faults:
        return _OK_REPORT
    lexical = sum(fault.kind == 'missing-lexical' for fault in faults)
    if lexical and lexical < len(faults):
        return DriftReport(
            'unusable',
            f'Index is present but neither retrieval lane is serviceable '
            f'({"; ".join(fault.reason for fault in faults)}). Run `daecore refresh --all` to rebuild.',
        )
    # One lane faulted. The layout is current, but the other lane alone would
    # serve a partial index, so this refuses the generation too.
    return DriftReport(faults[0].kind, faults[0].message)


def _layout_drift(conn) -> DriftReport | None:
    """Why this generation is not the current layout, or None."""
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
    missing_columns, unexpected_columns = chunk_column_diff(cur)
    if missing_columns or unexpected_columns:
        return DriftReport(
            'schema-columns',
            f'Index chunks columns do not match schema {existing_version} '
            f'(missing={missing_columns}, unexpected={unexpected_columns}); '
            'refusing the non-current layout. Run `daecore refresh --all` to rebuild.',
        )
    return _derived_drift(conn)


def _derived_drift(conn) -> DriftReport | None:
    """Why the tables and rules built on the passages are not the current ones, or None."""
    from daecore.storage.index.lexical import word_rule_fault

    if search_faults := _derived_layout_faults(conn):
        return DriftReport(
            'schema-search-ownership',
            f'Index shared-text layout is incomplete ({", ".join(search_faults)}). '
            'Run `daecore refresh --all` to rebuild.',
        )
    if geometry_faults := _geometry_contract_faults(conn):
        return DriftReport(
            "geometry-contract",
            "Index passage-geometry metadata is missing or non-current "
            f"({'; '.join(geometry_faults)}); refusing a generation whose "
            "stored passage layout cannot be verified. Run `daecore refresh --all` "
            "to rebuild.",
        )
    if fault := word_rule_fault(conn):
        return DriftReport('word-rule', fault)
    return None


@dataclass(frozen=True)
class _LaneFault:
    kind: str
    reason: str
    message: str


def _lane_faults(conn, embed_dim, embedder_model, compatibility):
    """Each reason why a retrieval lane cannot serve, in the order they are reported."""
    from daecore.storage.index.coverage_checks import require_sampled_keywords, sample_lacks_codes

    cur = conn.cursor()
    has_vec = _table_present(cur, 'vec_chunks')
    if not has_vec:
        yield _LaneFault('missing-vec', 'no vec_chunks table',
                         'Index has chunks but no vec_chunks table. Run `daecore refresh --all` to rebuild.')
    # Dense discovery reads sign-code partitions, never the vectors directly:
    # searchable vectors without any code would serve silently empty dense
    # results.
    elif not _table_present(cur, 'search_scope_codes') or sample_lacks_codes(conn):
        yield _LaneFault('missing-codes', 'sign-code partitions missing',
                         'Index has vectors but no sign-code partitions. Run `daecore refresh --all` to rebuild.')
    try:
        require_sampled_keywords(conn)
    except SchemaMismatchError:
        yield _LaneFault('missing-lexical', 'keyword index incomplete',
                         'Index keyword coverage is incomplete. Run `daecore refresh --all` to rebuild.')
    if message := _dimension_drift(conn, embed_dim, has_vec=has_vec):
        yield _LaneFault('embedder-dim', 'embedder_dim mismatch', message)
    stored_model = get_meta(conn, 'embedder_model')
    if None not in (embedder_model, stored_model) and stored_model != embedder_model:
        yield _LaneFault('embedder-model', 'embedder_model mismatch', (
            f'Index was built with embedder_model={stored_model!r} but the installed '
            f'embedder is {embedder_model!r}, so its vectors cannot be compared with '
            f'queries. Run `daecore refresh --all` to rebuild under the release model.'))
    if message := _identity_drift(conn, compatibility):
        yield _LaneFault('embed-compat', 'embedding compatibility contract mismatch', message)


def _dimension_drift(conn, embed_dim: int, *, has_vec: bool) -> str | None:
    """Why the stored vectors do not have the installed embedder's width, or None."""
    from daecore.storage.index.chunk_projection import vector_schema_matches

    stored_dim_str = get_meta(conn, 'embedder_dim')
    if stored_dim_str is not None:
        try:
            stored_dim = int(stored_dim_str)
        except ValueError:
            return (f'Index meta `embedder_dim` is {stored_dim_str!r}, expected an '
                    f'integer. Run `daecore refresh --all` to rebuild.')
        if stored_dim != embed_dim:
            return (f'Index was built with embedder_dim={stored_dim} but the installed '
                    f'embedder produces dim={embed_dim}, so the vec_chunks rows are the wrong '
                    f'shape. Run `daecore refresh --all` to rebuild.')
    if has_vec and not vector_schema_matches(conn, embed_dim):
        return ('Index vector storage or width constraint is invalid. '
                'Run `daecore refresh --all` to rebuild and re-embed the index.')
    return None


def _identity_drift(conn, compatibility: EmbeddingCompatibilityEvidence) -> str | None:
    """Why the active execution profile may not compare its queries with the stored vectors, or None.

    The query path must resolve against the SERVED generation's recorded
    embedding execution identity, not this process's preferred provider:
    dense math is only meaningful when the active query is approved and the
    active corpus writer exactly matches the realization that produced the
    stored vectors. Missing identity is hard drift; this unreleased schema
    has no legacy serving mode.
    """
    contract, provider, corpus, query = (get_meta(conn, key) for key in (
        'embed_compat_contract', 'corpus_embed_provider', 'corpus_embed_realization', 'query_embed_realization'))
    if not all((contract, provider, corpus, query)):
        return ('Index has no complete embedding execution identity. Run '
                '`daecore refresh --all` to rebuild.')
    approved_queries = compatibility.approved_query_realizations.get(contract)
    if approved_queries is None:
        return (f'Index vectors record embedding-compatibility contract '
                f'{contract!r}, which this release does not register. '
                f'Run `daecore refresh --all` to rebuild under the active profile.')
    if contract != compatibility.contract_id:
        return (f'Index vectors were embedded under compatibility contract '
                f'{contract!r} but the active profile serves '
                f'{compatibility.contract_id!r}. Run `daecore refresh --all` '
                f'to rebuild under the active profile.')
    if (provider, corpus) != (compatibility.corpus_provider, compatibility.corpus_realization):
        return ('Index vectors were produced by corpus realization '
                f'{corpus!r} on {provider!r}, '
                'but the active profile writes with '
                f'{compatibility.corpus_realization!r} on {compatibility.corpus_provider!r}. '
                'Run `daecore refresh --all` to rebuild the pair.')
    if query != compatibility.query_realization:
        return (f'Index expects query realization {query!r} '
                f'but the active profile uses {compatibility.query_realization!r}. '
                'Run `daecore refresh --all` to rebuild the pair.')
    if query not in approved_queries:
        return (f'The active query-embedding realization '
                f'{query!r} is not approved by the index\'s '
                f'compatibility contract {contract!r}. Run '
                f'`daecore refresh --all` to rebuild.')
    return None


def get_chunk_count(conn: sqlite3.Connection) -> int:
    return _count_rows(conn, 'chunks')


def get_workspace_chunk_counts(conn: sqlite3.Connection) -> dict[str, int]:
    """Document chunks per workspace; saved and imported memory rows are apart."""
    return {str(workspace_id): int(count) for workspace_id, count in conn.execute(
        'SELECT workspace_id, COUNT(*) FROM chunks WHERE memory_id IS NULL GROUP BY workspace_id',
    )}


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
    from daecore.storage.index.pointer import capture_generation_snapshot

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
            corpus_columns=False,
            pointer_created_at=pointer_created_at,
        )
    # Metadata needs the current committed WAL snapshot, but no payload
    # catalog or writer lease. Health must still work while payloads publish.
    from daecore.storage.index import connections

    conn = connections.open_db_readonly(resolved, allow_wal=True, metadata_only=True)
    try:
        conn.execute('BEGIN')
        columns = {row[1] for row in conn.execute('PRAGMA table_info(chunks)')}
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
            corpus_columns={'memory_id', 'invalid_at', 'corpus_state'} <= columns,
            pointer_created_at=pointer_created_at,
        )
    finally:
        try:
            conn.rollback()
        finally:
            conn.close()
