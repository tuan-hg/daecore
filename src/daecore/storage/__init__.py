"""
Daecore storage layer — SQLite + sqlite-vec + FTS5.

The logical global-index base defaults to ``~/.daecore/index.db`` (override
via ``[index].path`` in the configuration authority). Serving resolves that base to an
immutable generation through the active pointer. Schema is the durable
contract; indexer/searcher/server all go through this module.

Tables (production):
  chunks             — full text + metadata, primary table
  chunk_parents      — retained canonical content for over-window passages
  chunks_fts         — FTS5 (BM25) external-content view of `chunks.content`
  vec_chunks         — sqlite-vec dense embeddings (rowid joins back to chunks)
  daecore_meta          — k/v config (embedder model id, dim, indexed_at, chunking,
                        schema_version)

Embedding dim is governed by `EMBED_DIM` below. `vec_chunks` is recreated at
the chosen dim each time `init_schema()` runs.

Stable fitting-chunk id:
  id = corp_ + sha256(content + '\\x1f' + source_path + '\\x1f' + (section_path or ''))

Overflow parents and child passages receive geometry-issued identities that
also bind the canonical atom and passage ordinal. Writers honor an issued
``chunk['id']`` and use the fitting-chunk formula only for legacy/unprojected
callers. Stability matters because cache reuse keys on these ids across builds.

Schema version is bumped whenever the table layout changes. ``init_schema``
creates only the current shape and refuses any populated non-current layout.
Milestone-specific conversion code is not part of the steady-state runtime.

The package facade is the complete import surface: submodules hold the
implementation, and every name below is re-exported here. Cross-module calls
on patchable seams (``set_meta``, ``open_db``, ``sqlite_vec``) resolve through
this package at call time so a patched or rebound package attribute is always
honored.
"""
# Kept as a package attribute (`storage.sqlite_vec`): connection openers
# resolve it at call time, and the test suite rebinds it to swap the stub
# for the real C extension (and patches its `load`).
import sqlite_vec  # noqa: F401

from daecore.storage.chunk_projection import (  # noqa: F401
    _chunk_row_values,
    _upsert_chunk_row,
    _vec_chunks_ddl,
    chunk_id,
    decode_content_types,
    decode_posteriors,
    delete_memory_chunk,
    encode_content_types,
    encode_posteriors,
    init_schema,
    insert_chunk,
    insert_chunk_vector,
    insert_vector_batch,
    memory_chunk_id,
    pack_float32,
    recreate_vec_chunks,
    refresh_chunk_projection,
    reset_corpus,
    resolve_chunk_id,
    stage_chunk,
    stage_chunk_parent,
    update_chunk_classifier_stamp,
    upsert_memory_chunk,
)
from daecore.storage.connections import (  # noqa: F401
    is_database_error,
    open_db,
    open_db_readonly,
    snapshot_index_copy,
)
from daecore.storage.ingestion_reports import (  # noqa: F401
    INGESTION_REPORT_SCHEMA,
    IngestionReportEntry,
    IngestionReportIntegrityError,
    IngestionReportSummary,
    begin_ingestion_report,
    delete_ingestion_entries_for_path,
    finalize_ingestion_report,
    read_ingestion_report_anomalies,
    read_ingestion_report_entries,
    read_ingestion_report_summaries,
    read_ingestion_report_workspace_ids_for_path,
    refresh_ingestion_report_header,
    upsert_ingestion_entries,
    verify_ingestion_report,
    verify_ingestion_report_summary,
)
from daecore.storage.model_policy import (  # noqa: F401
    _DIM_BY_MODEL_PREFIX,
    ALLOWED_EMBEDDER_MODELS,
    ALLOWED_RERANKER_MODELS,
    DEFAULT_EMBED_MODEL,
    DEFAULT_RERANKER_MODEL,
    EMBED_DIM,
    EMBED_MODEL,
    EMBED_QUERY_PREFIX,
    RERANKER_MODEL,
    _check_model_allowed,
    infer_embed_dim,
    model_is_allowed,
)
from daecore.storage.profiles import (  # noqa: F401
    _OK_REPORT,
    CURRENT_CHUNK_COLUMNS,
    PARENT_GEOMETRY_COLUMNS,
    DriftReport,
    EmbedderMismatchError,
    EmbeddingCompatibilityMismatchError,
    IndexProfile,
    PassageGeometryMismatchError,
    SchemaMismatchError,
    _chunk_column_diff,
    _count_rows,
    _ensure_meta_table,
    _table_present,
    check_version_drift,
    delete_meta,
    get_chunk_count,
    get_chunk_counts_by_source,
    get_meta,
    read_index_profile,
    set_meta,
    verify_schema,
)
from daecore.storage.schema import (  # noqa: F401
    CHUNK_COLUMNS,
    INGESTION_REPORT_ENTRIES_DDL,
    INGESTION_REPORT_PATH_INDEX_DDL,
    INGESTION_REPORTS_DDL,
    PROJECTION_IDENTITY_SCHEMA,
    SCHEMA_VERSION,
    chunks_ddl,
)

# The drift exceptions are defined in `profiles.py` but keep this package as
# their public identity: `server/lifecycle.py::_is_index_drift_error` falls
# back to `cls.__module__ == 'daecore.storage'` string identity when
# `isinstance` fails after a module reload.
EmbedderMismatchError.__module__ = __name__
EmbeddingCompatibilityMismatchError.__module__ = __name__
PassageGeometryMismatchError.__module__ = __name__
SchemaMismatchError.__module__ = __name__
