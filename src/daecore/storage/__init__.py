"""
Daecore storage layer — SQLCipher, compact vectors, and native keyword search.

The logical global-index base defaults to ``~/.daecore/index.db`` (override
via ``[index].path`` in the configuration authority). Serving resolves that base to an
immutable generation through the active pointer. Schema is the durable
contract; indexer/searcher/server all go through this module.

Tables (production):
  chunks             — full text + metadata, primary table
  chunk_parents      — retained canonical content for over-window passages
  search_atoms       — one entry per exact passage text
  chunk_search_atoms — canonical occurrence references and query metadata
  lexical_*          — keyword files, live term counts, and pending publication
  vec_chunks         — compact vectors keyed by `search_atoms.atom_id`
  daecore_meta          — k/v config (embedder model id, dim, indexed_at, chunking,
                        schema_version)

The vector table enforces its encoded dimension. Full re-embedding can replace
that table while retaining canonical chunks, their text references, and FTS.
Corpus IDs bind canonical source and passage geometry; generated-memory IDs
bind the governed record revision. Shared text never replaces those identities.

Schema version is bumped whenever the table layout changes. ``init_schema``
creates only the current shape and refuses any populated non-current layout.
Milestone-specific conversion code is not part of the steady-state runtime.

The package facade re-exports every name below; submodules hold the
implementation. Code that imports a submodule directly, as the retrieval
build modules do, reads its names on that owner at call time, so a test that
means to reach such code patches the owner. Cross-module calls inside storage
on patchable seams (``set_meta``, ``open_db``) resolve through this package at
call time, so a patched or rebound package attribute is honored there.
"""
from daecore.storage.index.chunk_projection import (  # noqa: F401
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
    recreate_vec_chunks,
    refresh_chunk_projection,
    resolve_chunk_id,
    stage_chunk,
    stage_chunk_parent,
    update_chunk_classifier_stamp,
    upsert_memory_chunk,
)
from daecore.storage.index.connections import (  # noqa: F401
    is_database_error,
    open_db,
    open_db_readonly,
    snapshot_index_copy,
)
from daecore.storage.index.errors import (  # noqa: F401
    EmbedderMismatchError,
    EmbeddingCompatibilityMismatchError,
    PassageGeometryMismatchError,
    SchemaMismatchError,
)
from daecore.storage.index.ingestion_reports import (  # noqa: F401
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
from daecore.storage.index.metadata import (  # noqa: F401
    _ensure_meta_table,
    delete_meta,
    get_meta,
    set_meta,
)
from daecore.storage.index.model_policy import (  # noqa: F401
    _DIM_BY_MODEL_PREFIX,
    ALLOWED_EMBEDDER_MODELS,
    ALLOWED_RERANKER_MODELS,
    DEFAULT_EMBED_MODEL,
    DEFAULT_RERANKER_MODEL,
    EMBED_DIM,
    EMBED_MODEL,
    RERANKER_MODEL,
    check_model_allowed,
    infer_embed_dim,
    model_is_allowed,
)
from daecore.storage.index.profiles import (  # noqa: F401
    _OK_REPORT,
    PARENT_GEOMETRY_COLUMNS,
    DriftReport,
    EmbeddingCompatibilityEvidence,
    IndexProfile,
    _count_rows,
    _table_present,
    check_version_drift,
    get_chunk_count,
    get_chunk_counts_by_source,
    read_index_profile,
    verify_schema,
)
from daecore.storage.index.schema import (  # noqa: F401
    CHUNK_COLUMNS,
    CHUNK_DIGEST_COLUMNS,
    CURRENT_CHUNK_COLUMNS,  # noqa: F401
    INGESTION_REPORT_ENTRIES_DDL,
    INGESTION_REPORT_PATH_INDEX_DDL,
    INGESTION_REPORTS_DDL,
    PROJECTION_IDENTITY_SCHEMA,
    SCHEMA_VERSION,
    chunks_ddl,
)
from daecore.storage.index.vector_encoding import (  # noqa: F401
    pack_embedding,
    unpack_embedding,
    unpack_embeddings,
)
