"""Per-branch characterization of the current-schema serving matrix."""
from __future__ import annotations

import dataclasses

import pytest

from daecore.inference.profile import ModelRole, profile_for_mode
from daecore.retrieval.searcher import embedding_compatibility_evidence
from daecore.storage.index import chunk_projection, connections, errors, metadata, profiles, schema
from daecore.storage.index.document_state import init_document_schema
from tests._helpers.chunk_geometry import character_geometry, stamp_build_contract_meta
from tests._helpers.execution_profile import (
    stamp_active_embedding_execution,
    stamp_embedding_execution,
    write_execution_profile,
)

_DIM = 768
_MODEL = 'baseline-model'

# Typed current-schema columns keep the fixture aligned with `init_schema`.
_COLUMN_TYPES = {
    'id': 'TEXT PRIMARY KEY',
    'facet_confidence': 'REAL',
    'provisional': 'INTEGER',
    'created_at': 'INTEGER',
    'updated_at': 'INTEGER',
}
_ALL_COLUMNS = tuple(
    (name, f'TEXT GENERATED ALWAYS AS (lower(hex({name}_bytes))) VIRTUAL'
     if name in schema.CHUNK_DIGEST_COLUMNS else
     'BLOB' if name.endswith('_bytes') else _COLUMN_TYPES.get(name, 'TEXT'))
    for name in (*schema.CHUNK_COLUMNS, *schema.CHUNK_DIGEST_COLUMNS)
)
_PARENT_GEOMETRY_COLUMNS = frozenset({
    'geometry_version',
    'parent_id',
    'parent_qrel_target_id_bytes',
    'parent_content_hash_bytes',
    'passage_ordinal',
    'passage_count',
})


@pytest.fixture
def conn(tmp_path):
    connection = connections.open_db(tmp_path / 'index.db', encryption_key=b'x' * 32)
    yield connection
    connection.close()


# `omit_columns` in `_build` drops any of the module-level _ALL_COLUMNS
# to simulate a partial current-token layout.
def _build(conn, *, version=None, with_vec=True, with_lexical=True,
           with_parents=True, with_geometry_meta=True,
           embedder_dim=str(_DIM), embedder_model=_MODEL, omit_columns=(),
           extra_columns=()):
    version = str(schema.SCHEMA_VERSION) if version is None else version
    cols = [(n, t) for n, t in _ALL_COLUMNS if n not in omit_columns
            and not (n in schema.CHUNK_DIGEST_COLUMNS and n + '_bytes' in omit_columns)]
    cols += [(name, 'TEXT') for name in extra_columns]
    col_defs = ', '.join(f'{n} {t}' for n, t in cols)
    conn.executescript(f'''
        CREATE TABLE chunks ({col_defs});
        CREATE TABLE daecore_meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
    ''')
    if with_parents:
        conn.execute(f'CREATE TABLE chunk_parents ({col_defs})')
    from daecore.storage.index.search_atoms import code_table_ddl, init_search_schema
    from tests._helpers.chunks import VECTOR_REFERENCE_DDL

    conn.execute(VECTOR_REFERENCE_DDL)
    for statement in code_table_ddl(_DIM):
        conn.execute(statement)
    init_search_schema(conn)
    init_document_schema(conn)
    from daecore.storage.index.payloads import initialize_retention

    if with_parents and 'content_ref_bytes' not in omit_columns:
        initialize_retention(conn)
    if not with_vec:
        conn.execute('DROP TABLE vec_chunks')
    metadata.set_meta(conn, 'schema_version', version)
    if embedder_dim is not None:
        metadata.set_meta(conn, 'embedder_dim', embedder_dim)
    if embedder_model is not None:
        metadata.set_meta(conn, 'embedder_model', embedder_model)
    if with_geometry_meta:
        stamp_build_contract_meta(conn, character_geometry())
    stamp_active_embedding_execution(conn)
    conn.commit()
    if not with_lexical:
        # Keep the current layout but damage keyword coverage. A missing
        # table is a schema fault; payload loss permits visible dense-only service.
        conn.execute('UPDATE lexical_state SET documents=documents+1')
        conn.commit()


def _report(conn):
    return profiles.check_version_drift(
        conn, embed_dim=_DIM, embedder_model=_MODEL,
        compatibility=embedding_compatibility_evidence(),
    )


def test_missing_chunks_refuses_both_lanes(conn):
    r = _report(conn)  # empty DB — no chunks table at all
    assert (r.kind, r.severity) == ('missing-chunks', 'fail')
    assert r.refuse
    assert not (r.dense_usable or r.bm25_usable)


def test_retired_schema_version_refuses_both_lanes(conn):
    _build(conn, version='13')
    r = _report(conn)
    assert (r.kind, r.severity) == ('schema-version', 'fail')
    assert not (r.dense_usable or r.bm25_usable)
    assert r.refuse
    assert not r.degraded


def test_pre_geometry_schema_version_refuses_both_lanes(conn):
    # Schemas predating parent/passage geometry (14-16) get no read lane:
    # only the current layout serves; `refresh --all` is the sole recovery.
    _build(
        conn,
        version='14',
        omit_columns=_PARENT_GEOMETRY_COLUMNS,
        with_parents=False,
        with_geometry_meta=False,
    )

    r = _report(conn)

    assert (r.kind, r.severity) == ('schema-version', 'fail')
    assert r.refuse
    assert not (r.dense_usable or r.bm25_usable)
    assert 'refresh --all' in r.message


def test_partial_schema_current_version_refuses(conn):
    _build(conn, omit_columns=('source_path',))
    r = _report(conn)
    assert (r.kind, r.severity) == ('schema-columns', 'fail')
    assert not (r.dense_usable or r.bm25_usable)
    assert r.refuse
    assert 'source_path' in r.message


def test_missing_core_column_refuses(conn):
    _build(conn, omit_columns=('content_ref_bytes',))
    r = _report(conn)
    assert (r.kind, r.severity) == ('schema-columns', 'fail')
    assert r.refuse
    assert not (r.dense_usable or r.bm25_usable)


def test_missing_generated_identity_refuses(conn):
    _build(conn, omit_columns=('source_uid',))
    r = _report(conn)
    assert (r.kind, r.severity) == ('schema-columns', 'fail')
    assert r.refuse
    assert not (r.dense_usable or r.bm25_usable)
    with pytest.raises(errors.SchemaMismatchError):
        chunk_projection.init_schema(conn)


def test_a_writable_identity_cannot_impersonate_the_generated_hex_view(conn):
    _build(conn, omit_columns=('source_uid',))
    conn.execute('ALTER TABLE chunks ADD COLUMN source_uid TEXT')
    conn.commit()
    report = _report(conn)
    assert report.refuse
    assert 'source_uid' in report.message
    with pytest.raises(errors.SchemaMismatchError):
        chunk_projection.init_schema(conn)


def test_current_chunk_columns_matches_init_schema():
    # CURRENT_CHUNK_COLUMNS is the reader/doctor source of truth for a
    # complete layout; pin it to what init_schema actually builds so the
    # two can never drift. Uses `open_db` against a real encrypted temp file.
    import tempfile
    from pathlib import Path
    with tempfile.TemporaryDirectory() as td:
        probe = connections.open_db(str(Path(td) / 'probe.db'))
        try:
            chunk_projection.init_schema(probe)
            actual = {row[1] for row in probe.execute('PRAGMA table_xinfo(chunks)')}
        finally:
            probe.close()
    assert set(schema.CURRENT_CHUNK_COLUMNS) == actual


def test_future_schema_version_refuses_both_lanes(conn):
    _build(conn, version=str(schema.SCHEMA_VERSION + 1))
    r = _report(conn)
    assert (r.kind, r.severity) == ('schema-version', 'fail')
    assert not (r.dense_usable or r.bm25_usable)
    assert r.refuse
    assert not r.degraded


def test_opaque_schema_version_refuses_without_ordering_it(conn):
    _build(conn, version='future-preview')
    r = _report(conn)
    assert (r.kind, r.severity) == ('schema-version', 'fail')
    assert r.refuse


def test_missing_schema_version_refuses(conn):
    _build(conn)
    conn.execute("DELETE FROM daecore_meta WHERE key = 'schema_version'")
    conn.commit()
    r = _report(conn)
    assert (r.kind, r.severity) == ('schema-version', 'fail')
    assert r.refuse


def test_missing_lexical_with_dim_mismatch_is_unusable(conn):
    # Regression: the old missing-lexical branch returned dense_usable=True
    # unconditionally, without ever checking dim/model — serving dense
    # over wrong-shape vectors. The lane flags must reflect the COMPLETE
    # predicate set, so this compound drift serves neither lane.
    _build(conn, with_lexical=False, embedder_dim='512')
    r = _report(conn)
    assert (r.kind, r.severity) == ('unusable', 'fail')
    assert not (r.dense_usable or r.bm25_usable)
    assert r.refuse


def test_unexpected_column_with_missing_lexical_refuses(conn):
    _build(conn, extra_columns=('obsolete_field',), with_lexical=False)
    r = _report(conn)
    assert (r.kind, r.severity) == ('schema-columns', 'fail')
    assert not (r.dense_usable or r.bm25_usable)
    assert r.refuse


def test_missing_vec_with_missing_lexical_is_unusable(conn):
    _build(conn, with_vec=False, with_lexical=False)
    r = _report(conn)
    assert (r.kind, r.severity) == ('unusable', 'fail')
    assert not (r.dense_usable or r.bm25_usable)
    assert r.refuse


def test_current_index_is_the_ok_report_singleton(conn):
    _build(conn)
    r = _report(conn)
    assert r is profiles._OK_REPORT


def test_unexpected_column_refuses_both_lanes(conn):
    _build(conn, extra_columns=('obsolete_field',))
    r = _report(conn)
    assert (r.kind, r.severity) == ('schema-columns', 'fail')
    assert not (r.dense_usable or r.bm25_usable)
    assert r.refuse


def test_missing_vec_chunks_serves_bm25_only(conn):
    _build(conn, with_vec=False)
    r = _report(conn)
    assert r.kind == 'missing-vec'
    assert (r.dense_usable, r.bm25_usable) == (False, True)


def test_a_vector_without_a_searchable_occurrence_needs_no_codes(conn):
    _build(conn)
    conn.execute('INSERT INTO vec_chunks (rowid, embedding_ref) VALUES (1, ?)',
                 (conn.payloads.stage(bytes(772)),))
    conn.commit()
    r = _report(conn)
    assert r.kind != 'missing-codes'
    assert r.dense_usable


def test_missing_lexical_serves_dense_only(conn):
    _build(conn, with_lexical=False)
    r = _report(conn)
    assert r.kind == 'missing-lexical'
    assert (r.dense_usable, r.bm25_usable) == (True, False)


def test_embedder_dim_mismatch_suppresses_dense(conn):
    _build(conn, embedder_dim='512')
    r = _report(conn)
    assert r.kind == 'embedder-dim'
    assert (r.dense_usable, r.bm25_usable) == (False, True)


def test_embedder_dim_non_int_suppresses_dense(conn):
    _build(conn, embedder_dim='not-an-int')
    r = _report(conn)
    assert r.kind == 'embedder-dim'
    assert not r.dense_usable


def test_embedder_model_mismatch_suppresses_dense(conn):
    _build(conn, embedder_model='other-model')
    r = _report(conn)
    assert r.kind == 'embedder-model'
    assert (r.dense_usable, r.bm25_usable) == (False, True)


# Embedding execution identity is part of the served index contract.
def test_current_execution_contract_serves_dense(conn):
    _build(conn)
    report = _report(conn)
    assert report.is_ok
    assert (report.kind, report.severity) == ('ok', 'ok')
    assert report.dense_usable and report.bm25_usable
    assert not report.refuse and not report.degraded


def test_compat_contract_mismatch_suppresses_dense(conn):
    _build(conn)
    metadata.set_meta(conn, 'embed_compat_contract', 'future.embed.v9')
    conn.commit()
    report = _report(conn)
    assert report.kind == 'embed-compat'
    assert not report.dense_usable and report.bm25_usable
    assert 'refresh --all' in report.message


def test_missing_compat_contract_suppresses_dense(conn):
    _build(conn)
    conn.execute(
        "DELETE FROM daecore_meta WHERE key = 'embed_compat_contract'",
    )
    conn.commit()
    report = _report(conn)
    assert not report.dense_usable
    assert report.kind == 'embed-compat'


# Synthetic identities reach each branch without depending on the registry.
_STORED_IDENTITY = {
    'embed_compat_contract': 'contract-a',
    'corpus_embed_provider': 'provider-a',
    'corpus_embed_realization': 'corpus-a',
    'query_embed_realization': 'query-a',
}
_MATCHING_EVIDENCE = profiles.EmbeddingCompatibilityEvidence(
    contract_id='contract-a',
    corpus_provider='provider-a',
    corpus_realization='corpus-a',
    query_realization='query-a',
    approved_query_realizations={
        'contract-a': frozenset({'query-a'}),
        'contract-b': frozenset({'query-a'}),
    },
)


def _synthetic_report(conn, stored=None, **evidence):
    _build(conn)
    for key, value in {**_STORED_IDENTITY, **(stored or {})}.items():
        metadata.set_meta(conn, key, value)
    conn.commit()
    return profiles.check_version_drift(
        conn, embed_dim=_DIM, embedder_model=_MODEL,
        compatibility=dataclasses.replace(_MATCHING_EVIDENCE, **evidence),
    )


def test_matching_synthetic_identity_serves_dense(conn):
    assert _synthetic_report(conn).is_ok


@pytest.mark.parametrize(
    ('stored', 'evidence', 'reason'),
    [
        (
            {'embed_compat_contract': 'contract-z'}, {},
            "contract 'contract-z', which this release does not register",
        ),
        (
            {'embed_compat_contract': 'contract-b'}, {},
            "contract 'contract-b' but the active profile serves 'contract-a'",
        ),
        (
            {}, {'corpus_provider': 'provider-b'},
            "realization 'corpus-a' on 'provider-a', but the active profile writes "
            "with 'corpus-a' on 'provider-b'",
        ),
        (
            {}, {'corpus_realization': 'corpus-b'},
            "realization 'corpus-a' on 'provider-a', but the active profile writes "
            "with 'corpus-b' on 'provider-a'",
        ),
        (
            {}, {'query_realization': 'query-b'},
            "expects query realization 'query-a' but the active profile uses 'query-b'",
        ),
        (
            {}, {'approved_query_realizations': {'contract-a': frozenset({'query-b'})}},
            "realization 'query-a' is not approved by the index's compatibility "
            "contract 'contract-a'",
        ),
    ],
    ids=[
        'unregistered-contract',
        'inactive-contract',
        'corpus-provider',
        'corpus-realization',
        'query-realization',
        'unapproved-query',
    ],
)
def test_embedding_identity_mismatch_suppresses_dense(conn, stored, evidence, reason):
    report = _synthetic_report(conn, stored, **evidence)
    assert report.kind == 'embed-compat'
    assert (report.dense_usable, report.bm25_usable) == (False, True)
    assert reason in report.message


def test_compatibility_evidence_follows_the_active_profile(conn):
    write_execution_profile('cuda')
    corpus = profile_for_mode('cuda').placement(ModelRole.CORPUS_EMBEDDING)
    evidence = embedding_compatibility_evidence()
    assert (evidence.corpus_provider, evidence.corpus_realization) == (
        corpus.provider, corpus.realization,
    )
    # A generation the CPU profile wrote cannot serve dense under CUDA.
    _build(conn)
    stamp_embedding_execution(conn, 'cpu.r3')
    conn.commit()
    report = _report(conn)
    assert report.kind == 'embed-compat'
    assert (report.dense_usable, report.bm25_usable) == (False, True)


def _drift(searcher):
    # The native fixture stamps no geometry or execution metadata; the drift
    # check needs both before it reaches the lane verdicts.
    stamp_build_contract_meta(searcher.conn, character_geometry())
    stamp_active_embedding_execution(searcher.conn)
    searcher.conn.commit()
    return profiles.check_version_drift(
        searcher.conn, embed_dim=3, compatibility=embedding_compatibility_evidence(),
    )


def test_searchable_vectors_without_any_scope_code_serve_bm25_only(native_text_searcher):
    from tests.retrieval.test_unique_text_ranking import _put

    _put(native_text_searcher, 'live.md', 'live text needs its partition row')
    native_text_searcher.conn.execute('DELETE FROM search_scope_codes')
    native_text_searcher.conn.commit()
    report = _drift(native_text_searcher)
    assert report.kind == 'missing-codes'
    assert (report.dense_usable, report.bm25_usable) == (False, True)


def test_vectors_of_sealed_copies_alone_are_not_missing_codes(native_text_searcher):
    from tests.retrieval.test_unique_text_ranking import _put

    _put(native_text_searcher, 'sealed.md', 'sealed text has no partition row', state='sealed')
    assert native_text_searcher.conn.execute('SELECT count(*) FROM search_scope_codes').fetchone()[0] == 0
    report = _drift(native_text_searcher)
    assert report.kind != 'missing-codes'
    assert report.dense_usable


def test_one_healthy_partition_does_not_conceal_another_missing_partition(native_text_searcher):
    from tests.retrieval.test_unique_text_ranking import _put

    _put(native_text_searcher, 'a.md', 'first scope', workspace='a')
    _put(native_text_searcher, 'b.md', 'second scope', workspace='b')
    native_text_searcher.conn.execute("DELETE FROM search_scope_codes WHERE scope='corpus:b'")
    report = _drift(native_text_searcher)
    assert report.kind == 'missing-codes' and not report.dense_usable


def test_codes_without_a_discovery_directory_are_unusable(native_text_searcher):
    from tests.retrieval.test_unique_text_ranking import _put

    _put(native_text_searcher, 'a.md', 'an undiscoverable partition')
    native_text_searcher.conn.execute("DELETE FROM search_scope_revisions WHERE scope GLOB 'codes:*'")
    report = _drift(native_text_searcher)
    assert report.kind == 'missing-codes' and not report.dense_usable
