"""Native encrypted lexical/dense execution across shared-text eligibility."""
from __future__ import annotations

import sqlite3
from types import SimpleNamespace

import pytest

from daecore.retrieval.selection import ChunkSelection
from daecore.storage.index import chunk_projection, connections, vector_encoding
from tests._helpers.chunks import make_chunk, project_chunks
from tests._helpers.reranking import RerankerSession, serving_reranker


def _put(native_text_searcher, path, text, *, workspace='a', retired=False, vector=(1.0, 0.0, 0.0), commit=True):
    chunk = project_chunks([make_chunk(
        text, source='docs', source_path=path, section_path=path, workspace_id=workspace,
    )], source_name='docs')[0]
    chunk['invalid_at'] = '2026-09-09' if retired else None
    rowid = chunk_projection.insert_chunk(native_text_searcher.conn, chunk=chunk, embedding=vector, now_epoch=1)
    if commit:
        native_text_searcher.conn.commit()
    return rowid


def _search(native_text_searcher, selection=None):
    return native_text_searcher.hybrid_search('anchor', [1.0, 0.0, 0.0], selection=selection)


RELEASE_REALIZATIONS = ('cuda-fp16', 'vulkan-fp32', 'metal-fp32', 'cpu-fp32')


def test_other_locations_count_every_distinct_eligible_file_after_ranking(native_text_searcher):
    searcher = native_text_searcher
    for path in ('b.md', 'c.md', 'd.md', 'e.md', 'f.md'):
        _put(searcher, path, 'anchor shared passage')
    repeated = [make_chunk('anchor shared passage', source='docs', source_path='a.md',
                           section_path=str(i), workspace_id='a') for i in range(10)]
    for chunk in project_chunks(repeated, source_name='docs'):
        chunk_projection.insert_chunk(searcher.conn, chunk=chunk, embedding=[1., 0., 0.], now_epoch=1)
    searcher.conn.commit()
    _put(searcher, 'private.md', 'anchor shared passage', workspace='other')
    _put(searcher, 'second.md', 'anchor distinct passage')
    results = _search(searcher, ChunkSelection.workspaces(['a']))
    assert {row['text'] for row in results} == {'anchor shared passage', 'anchor distinct passage'}
    shared = next(row for row in results if row['text'] == 'anchor shared passage')
    paths = sorted({'a.md', 'b.md', 'c.md', 'd.md', 'e.md', 'f.md'} - {shared['source_path']})
    assert shared['also_in'] == {'count': 5, 'files': [
        {'workspace_id': 'a', 'source_path': path} for path in paths[:3]
    ]}


def _release_identity(realization_name):
    """The serving identities a release session of ``realization_name`` carries."""
    from daecore.inference.roles.reranker_bundle import RERANK_BUNDLE_SPECS
    from daecore.model_ids import RERANKER_MODEL_ID

    spec = RERANK_BUNDLE_SPECS[RERANKER_MODEL_ID]
    realization = next(item for item in spec.realizations if item.realization == realization_name)
    return SimpleNamespace(realization=realization_name,
                           model_manifest_sha256=spec.managed_bundle().manifest_sha256,
                           serving_realization_sha256=spec.serving_identity(realization)['sha256'],
                           ranking_contract_sha256=spec.ranking_contract_identity()['sha256'])


@pytest.mark.parametrize('realization_name', RELEASE_REALIZATIONS)
def test_setup_accepts_a_realization_only_with_its_packaged_mapping(realization_name):
    from daecore.model_ids import EMBEDDER_MODEL_ID
    from daecore.retrieval.searcher import require_relevance_mapping

    probed = _release_identity(realization_name)
    require_relevance_mapping(probed, EMBEDDER_MODEL_ID)
    unmapped = SimpleNamespace(**{**vars(probed), 'serving_realization_sha256': 'f' * 64})
    with pytest.raises(RuntimeError, match='no packaged relevance mapping'):
        require_relevance_mapping(unmapped, EMBEDDER_MODEL_ID)


@pytest.mark.parametrize('realization_name', RELEASE_REALIZATIONS)
def test_release_ranking_resolves_its_packaged_calibration(native_text_searcher, realization_name, monkeypatch):
    from daecore.model_ids import EMBEDDER_MODEL_ID
    from daecore.retrieval.prefix_selection import registered_calibration, select_prefix

    identity = _release_identity(realization_name)

    class Reranker(RerankerSession):
        model_manifest_sha256 = identity.model_manifest_sha256
        serving_realization_sha256 = identity.serving_realization_sha256
        ranking_contract_sha256 = identity.ranking_contract_sha256

        def rerank(self, _query, passages):
            return [20.0 - rank for rank in range(len(passages))]

    for number in range(4):
        _put(native_text_searcher, f'{number}.md', f'anchor evidence {number}')
    native_text_searcher._embedder_model = EMBEDDER_MODEL_ID
    native_text_searcher.reranker = serving_reranker(monkeypatch, Reranker())
    ranked = _search(native_text_searcher)
    calibration = registered_calibration(ranked.calibration_binding)
    assert calibration is not None, 'release ranking has no matching packaged score mapping'
    selected = select_prefix(
        ranked, calibration=calibration, binding=ranked.calibration_binding, healthy=True,
    )
    assert selected.confident and len(selected.items) == 4
    assert [row['search_text_id'] for row in selected.items] == [row['search_text_id'] for row in ranked]


def test_copies_do_not_change_candidates_scores_or_order(native_text_searcher):
    _put(native_text_searcher, 'a.md', 'anchor first')
    _put(native_text_searcher, 'b.md', 'anchor second', vector=(0.8, 0.2, 0.0))
    before = [(row['search_text_id'], row['score'], row['hybrid_rank']) for row in _search(native_text_searcher)]
    for number in range(75):
        _put(native_text_searcher, f'copy-{number}.md', 'anchor first')
    after = _search(native_text_searcher)
    assert [(row['search_text_id'], row['score'], row['hybrid_rank']) for row in after] == before
    first = next(row for row in after if row['text'] == 'anchor first')
    assert first['provenance_count'] == 76
    assert len(first['provenance']) == 8


def test_one_cached_native_reader_serves_independent_concurrent_snapshots(native_text_searcher, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier

    from daecore.retrieval import candidate_cache

    searcher = native_text_searcher
    _put(searcher, 'a.md', 'anchor distinct')
    _put(searcher, 'b.md', 'other unique')
    searcher.hybrid_search('anchor', None, rerank=False)
    monkeypatch.setattr(candidate_cache, 'FIRST_STAGE', type(candidate_cache.FIRST_STAGE)(0))
    barrier = Barrier(2)
    original = searcher._lexical_retrieve_many

    def synchronized(*args, **kwargs):
        barrier.wait(timeout=10)
        return original(*args, **kwargs)

    monkeypatch.setattr(searcher, '_lexical_retrieve_many', synchronized)
    with ThreadPoolExecutor(max_workers=2) as workers:
        first = workers.submit(searcher.hybrid_search, 'anchor', None, rerank=False)
        second = workers.submit(searcher.hybrid_search, 'other', None, rerank=False)
        assert [row['text'] for row in first.result(timeout=15)] == ['anchor distinct']
        assert [row['text'] for row in second.result(timeout=15)] == ['other unique']


def test_eligibility_intersects_on_one_occurrence_not_on_shared_text(native_text_searcher):
    _put(native_text_searcher, 'old.md', 'anchor shared', workspace='a', retired=True)
    _put(native_text_searcher, 'current.md', 'anchor shared', workspace='b')
    selection = ChunkSelection.corpus() & ChunkSelection.workspaces(('a',))
    assert _search(native_text_searcher, selection) == []


def test_candidate_lanes_do_not_read_wide_canonical_rows(native_text_searcher):
    searcher = native_text_searcher
    _put(searcher, 'eligible.md', 'anchor current')
    _put(searcher, 'excluded.md', 'anchor retired', retired=True)
    selection = ChunkSelection.corpus() & ChunkSelection.workspaces(('a',))

    def authorize(action, table, _column, _database, _trigger):
        return sqlite3.SQLITE_DENY if action == sqlite3.SQLITE_READ and table == 'chunks' else sqlite3.SQLITE_OK

    with searcher.read_snapshot():
        searcher.conn.set_authorizer(authorize)
        try:
            dense = searcher._dense_retrieve([1., 0., 0.], 50, selection=selection)
            lexical = searcher._lexical_retrieve_many(['anchor'], selection=selection)[0]
        finally:
            searcher.conn.set_authorizer(None)
    assert len(dense) == len(lexical) == 1
    assert dense[0][0] == lexical[0][0]


def test_candidate_identity_reads_use_covering_pages(native_text_searcher):
    searcher = native_text_searcher
    _put(searcher, 'a.md', 'anchor ' + 'evidence ' * 1000)
    statements = []
    with searcher.read_snapshot():
        searcher.conn.set_trace_callback(statements.append)
        try:
            lexical = searcher._lexical_retrieve_many(['anchor'], selection=ChunkSelection())[0]
            dense = searcher._dense_retrieve([1., 0., 0.], 50)
        finally:
            searcher.conn.set_trace_callback(None)
        assert len(lexical) == len(dense) == 1
        assert lexical[0][0] == dense[0][0]
        identity_reads = [s for s in statements if 'INDEXED BY search_atom_hash_lookup' in s]
        # Cold dense loading reads compact prefixes and the accurate head through
        # covering pages. A warm query needs neither identity read again.
        assert len(identity_reads) == 2
        statements.clear()
        searcher.conn.set_trace_callback(statements.append)
        try:
            assert searcher._dense_retrieve([1., 0., 0.], 50) == dense
        finally:
            searcher.conn.set_trace_callback(None)
        assert not any('INDEXED BY search_atom_hash_lookup' in s for s in statements)
        for statement in identity_reads:
            plan = [row[3] for row in searcher.conn.execute('EXPLAIN QUERY PLAN ' + statement)]
            assert any('COVERING INDEX search_atom_hash_lookup' in step for step in plan), plan


def test_stale_candidate_eligibility_is_an_error_not_an_empty_success(native_text_searcher):
    searcher = native_text_searcher
    _put(searcher, 'a.md', 'anchor retired', retired=True)
    searcher.conn.execute('UPDATE chunk_search_atoms SET invalid_at=NULL')
    searcher.conn.commit()
    _put(searcher, 'b.md', 'anchor valid')
    with pytest.raises(RuntimeError, match='no eligible canonical occurrence'):
        _search(searcher, ChunkSelection.corpus())


def test_occurrence_projection_and_canonical_row_share_the_reader_snapshot(native_text_searcher):
    from daecore.retrieval.searcher import RetrievalStateChanged

    searcher = native_text_searcher
    rowid = _put(searcher, 'a.md', 'anchor current')
    writer = searcher.conn
    with pytest.raises(RetrievalStateChanged), searcher.read_snapshot(workspace_ids=['a']):
        assert searcher.conn.execute('SELECT workspace_id FROM search_occurrences').fetchone()[0] == 'a'
        writer.execute('UPDATE chunks SET workspace_id=? WHERE rowid=?', ('b', rowid))
        writer.commit()
        assert searcher.conn.execute('SELECT workspace_id FROM search_occurrences').fetchone()[0] == 'a'
        assert searcher.conn.execute('SELECT workspace_id FROM chunks').fetchone()[0] == 'a'
    with searcher.read_snapshot():
        assert searcher.conn.execute('SELECT workspace_id FROM search_occurrences').fetchone()[0] == 'b'
        assert searcher.conn.execute('SELECT workspace_id FROM chunks').fetchone()[0] == 'b'


def test_out_of_scope_neighbors_cannot_consume_the_candidate_limit(native_text_searcher):
    for number in range(80):
        _put(native_text_searcher, f'b-{number}.md', f'anchor other {number}', workspace='b')
    _put(native_text_searcher, 'a.md', 'anchor eligible', vector=(0.5, 0.5, 0.0))
    selection = ChunkSelection.corpus() & ChunkSelection.workspaces(('a',))
    result = _search(native_text_searcher, selection)
    assert [row['text'] for row in result] == ['anchor eligible']
    assert all(ref['workspace_id'] == 'a' for ref in result[0]['provenance'])


def test_provenance_never_exposes_an_ineligible_copy(native_text_searcher):
    _put(native_text_searcher, 'private.md', 'anchor shared', workspace='b')
    _put(native_text_searcher, 'visible.md', 'anchor shared')
    selection = ChunkSelection.corpus() & ChunkSelection.workspaces(('a',))
    result = _search(native_text_searcher, selection)[0]
    assert result['provenance_count'] == 1
    assert [ref['source_path'] for ref in result['provenance']] == ['visible.md']


def test_metadata_changes_do_not_reorder_text_or_modify_its_score(native_text_searcher):
    searcher = native_text_searcher
    first = _put(searcher, 'a.md', 'anchor first', vector=(0.8, 0.2, 0.0))
    _put(searcher, 'b.md', 'anchor second')
    before = [(row['search_text_id'], row['score']) for row in _search(searcher)]
    searcher.conn.execute(
        'UPDATE chunks SET corpus_date=?, title=? WHERE rowid=?',
        ('2026-09-07', 'most recent and urgent', first),
    )
    searcher.conn.commit()
    after = _search(searcher)
    assert [(row['search_text_id'], row['score']) for row in after] == before
    assert searcher.hybrid_search('anchor', [1.0, 0.0, 0.0], top_k=1) == after[:1]


@pytest.mark.parametrize('field,value', [('source', 'different-source'), ('workspace_id', 'b')])
def test_restrictive_eligibility_changes_invalidate_old_snapshots(native_text_searcher, field, value):
    from daecore.retrieval.searcher import RetrievalStateChanged

    searcher = native_text_searcher
    rowid = _put(searcher, 'a.md', 'anchor selected before metadata change')
    writer = searcher.conn
    original = writer.execute(f'SELECT {field} FROM search_occurrences').fetchone()[0]
    with pytest.raises(RetrievalStateChanged), searcher.read_snapshot(workspace_ids=('a',), include_memory=False):
        writer.execute(f'UPDATE chunks SET {field}=? WHERE rowid=?', (value, rowid))
        writer.commit()
        assert searcher.conn.execute(f'SELECT {field} FROM search_occurrences').fetchone()[0] == original
    with searcher.read_snapshot():
        assert searcher.conn.execute(f'SELECT {field} FROM search_occurrences').fetchone()[0] == value


def test_reranker_gets_45_unique_candidates_and_keeps_full_precision(native_text_searcher, monkeypatch):
    for number in range(70):
        _put(native_text_searcher, f'{number}.md', f'anchor passage {number}')
    calls = []

    class Reranker(RerankerSession):
        def rerank(self, query, passages):
            calls.append((query, list(passages)))
            return [1.0 + position * 1e-8 for position in range(len(passages))]

    native_text_searcher.reranker = serving_reranker(monkeypatch, Reranker())
    result = _search(native_text_searcher)
    assert len(calls) == 1
    assert calls[0][0] == 'anchor'
    assert len(calls[0][1]) == len(set(calls[0][1])) == 45
    assert [row['text'] for row in result] == list(reversed(calls[0][1]))
    assert [row['fused_rank'] for row in result] == list(range(45))
    assert result[0]['rerank_score'] > result[-1]['rerank_score']


def _two_lanes_that_disagree(searcher):
    """Fifty texts only keywords nominate and fifty only meaning nominates, each in its lane's order.

    The last keyword nominee stands 51st by meaning. Every other one lies below 200 other texts there, and no
    meaning nominee holds the query's word at all.
    """
    def vector(place):
        # Stored exactly, and each a little further from the query than the last.
        return (127.0, place, 0.0) if place <= 127 else (254.0 - place, 127.0, 0.0)

    meaning = [f'meaning {n}' for n in range(50)]
    words = [f'{"anchor " * (60 - n)}{"other " * n}words {n}' for n in range(50)]
    for place, text in enumerate([*meaning, words[49], *(f'neither {n}' for n in range(150)), *words[:49]]):
        _put(searcher, f'{place}.md', text, vector=vector(place), commit=False)
    searcher.conn.commit()
    assert [row['text'] for row in searcher.hybrid_search('anchor', None)] == words[:45]
    # The order the lanes' first 50 places give alone: their firsts, their seconds and so on.
    order = [text for pair in zip(words, meaning, strict=True) for text in pair]
    return words, order


def test_a_nominee_both_lanes_rank_takes_a_later_seat_from_one_lanes_higher_places(native_text_searcher):
    words, order = _two_lanes_that_disagree(native_text_searcher)
    found = [row['text'] for row in _search(native_text_searcher)]
    # The first 25 follow the lanes' first places alone, where the 50th by keywords earns almost nothing.
    assert found[:25] == order[:25] and words[49] not in order[:50]
    # Its 51st place by meaning counts after that, and everything else keeps its order.
    assert found[25:] == [words[49], *order[25:44]]


def test_a_text_outside_both_lanes_first_50_never_takes_a_seat(native_text_searcher):
    """Ranks below the depth a lane nominates from place its nominees; they add none."""
    searcher = native_text_searcher
    _two_lanes_that_disagree(searcher)
    found = {row['text'] for row in _search(searcher)}
    assert len(found) == 45 and not any(text.startswith('neither') for text in found)


def test_fused_query_preserves_original_and_both_decomposed_forms(native_text_searcher, monkeypatch):
    from daecore.retrieval.channel_fusion import RerankChannel

    searcher = native_text_searcher
    _put(searcher, 'a.md', 'original evidence', vector=(1., 0., 0.))
    _put(searcher, 'b.md', 'second evidence', vector=(0., 1., 0.))
    _put(searcher, 'c.md', 'third evidence', vector=(0., 0., 1.))
    calls = []

    class Reranker(RerankerSession):
        def rerank(self, query, passages):
            calls.append((query, passages))
            return [1.] * len(passages)

    searcher.reranker = serving_reranker(monkeypatch, Reranker())
    statements = []
    with searcher.read_snapshot():
        searcher.conn.set_trace_callback(statements.append)
        try:
            result = searcher.fused_channel_search(
                'original', [1., 0., 0.], channels=[RerankChannel('corpus', ChunkSelection.corpus())],
                query_variants=[('second', [0., 1., 0.]), ('third', [0., 0., 1.])],
            )
        finally:
            searcher.conn.set_trace_callback(None)
    assert len(calls) == 1 and calls[0][0] == 'original'
    assert {row['text'] for row in result['corpus']} == {'original evidence', 'second evidence', 'third evidence'}
    assert all(row['dense_score'] == pytest.approx(1.) for row in result['corpus'])
    term_reads = [sql for sql in statements if sql.startswith('SELECT term,documents FROM lexical_terms')]
    assert len(term_reads) == 1
    assert all(word in term_reads[0] for word in ('original', 'second', 'third'))


def test_deletion_during_reranking_retries_without_returning_deleted_text(native_text_searcher, monkeypatch):
    victim = _put(native_text_searcher, 'delete.md', 'anchor deleted')
    _put(native_text_searcher, 'keep.md', 'anchor retained')
    calls = []

    class Reranker(RerankerSession):
        def rerank(self, _query, passages):
            calls.append(list(passages))
            if len(calls) == 1:
                writer = connections.open_db(native_text_searcher.resolved_db_path)
                try:
                    writer.execute('DELETE FROM chunks WHERE rowid=?', (victim,))
                    writer.commit()
                finally:
                    writer.close()
            return [1.0] * len(passages)

    native_text_searcher.reranker = serving_reranker(monkeypatch, Reranker())
    result = _search(native_text_searcher)
    assert len(calls) == 2
    assert [row['text'] for row in result] == ['anchor retained']


def test_concurrent_recalls_have_independent_read_transactions(native_text_searcher, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier

    _put(native_text_searcher, 'a.md', 'anchor first')
    rendezvous = Barrier(2)

    class Reranker(RerankerSession):
        def rerank(self, _query, passages):
            rendezvous.wait(timeout=5)
            return [1.0] * len(passages)

    native_text_searcher.reranker = serving_reranker(monkeypatch, Reranker())
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(_search, native_text_searcher) for _ in range(2)]
        results = [future.result(timeout=10) for future in futures]
    assert results[0] == results[1]
    assert results[0][0]['fused_rank'] == 0


def test_lexical_recall_sees_new_terms_without_a_stale_vocabulary_gate(native_text_searcher):
    assert native_text_searcher.hybrid_search('newterm unknownword', None) == []
    _put(native_text_searcher, 'new.md', 'newterm evidence')
    assert [row['text'] for row in native_text_searcher.hybrid_search('newterm unknownword', None)] == ['newterm evidence']


@pytest.mark.parametrize('scores', [[1.0], [1.0, float('nan')], [1.0, float('inf')]])
def test_incomplete_or_nonfinite_reranking_discards_every_pair_score(native_text_searcher, scores, monkeypatch):
    _put(native_text_searcher, 'a.md', 'anchor first')
    _put(native_text_searcher, 'b.md', 'anchor second')
    monkeypatch.setenv('DAECORE_RERANK_MODE', 'off')
    original = [row['search_text_id'] for row in _search(native_text_searcher)]

    class Reranker(RerankerSession):
        def rerank(self, _query, _passages):
            return scores

    monkeypatch.setenv('DAECORE_RERANK_MODE', 'replace')
    native_text_searcher.reranker = serving_reranker(monkeypatch, Reranker())
    result = _search(native_text_searcher)
    assert [row['search_text_id'] for row in result] == original
    assert all('rerank_score' not in row and 'fused_rank' not in row for row in result)
    assert native_text_searcher.reranker.degradation.code == 'rerank-failed'


def test_close_inside_snapshot_closes_only_the_base_handle(native_text_searcher):
    from daecore.retrieval.searcher import RetrievalStateChanged
    from daecore.storage.database import DB_ERRORS

    searcher = native_text_searcher
    _put(searcher, 'a.md', 'anchor')
    base = searcher.conn
    with pytest.raises(RetrievalStateChanged), searcher.read_snapshot():
        query = searcher.conn
        assert query is not base
        searcher.close()
        assert query.execute('SELECT count(*) FROM chunks').fetchone()[0] == 1
        with pytest.raises(DB_ERRORS, match='closed'):
            base.execute('SELECT 1')
    assert searcher.conn is None
    with pytest.raises(RetrievalStateChanged):
        searcher.hybrid_search('anchor', [1., 0., 0.])


@pytest.mark.parametrize('workspace,changed', [('a', True), ('b', False)])
def test_query_revision_tracks_only_eligible_workspaces(native_text_searcher, workspace, changed):
    from types import SimpleNamespace

    instance = native_text_searcher
    _put(instance, 'a.md', 'anchor original', workspace='a')
    writer = SimpleNamespace(conn=instance.conn)
    with instance.read_snapshot(workspace_ids=('a',)) as before:
        _put(writer, 'new.md', 'anchor concurrent text', workspace=workspace)
        assert instance.conn.execute('SELECT count(*) FROM chunks').fetchone()[0] == 1
    with instance.read_snapshot(workspace_ids=('a',)) as after:
        assert (after != before) is changed
        assert instance.conn.execute('SELECT count(*) FROM chunks').fetchone()[0] == 2


def test_shared_vector_repair_reaches_every_workspace_on_the_next_snapshot(native_text_searcher):
    instance = native_text_searcher
    _put(instance, 'a.md', 'anchor shared', workspace='a')
    rowid = _put(instance, 'b.md', 'anchor shared', workspace='b')
    writer = instance.conn
    with instance.read_snapshot(workspace_ids=('a',)) as before:
        from daecore.storage.index.search_atoms import replace_chunk_vector

        replace_chunk_vector(writer, rowid, vector_encoding.pack_embedding([0., 1., 0.]))
        writer.commit()
        assert instance._dense_retrieve([1., 0., 0.], 1)[0][1] == 1.
    with instance.read_snapshot(workspace_ids=('a',)) as after:
        assert after > before
        assert instance._dense_retrieve([1., 0., 0.], 1)[0][1] == 0.


def test_scoped_cursor_watermarks_do_not_replace_the_cache_counter_series(native_text_searcher):
    instance = native_text_searcher
    _put(instance, 'a.md', 'anchor a', workspace='a')
    _put(instance, 'b.md', 'anchor b', workspace='b')
    selected = ChunkSelection.corpus() & ChunkSelection.workspaces(('a',))
    expected = selected.revision(instance.conn)
    with instance.read_snapshot(workspace_ids=('a',), include_memory=False, include_vectors=False) as cursor:
        assert cursor != expected
        assert selected.revision(instance.conn) == expected
    with instance.read_snapshot():
        assert selected.revision(instance.conn) == expected


def test_shared_text_provenance_keeps_a_file_citation_after_many_memory_copies(native_text_searcher):
    from daecore.memory.index_projection import record_to_chunk
    from tests._helpers.evidence_ids import mem_ref
    from tests._helpers.records import make_record

    searcher = native_text_searcher
    text = 'anchor shared by many references'
    for i in range(12):
        record = make_record(text, id=mem_ref(f'copy-{i}'))
        chunk_projection.upsert_memory_chunk(searcher.conn, chunk=record_to_chunk(record),
                                    embedding=[1.0, 0.0, 0.0], now_epoch=1)
    _put(searcher, 'citation.md', text)
    rows = _search(searcher)
    assert len(rows) == 1
    assert rows[0]['memory_id'] is not None
    assert rows[0]['provenance_count'] == 13
    assert len(rows[0]['provenance']) == 8
    assert any(ref['memory_id'] is None and ref['source_path'] == 'citation.md' for ref in rows[0]['provenance'])
    corpus_only = searcher.hybrid_search('anchor', [1.0, 0.0, 0.0], selection=ChunkSelection.corpus())
    assert len(corpus_only) == 1
    assert corpus_only[0]['memory_id'] is None
    assert corpus_only[0]['source_path'] == 'citation.md'
