"""Exact first-stage and rerank batch caches: identical outputs, precise invalidation, bounded state."""
import gc
import weakref

import pytest

from daecore.retrieval import dense, lexical
from daecore.retrieval import searcher as search_owner
from daecore.retrieval.candidate_cache import FIRST_STAGE, RerankScoreCache
from daecore.retrieval.selection import ChunkSelection
from daecore.storage.index import vector_encoding
from daecore.storage.index.search_atoms import replace_chunk_vector
from tests.retrieval.test_unique_text_ranking import _put


def _rows(result):
    return [(row['search_text_id'], row['score'], row['hybrid_rank']) for row in result]


def _search(searcher, text='anchor', vector=(1., 0., 0.), selection=None):
    return searcher.hybrid_search(text, list(vector), selection=selection, rerank=False)


@pytest.fixture(autouse=True)
def _fresh_first_stage(monkeypatch):
    cache = type(FIRST_STAGE)(FIRST_STAGE.capacity)
    monkeypatch.setattr('daecore.retrieval.candidate_cache.FIRST_STAGE', cache)
    return cache


def test_cached_first_stage_returns_the_uncached_ranking(native_text_searcher, monkeypatch, _fresh_first_stage):
    searcher = native_text_searcher
    for i in range(6):
        _put(searcher, f'{i}.md', f'anchor passage {i}', vector=(1., i / 10, 0.))
    calls = []
    original = lexical.retrieve

    def counted(connection, owner, queries, selection, **kwargs):
        calls.append(len(queries))
        return original(connection, owner, queries, selection, **kwargs)

    monkeypatch.setattr(lexical, 'retrieve', counted)
    first = _rows(_search(searcher))
    second = _rows(_search(searcher))
    assert first == second and calls == [1]
    assert _fresh_first_stage.snapshot()['hits'] == 1
    uncached = _rows(_search(searcher, text='anchor', vector=(1., 0.5, 0.)))
    assert calls == [1, 1] and uncached != first


@pytest.mark.parametrize('mutation', ['insert', 'delete', 'retire', 'vector'])
def test_relevant_writes_invalidate_the_first_stage(native_text_searcher, monkeypatch, mutation, _fresh_first_stage):
    searcher = native_text_searcher
    rowid = _put(searcher, 'a.md', 'anchor first', vector=(1., 0., 0.))
    _put(searcher, 'b.md', 'anchor second', vector=(0.9, 0.1, 0.))
    before = _rows(_search(searcher))
    assert _rows(_search(searcher)) == before
    if mutation == 'insert':
        _put(searcher, 'c.md', 'anchor third', vector=(0.95, 0.05, 0.))
    elif mutation == 'delete':
        searcher.conn.execute('DELETE FROM chunks WHERE rowid=?', (rowid,))
    elif mutation == 'retire':
        searcher.conn.execute("UPDATE chunks SET invalid_at='2026-09-09' WHERE rowid=?", (rowid,))
    else:
        replace_chunk_vector(searcher.conn, rowid, vector_encoding.pack_embedding([0., 1., 0.]))
    searcher.conn.commit()
    after = _rows(_search(searcher))
    assert after != before
    # The newer watermark retires the stale entry instead of leaving dead state.
    snapshot = _fresh_first_stage.snapshot()
    assert snapshot['entries'] == 1 and snapshot['misses'] == 2 and snapshot['hits'] == 1


def test_scope_and_predicate_belong_to_the_key(native_text_searcher, _fresh_first_stage):
    searcher = native_text_searcher
    _put(searcher, 'a.md', 'anchor a', workspace='a')
    _put(searcher, 'b.md', 'anchor b', workspace='b', vector=(0.9, 0.1, 0.))
    only_a = ChunkSelection.corpus() & ChunkSelection.workspaces(('a',))
    only_b = ChunkSelection.corpus() & ChunkSelection.workspaces(('b',))
    assert [row['text'] for row in _search(searcher, selection=only_a)] == ['anchor a']
    assert [row['text'] for row in _search(searcher, selection=only_b)] == ['anchor b']
    assert [row['text'] for row in _search(searcher, selection=only_a)] == ['anchor a']
    assert _fresh_first_stage.snapshot()['misses'] == 2


def test_foreign_text_statistics_invalidate_a_scoped_candidate_cache(native_text_searcher, _fresh_first_stage):
    searcher = native_text_searcher
    _put(searcher, 'local.md', 'anchor local', workspace='a')
    selected = ChunkSelection.corpus() & ChunkSelection.workspaces(('a',))
    assert _search(searcher, selection=selected).stages['first_stage_cached'] is False
    assert _search(searcher, selection=selected).stages['first_stage_cached'] is True
    _put(searcher, 'foreign.md', 'anchor distant', workspace='b')
    result = _search(searcher, selection=selected)
    assert result.stages['first_stage_cached'] is False
    assert [row['text'] for row in result] == ['anchor local']
    assert _fresh_first_stage.snapshot()['entries'] == 1


def test_foreign_writes_preserve_scoped_masks_and_unchanged_term_statistics(native_text_searcher, monkeypatch):
    from daecore.retrieval.index_vectors import CodePartitions

    searcher = native_text_searcher
    _put(searcher, 'local.md', 'anchor shared', workspace='a')
    selection = ChunkSelection.corpus() & ChunkSelection.workspaces(('a',))
    reads, original = [], CodePartitions.offsets

    def counted(self, scope, block):
        reads.append((scope, block))
        return original(self, scope, block)

    monkeypatch.setattr(CodePartitions, 'offsets', counted)
    first = _search(searcher, selection=selection)
    assert reads == [('corpus:a', 0)]
    _put(searcher, 'copy.md', 'anchor shared', workspace='b')
    assert _search(searcher, selection=selection).stages['first_stage_cached'] is True
    _put(searcher, 'foreign.md', 'anchor new foreign text', workspace='b')
    after = _search(searcher, selection=selection)
    assert after.stages['first_stage_cached'] is False, 'new global term statistics require fresh keyword scoring'
    assert reads == [('corpus:a', 0)], 'foreign writes cannot change this scope membership'
    assert _rows(after) == _rows(first)


def test_failed_first_stage_leaves_other_entries_and_is_not_cached(native_text_searcher, monkeypatch, _fresh_first_stage):
    searcher = native_text_searcher
    _put(searcher, 'a.md', 'anchor a')
    good = _rows(_search(searcher))
    original = lexical.retrieve
    failures = [True]

    def flaky(*args, **kwargs):
        if failures and failures.pop():
            raise OSError('encrypted read failed')
        return original(*args, **kwargs)

    monkeypatch.setattr(lexical, 'retrieve', flaky)
    with pytest.raises(OSError):
        _search(searcher, text='other anchor', vector=(0., 1., 0.))
    assert _fresh_first_stage.snapshot()['entries'] == 1
    assert _rows(_search(searcher)) == good
    assert _fresh_first_stage.snapshot()['hits'] == 1


def test_closing_the_searcher_retires_its_first_stage_entries(native_text_searcher, _fresh_first_stage):
    searcher = native_text_searcher
    _put(searcher, 'a.md', 'anchor a')
    _search(searcher)
    assert _fresh_first_stage.snapshot()['entries'] == 1
    searcher.close()
    assert _fresh_first_stage.snapshot()['entries'] == 0


class _Reranker:
    model_manifest_sha256 = 'a' * 64
    serving_realization_sha256 = 'b' * 64
    ranking_contract_sha256 = 'c' * 64

    def __init__(self):
        self.calls = []

    def rerank(self, query, passages):
        self.calls.append(list(passages))
        for passage in passages:
            if 'broken' in passage:
                raise RuntimeError('provider fault')
            yield float(len(passage)) + (1.0 if 'boost' in query else 0.0)


def test_overlapping_batches_cannot_mix_logits_from_different_padding():
    class BatchSensitive(_Reranker):
        def rerank(self, query, passages):
            self.calls.append(list(passages))
            padding = max(map(len, passages))
            return [float(padding + index) for index, _ in enumerate(passages)]

    cache, reranker = RerankScoreCache(), BatchSensitive()
    first = [('a', 'one'), ('b', 'longer')]
    overlap = [('a', 'one'), ('c', 'a much longer passage')]
    expected = cache.scores(reranker, 'query', first)
    cache.scores(reranker, 'query', overlap)
    assert cache.scores(reranker, 'query', first) == expected
    assert len(reranker.calls) == 2
    # Even a permutation must preserve the native batch order at near ties.
    assert cache.scores(reranker, 'query', first[::-1]) == [6., 7.]
    assert len(reranker.calls) == 3


def test_rerank_cache_handles_unpaired_surrogates_without_a_provider_fault():
    cache, reranker = RerankScoreCache(), _Reranker()
    query = 'deploy \ud800 pipeline'
    pairs = [('h1', 'one')]
    assert cache.scores(reranker, query, pairs) == [3.]
    assert cache.scores(reranker, query, pairs) == [3.]
    assert len(reranker.calls) == 1


def test_rerank_scores_serve_a_whole_order_from_cache_or_score_it_together():
    cache, reranker = RerankScoreCache(), _Reranker()
    pairs = [('h1', 'one'), ('h2', 'three'), ('h3', 'seven')]
    first = cache.scores(reranker, 'query', pairs)
    assert first == [3.0, 5.0, 5.0] and len(reranker.calls) == 1
    # One miss rescores every pair together: a logit depends on its batch.
    second = cache.scores(reranker, 'query', [pairs[1], ('h4', 'eleven'), pairs[0]])
    assert second == [5.0, 6.0, 3.0]
    assert reranker.calls[-1] == ['three', 'eleven', 'one']
    assert cache.snapshot()['hits'] == 0 and cache.snapshot()['entries'] == 2
    # The same order again is served without the reranker.
    assert cache.scores(reranker, 'query', [pairs[1], ('h4', 'eleven'), pairs[0]]) == [5.0, 6.0, 3.0]
    assert len(reranker.calls) == 2 and cache.snapshot()['hits'] == 3
    assert cache.scores(reranker, 'boost query', pairs[:1]) == [4.0]
    assert cache.snapshot()['entries'] == 3


def test_failed_batch_stores_nothing_and_keeps_other_pairs():
    cache, reranker = RerankScoreCache(), _Reranker()
    cache.scores(reranker, 'query', [('h1', 'one')])
    with pytest.raises(RuntimeError, match='provider fault'):
        cache.scores(reranker, 'query', [('h1', 'one'), ('h2', 'broken')])
    assert cache.snapshot()['entries'] == 1
    assert cache.scores(reranker, 'query', [('h1', 'one')]) == [3.0]
    assert reranker.calls[-1] == ['one', 'broken'], 'the failed call scored the whole order'


def test_replacement_session_and_collection_retire_scores():
    cache, old = RerankScoreCache(), _Reranker()
    cache.scores(old, 'query', [('h1', 'one')])
    new = _Reranker()
    assert cache.scores(new, 'query', [('h1', 'one')]) == [3.0]
    assert len(new.calls) == 1 and cache.snapshot()['invalidations'] >= 1
    reference = weakref.ref(new)
    del new
    gc.collect()
    assert reference() is None and cache.snapshot()['entries'] == 0


def test_unregistered_reranker_and_disabled_capacity_bypass_visibly():
    class Bare:
        def rerank(self, query, passages):
            return [1.0 for _ in passages]

    cache = RerankScoreCache()
    assert cache.scores(Bare(), 'query', [('h1', 'one')]) == [1.0]
    assert cache.snapshot()['bypasses'] == 1 and cache.snapshot()['entries'] == 0
    disabled = RerankScoreCache(capacity=0)
    assert disabled.scores(_Reranker(), 'query', [('h1', 'one')]) == [3.0]
    assert disabled.snapshot()['bypasses'] == 1


def test_batch_eviction_accounts_for_different_sized_vectors():
    cache, reranker = RerankScoreCache(), _Reranker()
    one = [('h1', 'one')]
    many = [(str(index), 'text') for index in range(50)]
    cache.scores(reranker, 'query', one)
    small_size = cache.snapshot()['bytes']
    cache.scores(reranker, 'query', many)
    large_size = cache.snapshot()['bytes'] - small_size
    cache.capacity = large_size + small_size
    cache.scores(reranker, 'another', one)
    assert cache.snapshot()['bytes'] == large_size + small_size
    cache.scores(reranker, 'third', one)
    assert cache.snapshot()['bytes'] == 2 * small_size
    assert cache.snapshot()['entries'] == 2 and cache.snapshot()['evictions'] == 2
    assert large_size > small_size


def test_cached_scores_are_not_mutable_by_the_caller():
    cache, reranker = RerankScoreCache(), _Reranker()
    pairs = [('h1', 'one')]
    for _ in range(2):
        result = cache.scores(reranker, 'query', pairs)
        assert result == [3.]
        result[0] = -999.
    assert cache.scores(reranker, 'query', pairs) == [3.]


def test_health_distinguishes_cache_hits_from_native_reranking(native_text_searcher, monkeypatch):
    from contextlib import nullcontext

    from daecore.observability import rolling
    from daecore.retrieval.reranking import RerankDegradation
    from daecore.storage.index import payloads

    searcher = native_text_searcher
    _put(searcher, 'a.md', 'cache aware ranking')
    reranker = _Reranker()
    monkeypatch.setattr(rolling, 'RERANK_ATTEMPTS', rolling.RollingWindow())
    monkeypatch.setattr(rolling, 'FAULTS', rolling.FaultWindow())
    monkeypatch.setattr(searcher.reranker, 'session', lambda: nullcontext((reranker, None)))
    monkeypatch.setattr(searcher, '_effective_embedder_model', lambda: 'daecore/embeddinggemma-300m-memory-ft-v2')
    successes = []
    payload_reads = []
    read_texts = payloads.read_text_payloads

    def counted(connection, references):
        references = list(references)
        payload_reads.append(references)
        return read_texts(connection, references)

    monkeypatch.setattr(payloads, 'read_text_payloads', counted)
    monkeypatch.setattr(searcher.reranker, 'succeeded', successes.append)
    for _ in range(2):
        searcher.hybrid_search('q', [1., 0., 0.])
    failure = RerankDegradation(code='rerank-failed', reason='load refused')
    monkeypatch.setattr(searcher.reranker, 'session', lambda: nullcontext((None, failure)))
    searcher.hybrid_search('q', [1., 0., 0.])
    window = rolling.health_windows()['rerank_attempts']
    assert window['by_outcome'] == {'cached': 1, 'served': 1, 'rerank-failed': 1}
    assert window['degraded'] == 1 and len(reranker.calls) == 1
    assert successes == [reranker], 'cached scores must not clear a provider failure'
    assert len(payload_reads) == 3, 'each query hydrates text once, including cached and degraded ranking'
    assert all(len(read) == 1 for read in payload_reads)


@pytest.mark.parametrize(('owner', 'name', 'value'), [
    (dense, '_HEAD_LADDER', ((250_000, 1600),)), (search_owner, 'FILL_RRF_K', 100), (lexical, 'RANK_DEPTH', 500),
])
def test_a_changed_candidate_policy_requires_a_new_calibration_binding(native_text_searcher, monkeypatch, owner, name,
                                                                       value):
    from contextlib import nullcontext

    searcher = native_text_searcher
    _put(searcher, 'a.md', 'unchanged scoring pair')
    reranker = _Reranker()
    monkeypatch.setattr(searcher.reranker, 'session', lambda: nullcontext((reranker, None)))
    monkeypatch.setattr(searcher, '_effective_embedder_model', lambda: 'daecore/embeddinggemma-300m-memory-ft-v2')
    monkeypatch.setattr(searcher.reranker, 'succeeded', lambda _session: None)
    before = searcher.hybrid_search('q', [1., 0., 0.]).calibration_binding
    monkeypatch.setattr(owner, name, value)
    after = searcher.hybrid_search('q', [1., 0., 0.]).calibration_binding
    assert before.model_sha256 == after.model_sha256 and before.runtime_sha256 == after.runtime_sha256
    assert before.pipeline_sha256 != after.pipeline_sha256


def test_concurrent_index_writes_do_not_repeat_or_starve_reranking(native_text_searcher, monkeypatch):
    from contextlib import nullcontext
    from types import SimpleNamespace

    searcher = native_text_searcher
    _put(searcher, 'a.md', 'anchor original')
    writer = SimpleNamespace(conn=searcher.conn)

    class WritingReranker(_Reranker):
        def rerank(self, query, passages):
            _put(writer, f'write-{len(self.calls)}.md', f'anchor concurrent {len(self.calls)}')
            return list(super().rerank(query, passages))

    reranker = WritingReranker()
    monkeypatch.setattr(searcher.reranker, 'session', lambda: nullcontext((reranker, None)))
    monkeypatch.setattr(searcher, '_effective_embedder_model', lambda: 'daecore/embeddinggemma-300m-memory-ft-v2')
    monkeypatch.setattr(searcher.reranker, 'succeeded', lambda _session: None)
    assert len(searcher.hybrid_search('anchor', [1., 0., 0.])) == 1
    assert len(searcher.hybrid_search('anchor', [1., 0., 0.])) == 2
    assert len(reranker.calls) == 2, 'one consistent snapshot and native pass per call during ongoing writes'


def test_first_stage_key_requires_a_known_revision_and_preserves_filter_types():
    from daecore.retrieval.candidate_cache import first_stage_key

    def key(revision, value=None):
        return first_stage_key(None, [('anchor', [1., 0., 0.])], ChunkSelection('c.id=?', (value,)),
                               watermark=3, lexical_revision=9, canonical_revision=revision, profile={'depth': 50})[1:]

    assert key(7)[1:] == ((3, 9), 7) and key(0)[1:] == ((3, 9), 0)
    assert key(7)[0] == key(0)[0], 'the revision orders versions of the same identity'
    for unknown in (None, 'rev-a', -1, True):
        with pytest.raises(ValueError, match='known canonical memory revision'):
            key(unknown)
    assert len({key(0, value) for value in (None, 'None', 1, '1', b'1', 1.0, True)}) == 7
    assert key(0, b'1') == key(0, memoryview(b'1'))
    with pytest.raises(TypeError, match='SQLite scalar'):
        key(0, object())


def test_sqlite_parameter_types_cannot_share_candidates(native_text_searcher):
    searcher = native_text_searcher
    _put(searcher, 'a.md', 'anchor numeric filter', workspace='a')
    _put(searcher, 'b.md', 'anchor text filter', workspace='b')
    predicate = "c.workspace_id=CASE WHEN typeof(?)='integer' THEN 'a' ELSE 'b' END"
    for value, expected in ((1, 'anchor numeric filter'), ('1', 'anchor text filter'), (1, 'anchor numeric filter')):
        selected = ChunkSelection.corpus() & ChunkSelection(predicate, (value,))
        assert [row['text'] for row in _search(searcher, selection=selected)] == [expected]


def test_a_first_stage_hit_reports_no_stage_compute(native_text_searcher, _fresh_first_stage):
    searcher = native_text_searcher
    _put(searcher, 'a.md', 'anchor passage', vector=(1., 0., 0.))
    cold = _search(searcher).stages
    warm = _search(searcher).stages
    assert cold['first_stage_cached'] is False and warm['first_stage_cached'] is True
    timed = [name for name in cold if name.endswith('_ms') and isinstance(cold[name], int | float)]
    assert timed and not any(name in warm for name in timed), 'a hit did no first-stage work, so it reports no time'
    assert isinstance(cold['population'], int) and isinstance(cold['head'], int)
    assert (warm['population'], warm['head']) == (cold['population'], cold['head'])


def test_pair_score_stats_report_the_pairs_served_from_cache():
    cache, reranker = RerankScoreCache(), _Reranker()
    pairs = [('h1', 'one'), ('h2', 'three')]
    stats = {}
    cache.scores(reranker, 'query', pairs, stats=stats)
    assert stats['cached_pairs'] == 0
    cache.scores(reranker, 'query', [*pairs, ('h3', 'seven')], stats=stats)
    assert stats['cached_pairs'] == 0, 'a partial hit is scored together, not served from cache'
    cache.scores(reranker, 'query', [*pairs, ('h3', 'seven')], stats=stats)
    assert stats['cached_pairs'] == 3
    RerankScoreCache(capacity=0).scores(reranker, 'query', pairs, stats=stats)
    assert stats['cached_pairs'] == 0
