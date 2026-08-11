"""Stage 2 Infer — retrieve over both surfaces, normalize, OCI-rank."""
from __future__ import annotations

from daecore.salience.infer import infer_candidates
from daecore.salience.situation import SituationVector
from tests._helpers.records import make_record


def _rec(rid, *, content='c', zone='unanchored', code_anchors=None,
         metadata=None):
    return make_record(
        content, id=rid, zone=zone,
        code_anchors=list(code_anchors or []),
        metadata=dict(metadata or {}),
    )


class _FakeBackend:
    def __init__(self, *, items=None, records=None, corpus=None):
        self._items = items or []
        self._records = records or {}
        self._corpus = corpus or []

    def memory_items(self, query, *, limit, cwd=None):
        return self._items[:limit]

    def load_record(self, memory_id):
        return self._records.get(memory_id)

    def corpus_hits(self, query, *, limit):
        return self._corpus[:limit]


def test_infer_normalizes_both_surfaces():
    rec = _rec('m1', content='gen lesson', zone='payments')
    backend = _FakeBackend(
        items=[{'memory_id': 'm1', 'score': 0.8}],
        records={'m1': rec},
        corpus=[{'chunk_id': 'c1', 'text': 'corpus doc', 'score': 0.6}],
    )
    out = infer_candidates(SituationVector(prompt='refund', zone='payments'), backend)
    assert len(out) == 2
    assert {c.source for c in out} == {'generated_memory', 'corpus'}
    gen = next(c for c in out if c.source == 'generated_memory')
    assert gen.content == 'gen lesson' and gen.zone == 'payments'
    assert gen.origin == 'authored' and gen.standing == 'provisional'
    assert gen.attention == 'established'
    corp = next(c for c in out if c.source == 'corpus')
    # An unstamped corpus hit resolves to the declared entry channel.
    assert corp.origin == 'declared' and corp.standing == 'canonical'
    assert corp.attention is None and corp.zone == 'unanchored'


def test_infer_empty_prompt_returns_empty():
    backend = _FakeBackend(items=[{'memory_id': 'm1', 'score': 0.5}], records={'m1': _rec('m1')})
    assert infer_candidates(SituationVector(prompt='   '), backend) == []


def test_infer_skips_items_without_a_record():
    backend = _FakeBackend(items=[{'memory_id': 'ghost', 'score': 0.5}], records={})
    assert infer_candidates(SituationVector(prompt='x'), backend) == []


def test_infer_preserves_raw_scores_and_orders_by_bias():
    # OCI bias drives the ORDER, but each candidate keeps its RAW relevance score
    # (not the min-max-normalized ranking artifact).
    rec = _rec('m1', content='zone match', zone='payments')
    backend = _FakeBackend(
        items=[{'memory_id': 'm1', 'score': 0.5}],
        records={'m1': rec},
        corpus=[{'chunk_id': 'c1', 'text': 'top base', 'score': 1.0}],
    )
    out = infer_candidates(SituationVector(prompt='x', zone='payments'), backend)
    gen = next(c for c in out if c.source == 'generated_memory')
    corp = next(c for c in out if c.source == 'corpus')
    assert gen.score == 0.5          # raw relevance preserved, not inflated by ranking
    assert corp.score == 1.0         # raw relevance preserved
    assert out[0].source == 'corpus'  # OCI order: bounded bias keeps top base first


def test_infer_single_candidate_keeps_raw_low_score():
    # A lone low-confidence hit must NOT be inflated to 1.0 by min-max ranking
    # (which would corrupt the gate's relevance threshold under sparse retrieval).
    backend = _FakeBackend(corpus=[{'chunk_id': 'c1', 'text': 'lone weak hit', 'score': 0.12}])
    out = infer_candidates(SituationVector(prompt='x'), backend)
    assert len(out) == 1
    assert out[0].score == 0.12


def test_infer_no_results_returns_empty():
    assert infer_candidates(SituationVector(prompt='x'), _FakeBackend()) == []


def test_infer_withholds_scanner_flagged_record_from_firing():
    # Membrane: a scanner-flagged memory record is INERT — it must never become a
    # firing candidate, regardless of provenance or score. Withheld upstream of
    # the gate, so it cannot reach the pre-attentive surface or inflate corroboration.
    flagged = _rec('m1', content='flagged note',
                   metadata={'scanner_flagged': True})
    backend = _FakeBackend(
        items=[{'memory_id': 'm1', 'score': 0.9}],
        records={'m1': flagged},
    )
    assert infer_candidates(SituationVector(prompt='x'), backend) == []


def test_infer_admits_unflagged_record_alongside_flagged():
    # Record-scoped, not a blanket drop: a clean record on the same surface still
    # becomes a candidate while only the flagged one is withheld (even though the
    # flagged record carries the higher score).
    clean = _rec('ok', content='clean note')
    flagged = _rec('bad', content='flagged note',
                   metadata={'scanner_flagged': True})
    backend = _FakeBackend(
        items=[{'memory_id': 'ok', 'score': 0.8},
               {'memory_id': 'bad', 'score': 0.9}],
        records={'ok': clean, 'bad': flagged},
    )
    out = infer_candidates(SituationVector(prompt='x'), backend)
    assert [c.id for c in out] == ['ok']


class _CwdProbeBackend(_FakeBackend):
    """Records the cwd each memory_items call received."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.seen_cwd = []

    def memory_items(self, query, *, limit, cwd=None):
        self.seen_cwd.append(cwd)
        return super().memory_items(query, limit=limit, cwd=cwd)


def test_infer_threads_the_situations_cwd_into_memory_retrieval():
    # The port retains cwd for request provenance and backend compatibility;
    # memory membership itself is installation-global.
    backend = _CwdProbeBackend()
    infer_candidates(
        SituationVector(prompt='refund', cwd='C:/repo/alpha'), backend,
    )
    assert backend.seen_cwd == ['C:/repo/alpha']


def test_daemon_backend_never_passes_a_workspace_filter(monkeypatch):
    from types import SimpleNamespace

    import daecore.retrieval.context_composer as composer
    from daecore.salience.infer import DaemonRetrievalBackend

    captured = {}

    def fake_retrieve(store, query, *, limit, **kwargs):
        captured['kwargs'] = kwargs
        return {'items': []}

    monkeypatch.setattr(composer, 'retrieve_memory_context', fake_retrieve)
    config = SimpleNamespace()
    backend = DaemonRetrievalBackend(config, store=object())

    backend.memory_items('q', limit=5, cwd='C:/repo/alpha')
    assert 'workspace_filter' not in captured['kwargs']


def test_daemon_backend_inference_never_activates(monkeypatch):
    # Salience inference is retrieval, not delivery — the backend passes ONLY
    # the retrieval inputs and explicitly excludes candidate-attention records,
    # so an unproven record never reaches the proactive ranking surface and
    # attention / evidence-ledger state remains untouched.
    # The retrieval composer carries no activation channel at all; the
    # real-store test below verifies the neutrality end-to-end.
    from types import SimpleNamespace

    import daecore.retrieval.context_composer as composer
    from daecore.salience.infer import DaemonRetrievalBackend

    captured = {}

    def fake_retrieve(store, query, *, limit, **kwargs):
        captured['kwargs'] = kwargs
        return {'items': []}

    monkeypatch.setattr(composer, 'retrieve_memory_context', fake_retrieve)
    backend = DaemonRetrievalBackend(SimpleNamespace(), store=object())
    backend.memory_items('q', limit=5)
    assert set(captured['kwargs']) == {
        'searcher', 'query_embedding', 'include_candidates',
    }
    assert captured['kwargs']['include_candidates'] is False


def test_daemon_backend_activation_free_on_a_real_store(tmp_path, canonical_store_authority):
    # Activation-neutrality end-to-end against a real MemoryStore: retrieving through the salience
    # backend leaves recall_count / distinct-query promotion evidence unchanged
    # (gated, computed-only, and monitor-only candidates never look delivered).
    from types import SimpleNamespace

    from daecore.memory import MemoryEventType
    from daecore.memory.store import MemoryStore
    from daecore.salience.infer import DaemonRetrievalBackend

    store = MemoryStore(SimpleNamespace(repo_root=tmp_path))
    record = store.remember('Ledger postings must use Decimal precision.')
    # VALIDATED is an operator-attributed event on the current store.
    store.activate(record.id, MemoryEventType.VALIDATED, operator_attributed=True)
    before = store.get(record.id)

    backend = DaemonRetrievalBackend(SimpleNamespace(), store=store)
    items = backend.memory_items('ledger decimal precision', limit=5)
    assert any(item['memory_id'] == record.id for item in items)

    after = store.get(record.id)
    assert after.recall_count == before.recall_count
    assert after.distinct_recall_queries == before.distinct_recall_queries


def test_daemon_backend_uses_injected_searcher_and_embedder(monkeypatch):
    # The daemon injects its shared searcher/embedding singletons so
    # the salience memory channel runs the same rank-preserving hybrid path as
    # reactive recall; the embedder receives the query.
    from types import SimpleNamespace

    import daecore.retrieval.context_composer as composer
    from daecore.salience.infer import DaemonRetrievalBackend

    captured = {}
    sentinel_searcher = object()

    def fake_retrieve(store, query, *, limit, **kwargs):
        captured['kwargs'] = kwargs
        return {'items': [], 'degraded': False, 'degradation_reason': None}

    monkeypatch.setattr(composer, 'retrieve_memory_context', fake_retrieve)
    backend = DaemonRetrievalBackend(
        SimpleNamespace(), store=object(),
        searcher_provider=lambda: sentinel_searcher,
        embed_provider=lambda q: [0.5, float(len(q))],
    )
    backend.memory_items('refund policy', limit=5)
    assert captured['kwargs']['searcher'] is sentinel_searcher
    assert captured['kwargs']['query_embedding'] == [0.5, float(len('refund policy'))]
    assert backend.memory_pipeline_degraded() is False


def test_daemon_backend_labels_forced_fallback(monkeypatch):
    # Without providers (or when they fail) the channel degrades to the labeled
    # lexical fallback and the backend reports it instead of silently changing
    # score meaning.
    from types import SimpleNamespace

    import daecore.retrieval.context_composer as composer
    from daecore.salience.infer import DaemonRetrievalBackend

    def fake_retrieve(store, query, *, limit, **kwargs):
        assert kwargs['searcher'] is None
        return {'items': [], 'degraded': True,
                'degradation_reason': 'searcher_unavailable'}

    monkeypatch.setattr(composer, 'retrieve_memory_context', fake_retrieve)
    backend = DaemonRetrievalBackend(SimpleNamespace(), store=object())
    backend.memory_items('q', limit=5)
    assert backend.memory_pipeline_degraded() is True


def test_infer_lexical_fallback_items_contribute_no_candidate():
    # Degradation identity: a lexically-scored memory item is availability
    # behavior for explicit reactive recall only — it must not become a
    # proactive candidate (its score can never be honestly thresholded).
    rec = _rec('m1', content='lexically recalled note')
    backend = _FakeBackend(
        items=[{'memory_id': 'm1', 'score': 2.4, 'score_kind': 'lexical_overlap'}],
        records={'m1': rec},
    )
    assert infer_candidates(SituationVector(prompt='x'), backend) == []


def test_infer_threads_score_kind_onto_candidates():
    rec = _rec('m1', content='hybrid note')
    backend = _FakeBackend(
        items=[{'memory_id': 'm1', 'score': 0.7, 'score_kind': 'hybrid_fused'}],
        records={'m1': rec},
        corpus=[{'chunk_id': 'c1', 'text': 'corpus doc', 'score': 0.6}],
    )
    out = infer_candidates(SituationVector(prompt='x'), backend)
    gen = next(c for c in out if c.source == 'generated_memory')
    corp = next(c for c in out if c.source == 'corpus')
    assert gen.score_kind == 'hybrid_fused' and gen.score == 0.7
    assert corp.score_kind == 'corpus_fused'


def test_daemon_backend_reports_corpus_workspace_unresolved(monkeypatch):
    # corpus_hits never threads a request cwd (the cwd=None contract), so this
    # mirrors the cold-CLI resolution: no active pointer -> unresolved.
    from types import SimpleNamespace

    import daecore.server as srv
    from daecore.salience.infer import DaemonRetrievalBackend

    monkeypatch.setattr(srv, '_get_config', lambda: SimpleNamespace(
        is_global=True, cross_workspace=SimpleNamespace(default='active'),
    ))
    monkeypatch.setattr(srv, '_resolve_active_workspace', lambda cwd=None: None)

    backend = DaemonRetrievalBackend(SimpleNamespace(), store=object())
    assert backend.corpus_workspace_unresolved() is True


def test_daemon_backend_reports_resolved_when_active_workspace_set(monkeypatch):
    from types import SimpleNamespace

    import daecore.server as srv
    from daecore.salience.infer import DaemonRetrievalBackend

    monkeypatch.setattr(srv, '_get_config', lambda: SimpleNamespace(
        is_global=True, cross_workspace=SimpleNamespace(default='active'),
    ))
    monkeypatch.setattr(srv, '_resolve_active_workspace', lambda cwd=None: 'ws-a')

    backend = DaemonRetrievalBackend(SimpleNamespace(), store=object())
    assert backend.corpus_workspace_unresolved() is False


def test_daemon_backend_merged_posture_never_unresolved(monkeypatch):
    # The 'all'/'global' postures resolve to an explicit merged corpus, never
    # 'unresolved' — only the default 'active' posture can fail-closed empty.
    from types import SimpleNamespace

    import daecore.server as srv
    from daecore.salience.infer import DaemonRetrievalBackend

    monkeypatch.setattr(srv, '_get_config', lambda: SimpleNamespace(
        is_global=True, cross_workspace=SimpleNamespace(default='all'),
    ))
    monkeypatch.setattr(
        srv, '_resolve_active_workspace',
        lambda cwd=None: (_ for _ in ()).throw(AssertionError('must not resolve under all')),
    )

    backend = DaemonRetrievalBackend(SimpleNamespace(), store=object())
    assert backend.corpus_workspace_unresolved() is False


def test_daemon_backend_reads_the_live_config_singleton_not_construction_snapshot(monkeypatch):
    # corpus_hits resolves via _s._get_config() (the live singleton), not the
    # config captured at construction — so the audit signal must track the SAME
    # source, or it could misreport relative to what corpus_hits actually saw.
    from types import SimpleNamespace

    import daecore.server as srv
    from daecore.salience.infer import DaemonRetrievalBackend

    stale_config = SimpleNamespace(
        is_global=True, cross_workspace=SimpleNamespace(default='all'),
    )
    live_config = SimpleNamespace(
        is_global=True, cross_workspace=SimpleNamespace(default='active'),
    )
    monkeypatch.setattr(srv, '_get_config', lambda: live_config)
    monkeypatch.setattr(srv, '_resolve_active_workspace', lambda cwd=None: None)

    backend = DaemonRetrievalBackend(stale_config, store=object())
    # If this read `self._config` (stale, 'all' posture) it would report False.
    assert backend.corpus_workspace_unresolved() is True
