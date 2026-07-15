"""Stage 2 Infer — retrieve over both surfaces, normalize, OCI-rank."""
from __future__ import annotations

from daecore.memory.schema import MemoryRecord, MemoryTier
from daecore.salience.infer import infer_candidates
from daecore.salience.situation import SituationVector


def _rec(rid, *, content='c', epistemic_class=None, zone='unanchored',
         code_anchors=None, action_vector=None, metadata=None) -> MemoryRecord:
    return MemoryRecord(
        id=rid, content=content, tier=next(iter(MemoryTier)),
        epistemic_class=epistemic_class, zone=zone,
        code_anchors=list(code_anchors or []), action_vector=action_vector,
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
    rec = _rec('m1', content='gen lesson', epistemic_class='canonical', zone='payments')
    backend = _FakeBackend(
        items=[{'memory_id': 'm1', 'composite_score': 0.8}],
        records={'m1': rec},
        corpus=[{'chunk_id': 'c1', 'text': 'corpus doc', 'score': 0.6}],
    )
    out = infer_candidates(SituationVector(prompt='refund', zone='payments'), backend)
    assert len(out) == 2
    assert {c.source for c in out} == {'generated_memory', 'canonical_corpus'}
    gen = next(c for c in out if c.source == 'generated_memory')
    assert gen.content == 'gen lesson' and gen.epistemic_class == 'canonical'
    corp = next(c for c in out if c.source == 'canonical_corpus')
    assert corp.epistemic_class == 'canonical' and corp.zone == 'unanchored'


def test_infer_empty_prompt_returns_empty():
    backend = _FakeBackend(items=[{'memory_id': 'm1', 'composite_score': 0.5}], records={'m1': _rec('m1')})
    assert infer_candidates(SituationVector(prompt='   '), backend) == []


def test_infer_skips_items_without_a_record():
    backend = _FakeBackend(items=[{'memory_id': 'ghost', 'composite_score': 0.5}], records={})
    assert infer_candidates(SituationVector(prompt='x'), backend) == []


def test_infer_preserves_raw_scores_and_orders_by_bias():
    # OCI bias drives the ORDER, but each candidate keeps its RAW relevance score
    # (not the min-max-normalized ranking artifact).
    rec = _rec('m1', content='zone match', epistemic_class='canonical', zone='payments')
    backend = _FakeBackend(
        items=[{'memory_id': 'm1', 'composite_score': 0.5}],
        records={'m1': rec},
        corpus=[{'chunk_id': 'c1', 'text': 'top base', 'score': 1.0}],
    )
    out = infer_candidates(SituationVector(prompt='x', zone='payments'), backend)
    gen = next(c for c in out if c.source == 'generated_memory')
    corp = next(c for c in out if c.source == 'canonical_corpus')
    assert gen.score == 0.5          # raw relevance preserved, not inflated by ranking
    assert corp.score == 1.0         # raw relevance preserved
    assert out[0].source == 'canonical_corpus'  # OCI order: bounded bias keeps top base first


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
    # firing candidate, regardless of pedigree class or score. Withheld upstream of
    # the gate, so it cannot reach the pre-attentive surface or inflate corroboration.
    flagged = _rec('m1', content='flagged note', epistemic_class='agent_authored',
                   metadata={'scanner_flagged': True})
    backend = _FakeBackend(
        items=[{'memory_id': 'm1', 'composite_score': 0.9}],
        records={'m1': flagged},
    )
    assert infer_candidates(SituationVector(prompt='x'), backend) == []


def test_infer_admits_unflagged_record_alongside_flagged():
    # Record-scoped, not a blanket drop: a clean record on the same surface still
    # becomes a candidate while only the flagged one is withheld (even though the
    # flagged record carries the higher score).
    clean = _rec('ok', content='clean note', epistemic_class='agent_authored')
    flagged = _rec('bad', content='flagged note', epistemic_class='agent_authored',
                   metadata={'scanner_flagged': True})
    backend = _FakeBackend(
        items=[{'memory_id': 'ok', 'composite_score': 0.8},
               {'memory_id': 'bad', 'composite_score': 0.9}],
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
    # SituationVector.cwd exists precisely so the firing path can resolve
    # [scope].mode containment request-scoped; infer must hand it to the
    # backend on every evaluation.
    backend = _CwdProbeBackend()
    infer_candidates(
        SituationVector(prompt='refund', cwd='C:/repo/alpha'), backend,
    )
    assert backend.seen_cwd == ['C:/repo/alpha']


def test_daemon_backend_resolves_containment_from_the_request_cwd(monkeypatch):
    from types import SimpleNamespace

    import daecore.retrieval.context_composer as composer
    import daecore.server as srv
    from daecore.salience.infer import DaemonRetrievalBackend

    captured = {}

    def fake_retrieve(store, query, *, limit, workspace_filter=None, **_kw):
        captured['filter'] = workspace_filter
        return {'items': []}

    monkeypatch.setattr(composer, 'retrieve_memory_context', fake_retrieve)
    monkeypatch.setattr(
        srv, '_resolve_active_workspace',
        lambda cwd=None: 'ws-a' if cwd == 'C:/repo/alpha' else None,
    )
    config = SimpleNamespace(scope=SimpleNamespace(mode='strict'))
    backend = DaemonRetrievalBackend(config, store=object())

    backend.memory_items('q', limit=5, cwd='C:/repo/alpha')
    assert captured['filter'] == frozenset({'ws-a'})

    # Strict mode with no resolvable workspace admits nothing (fail closed) --
    # the shared active pointer of another session never leaks in.
    backend.memory_items('q', limit=5, cwd=None)
    assert captured['filter'] == frozenset()


def test_daemon_backend_applies_no_filter_under_all_mode(monkeypatch):
    from types import SimpleNamespace

    import daecore.retrieval.context_composer as composer
    from daecore.salience.infer import DaemonRetrievalBackend

    captured = {}

    def fake_retrieve(store, query, *, limit, workspace_filter=None, **_kw):
        captured['filter'] = workspace_filter
        return {'items': []}

    monkeypatch.setattr(composer, 'retrieve_memory_context', fake_retrieve)
    config = SimpleNamespace(scope=SimpleNamespace(mode='all'))
    backend = DaemonRetrievalBackend(config, store=object())
    backend.memory_items('q', limit=5, cwd='C:/repo/alpha')
    assert captured['filter'] is None
