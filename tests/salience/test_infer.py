"""Stage 2 Infer — retrieve over both surfaces, normalize, OCI-rank."""
from __future__ import annotations

from daecore.memory.schema import MemoryRecord, MemoryTier
from daecore.salience.infer import infer_candidates
from daecore.salience.situation import SituationVector


def _rec(rid, *, content='c', epistemic_class=None, zone='unanchored',
         code_anchors=None, action_vector=None) -> MemoryRecord:
    return MemoryRecord(
        id=rid, content=content, tier=next(iter(MemoryTier)),
        epistemic_class=epistemic_class, zone=zone,
        code_anchors=list(code_anchors or []), action_vector=action_vector,
    )


class _FakeBackend:
    def __init__(self, *, items=None, records=None, corpus=None):
        self._items = items or []
        self._records = records or {}
        self._corpus = corpus or []

    def memory_items(self, query, *, limit):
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
