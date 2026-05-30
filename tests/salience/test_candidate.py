"""Unified SalienceCandidate normalization (both durable-memory surfaces)."""
from __future__ import annotations

from datetime import UTC, datetime

from daecore.memory.schema import MemoryRecord, MemoryTier
from daecore.salience.candidate import SalienceCandidate


def test_from_record_maps_all_fields():
    now = datetime.now(UTC)
    rec = MemoryRecord(
        id='m1', content='a lesson', tier=next(iter(MemoryTier)),
        epistemic_class='user_confirmed', validation_status='empirically_validated',
        action_vector='guard', zone='payments',
        code_anchors=[{'file_path_pattern': 'pay.py', 'symbol_name': 'charge'}],
        valid_at=now, linked_memory_ids=['m2'], evidence={'derived_from': 'm9'},
        scope='proj-a',
    )
    c = SalienceCandidate.from_record(rec, score=0.7)
    assert c.id == 'm1'
    assert c.content == 'a lesson'
    assert c.score == 0.7
    assert c.source == 'generated_memory'
    assert c.epistemic_class == 'user_confirmed'
    assert c.validation_status == 'empirically_validated'
    assert c.action_vector == 'guard'
    assert c.zone == 'payments'
    assert c.code_anchors == ({'file_path_pattern': 'pay.py', 'symbol_name': 'charge'},)
    assert c.valid_at == now
    assert c.linked_memory_ids == ('m2',)
    assert c.evidence == {'derived_from': 'm9'}
    assert c.project_id == 'proj-a'


def test_from_corpus_hit_injects_canonical_pedigree_and_null_coords():
    c = SalienceCandidate.from_corpus_hit({
        'chunk_id': 'c1', 'text': 'canonical doc', 'score': 0.55,
        'evidence': {'retrieval_pipeline': 'hybrid'},
    })
    assert c.id == 'c1'
    assert c.content == 'canonical doc'
    assert c.score == 0.55
    assert c.source == 'canonical_corpus'
    assert c.epistemic_class == 'canonical'   # injected
    assert c.validation_status == 'canonical'  # injected
    assert c.action_vector is None
    assert c.zone == 'unanchored'              # null OCI coords
    assert c.code_anchors == ()
    assert c.valid_at is None and c.invalid_at is None
    assert c.linked_memory_ids == ()
    assert c.evidence == {'retrieval_pipeline': 'hybrid'}


def test_from_corpus_hit_id_fallback_and_empty_content():
    c = SalienceCandidate.from_corpus_hit({'source_path': 'docs/x.md'})
    assert c.id == 'docs/x.md'   # falls back to source_path when no chunk_id
    assert c.content == ''
    assert c.score == 0.0
