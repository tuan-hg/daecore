"""Unified SalienceCandidate normalization (both durable-memory surfaces)."""
from __future__ import annotations

from datetime import UTC, datetime

from daecore.memory.schema import MemoryRecord, MemoryTier
from daecore.salience.candidate import SalienceCandidate


def test_from_record_maps_all_fields():
    now = datetime.now(UTC)
    rec = MemoryRecord(
        id='m1', content='a lesson', tier=next(iter(MemoryTier)),
        epistemic_class='confirmed', validation_status='empirically_validated',
        action_vector='guard', zone='payments',
        code_anchors=[{'file_path_pattern': 'pay.py', 'symbol_name': 'charge'}],
        valid_at=now, linked_memory_ids=['m2'], evidence={'derived_from': 'm9'},
        workspace_id='ws-proj-a',
    )
    c = SalienceCandidate.from_record(rec, score=0.7)
    assert c.id == 'm1'
    assert c.content == 'a lesson'
    assert c.score == 0.7
    assert c.source == 'generated_memory'
    assert c.epistemic_class == 'confirmed'
    assert c.validation_status == 'empirically_validated'
    assert c.action_vector == 'guard'
    assert c.zone == 'payments'
    assert c.code_anchors == ({'file_path_pattern': 'pay.py', 'symbol_name': 'charge'},)
    assert c.valid_at == now
    assert c.linked_memory_ids == ('m2',)
    assert c.evidence == {'derived_from': 'm9'}
    assert c.workspace_id == 'ws-proj-a'


def test_from_corpus_hit_injects_canonical_pedigree_and_null_coords():
    c = SalienceCandidate.from_corpus_hit({
        'chunk_id': 'c1', 'text': 'canonical doc', 'score': 0.55,
        'evidence': {'retrieval_pipeline': 'hybrid'},
    })
    assert c.id == 'c1'
    assert c.content == 'canonical doc'
    assert c.score == 0.55
    assert c.source == 'canonical_corpus'
    assert c.epistemic_class == 'canonical'   # no authority → canonical default
    assert c.validation_status == 'canonical'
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


def test_epistemic_class_for_authority_bridge():
    from daecore.memory.coordinates import epistemic_class_for_authority
    assert epistemic_class_for_authority('canonical') == 'canonical'
    assert epistemic_class_for_authority('local') == 'imported'
    assert epistemic_class_for_authority('imported') == 'imported'
    assert epistemic_class_for_authority(None) == 'canonical'   # unstamped defaults to canonical
    # Fail-closed: an unrecognized non-None authority stays OUT of the floor.
    assert epistemic_class_for_authority('bogus') == 'imported'


def test_from_corpus_hit_local_authority_bridges_to_imported():
    c = SalienceCandidate.from_corpus_hit({
        'chunk_id': 'rfc1', 'text': 'a local RFC draft', 'score': 0.4,
        'authority': 'local', 'action_vector': 'recommend',
    })
    assert c.epistemic_class == 'imported'       # local-root → imported (not canonical)
    assert c.validation_status == 'unverified'
    assert c.action_vector == 'recommend'        # carried from the stamped facet


def test_local_corpus_hit_is_outside_salience_floor():
    # Pedigree-floor regression: a local-root CORPUS chunk must NOT fire pre-attentively (it is
    # imported-class but corpus-sourced), while a canonical one still does. A native
    # imported MEMORY (imported-class, memory-record source) DOES clear the floor:
    # both are epistemic_class='imported', and the source tag is what separates them.
    from daecore.memory.coordinates import EpistemicClass
    from daecore.salience.gate import _passes_floor
    local = SalienceCandidate.from_corpus_hit({'chunk_id': 'r', 'text': 'x', 'authority': 'local'})
    canon = SalienceCandidate.from_corpus_hit({'chunk_id': 'c', 'text': 'y', 'authority': 'canonical'})
    imported_memory = SalienceCandidate(
        id='m', content='imported note', score=0.9, source='generated_memory',
        epistemic_class=EpistemicClass.IMPORTED.value, validation_status='unverified',
        action_vector=None,
    )
    assert local.epistemic_class == EpistemicClass.IMPORTED.value
    assert not _passes_floor(local)        # local-root corpus draft: never pushed
    assert _passes_floor(canon)            # canonical corpus: floor-eligible
    assert _passes_floor(imported_memory)  # native imported MEMORY: floor-eligible
