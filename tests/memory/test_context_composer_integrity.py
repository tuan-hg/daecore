"""Optional presentation cannot change or displace selected evidence."""
from daecore.retrieval import context_composer as composer
from tests._helpers.evidence_ids import evt_ref, mem_ref


def test_additive_annotations_do_not_claim_a_conflict():
    assert composer._inspection_hints([{
        'memory_id': mem_ref('annotated'),
        'annotations_summary': [{'content': 'Related context.', 'event_id': evt_ref('note')}],
    }]) == []


def test_correction_lineage_still_requests_inspection():
    reference = mem_ref('winner')
    assert composer._inspection_hints([{
        'memory_id': reference,
        'correction': {'corrected_memory_id': mem_ref('previous')},
    }]) == [{'memory_id': reference, 'reason': composer.HINT_CORRECTION_LINEAGE}]


def test_optional_presentation_overflow_preserves_every_selected_passage(monkeypatch):
    monkeypatch.setattr(composer, 'PRESENTATION_BUDGET_CHARS', 1000)
    items = [{'memory_id': mem_ref(str(i)), 'kind': 'owned_memory', 'origin': 'authored',
              'channel': 'generated_memory', 'text': f'exact evidence {i}',
              'usefulness_probability': .8, 'selection_confident': True,
              'correction': {'corrected_memory_id': mem_ref(f'previous-{i}')},
              'lifecycle': {'effective_tier': 'long', 'attention': 'active', 'tier_mode': 'auto'}}
             for i in range(20)]
    bundle = composer.compose_context_bundle('q' * 4000, items, selection={
        'policy': 'usefulness-prefix', 'status': 'confident', 'depth': 20,
        'calibration_id': 'a' * 64, 'utility': 11.0,
    })
    assert [item['excerpt'] for item in bundle['items']] == [item['text'] for item in items]
    assert bundle['budget']['presentation_chars_used'] <= 1000
    assert bundle['budget']['presentation_omitted']
    assert len(bundle['display_query']) <= 502
