"""Focus is a bounded reading map, never another ranking or inference pass."""
import copy
import json
from types import SimpleNamespace

import pytest
from pydantic import TypeAdapter

from daecore.inference.classifier import CLASSIFIER_BUNDLE
from daecore.retrieval.context_composer import compose_context_bundle, render_context_bundle
from daecore.retrieval.presentation import (
    FOCUS_VALUES,
    PresentedEvidence,
    focus_coverage,
    focus_map,
    strict_roles,
)
from daecore.server.packets import RECALL_PACKET_BUDGET_CHARS, recall_packet
from tests._helpers.evidence_ids import corp_ref, mem_ref


def atom(i, *roles):
    return {
        'chunk_id': corp_ref(str(i)), 'channel': 'corpus', 'kind': 'source_projection',
        'text': f'Exact evidence {i}.\n\nUnchanged wording.', 'source_path': 'docs/source.md',
        'section_path': 'Operations / Recovery',
        'facet_posteriors': {role: .99999 if role in roles else .00001 for role in FOCUS_VALUES[1:]},
        'content_types': list(roles) or ['observation'],
        'classifier_version': CLASSIFIER_BUNDLE.classifier_version, 'tau_version': 'recall-leaning',
        'usefulness_probability': .8, 'selection_confident': True,
    }


def compose(items, focus='general'):
    return compose_context_bundle('the question', items, focus=focus,
                                  selection={'status': 'confident', 'depth': len(items)})


def test_focus_maps_point_to_original_positions_and_never_change_evidence():
    items = [atom(1, 'procedure'), atom(2, 'constraint'), atom(3, 'trap', 'mechanism'), atom(4, 'decision')]
    before = copy.deepcopy(items)
    outputs = {focus: compose(items, focus) for focus in FOCUS_VALUES}
    assert outputs['procedure']['focus_map'] == {'procedure': [1], 'constraint': [2], 'trap': [3]}
    assert outputs['mechanism']['focus_map'] == {'mechanism': [3], 'trap': [3]}
    assert outputs['decision']['focus_map'] == {'constraint': [2], 'decision': [4]}
    assert outputs['constraint']['focus_map'] == {'constraint': [2]}
    assert len({render_context_bundle(bundle) for bundle in outputs.values()}) == len(FOCUS_VALUES)
    for bundle in outputs.values():
        assert [item['excerpt'] for item in bundle['items']] == [item['text'] for item in items]
        assert [item['presentation']['rank'] for item in bundle['items']] == [1, 2, 3, 4]
        assert all('roles' not in item['presentation'] for item in bundle['items'])
    assert items == before


@pytest.mark.parametrize('damage', ['missing', 'partial', 'stale', 'nan', 'boolean'])
def test_incomplete_or_unqualified_classifier_evidence_never_becomes_a_label(damage):
    item = atom(1, 'constraint')
    if damage == 'missing':
        item.pop('facet_posteriors')
    elif damage == 'partial':
        item['facet_posteriors'].pop('procedure')
    elif damage == 'stale':
        item['classifier_version'] = 'a different model'
    else:
        item['facet_posteriors']['decision'] = float('nan') if damage == 'nan' else True
    assert strict_roles(item) == []
    rendered = render_context_bundle(compose([item], 'constraint'))
    assert 'coverage is unknown' in rendered
    assert 'Reading map:' not in rendered


def test_historical_focus_uses_returned_versions_not_the_current_head():
    current = atom(1, 'procedure')
    current['historical_versions'] = [atom(2, 'constraint')]
    assert focus_map([current], 'procedure') == {'constraint': [1]}


def test_candidate_coverage_does_not_promote_unreturned_evidence():
    returned, omitted = atom(1, 'mechanism'), atom(2, 'procedure')
    result = focus_coverage([returned], [returned, omitted], 'procedure')
    assert result == {'state': 'outside_returned',
                      'returned': {'total': 1, 'classified': 1, 'strong': 0, 'broad': 0},
                      'candidates': {'total': 2, 'classified': 2, 'strong': 1, 'broad': 1}}
    bundle = compose_context_bundle('q', [returned], selection={'status': 'confident', 'depth': 1},
                                    focus='procedure', candidates=[returned, omitted])
    assert [item['chunk_id'] for item in bundle['items']] == [returned['chunk_id']]
    assert omitted['chunk_id'] not in render_context_bundle(bundle)
    assert 'label alone does not establish relevance' in render_context_bundle(bundle)


def test_broad_threshold_is_disclosed_and_unknown_candidate_coverage_is_omitted():
    item = atom(1, 'procedure')
    item['facet_posteriors']['procedure'] = .3
    result = focus_coverage([item], None, 'procedure')
    assert result['state'] == 'possible'
    assert result['returned']['strong'] == 0 and result['returned']['broad'] == 1
    assert 'candidates' not in result


def test_empty_candidate_labels_do_not_claim_an_empty_population():
    item = atom(1)
    result = focus_coverage([item], [item], 'trap')
    assert result['state'] == 'not_identified' and 'population' not in result
    item['facet_posteriors'] = None
    result = focus_coverage([item], [item], 'trap')
    assert result['state'] == 'unclassified' and result['returned']['classified'] == 0
    assert 'broad' not in result['returned']


def test_optional_fields_are_absent_in_the_published_schema_and_value():
    adapter = TypeAdapter(PresentedEvidence)
    item = {'rank': 1, 'reference': mem_ref('one'), 'kind': 'owned_memory'}
    assert set(adapter.json_schema()['required']) == {'rank', 'reference', 'kind'}
    assert adapter.validate_python(item) == item


def test_twenty_heavy_items_keep_evidence_and_one_reference_each_in_a_bounded_packet():
    items = [atom(i, 'procedure', 'constraint', 'trap') for i in range(20)]
    for item in items:
        item.update(source_path='docs/' + 'long-name/' * 400, section_path='section/' * 400,
                    provenance=[{'id': corp_ref(str(j)), 'source_path': 'other/' * 300} for j in range(8)],
                    provenance_count=100_000)
    bundle = compose(items, 'procedure')
    before = copy.deepcopy(bundle)
    packet = recall_packet(response=SimpleNamespace(notices=[]), bundle=bundle, as_of_status=None, duration_ms=1.)
    encoded = json.dumps(packet, ensure_ascii=False)
    assert len(encoded) <= RECALL_PACKET_BUDGET_CHARS
    assert [item['excerpt'] for item in bundle['items']] == [item['text'] for item in items]
    assert render_context_bundle(bundle).count('inspect_memory(reference)') == 1
    assert all(encoded.count(item['chunk_id']) == 1 for item in items)
    assert all('evidence_id' not in item and 'search_text_id' not in item for item in packet['items'])
    assert 'facet_posteriors' not in encoded and 'provenance' not in encoded and 'classifier' not in encoded
    assert bundle == before


def test_important_warnings_survive_optional_metadata_reduction():
    item = atom(1, 'decision')
    item.update(chunk_id=None, memory_id=mem_ref('corrected'), kind='owned_memory',
                correction={'corrected_memory_id': mem_ref('old')},
                selection_confident=False, usefulness_probability=.749999)
    bundle = compose([item], 'decision')
    shown = bundle['items'][0]['presentation']
    assert shown['corrected'] and shown['best_available']
    text = render_context_bundle(bundle)
    assert 'corrected' in text and 'low relevance confidence' in text
    assert text.count('inspect_memory(reference)') == 1
    assert '0.75' not in text


@pytest.mark.parametrize('focus', FOCUS_VALUES)
def test_presentation_budget_counts_the_actual_rendered_text(focus):
    from daecore.retrieval.context_composer import PRESENTATION_BUDGET_CHARS

    items = [atom(i, *FOCUS_VALUES[1:]) for i in range(20)]
    for item in items:
        item.update(source_path='source/' * 200, section_path='section/' * 150)
    bundle = compose(items, focus)
    actual = len(render_context_bundle(bundle)) - bundle['budget']['evidence_chars_used']
    assert bundle['budget']['presentation_chars_used'] == actual
    assert actual <= PRESENTATION_BUDGET_CHARS
