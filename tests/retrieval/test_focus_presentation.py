"""Focus is a bounded reading map, never another ranking or inference pass."""
import copy
import json
from types import SimpleNamespace

import pytest
from pydantic import TypeAdapter

from daecore.inference.classifier import CLASSIFIER_BUNDLE
from daecore.retrieval.context_composer import compose_context_bundle
from daecore.retrieval.presentation import (
    FOCUS_VALUES,
    PresentedEvidence,
    focus_coverage,
    focus_map,
    strict_roles,
)
from daecore.server.packets import RECALL_PACKET_BUDGET_CHARS, recall_packet
from tests._helpers.evidence_ids import corp_ref, mem_ref, shown
from tests._helpers.recall_packet import packaged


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
    assert len({json.dumps(packaged(bundle)) for bundle in outputs.values()}) == len(FOCUS_VALUES)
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
    packet = packaged(compose([item], 'constraint'))
    assert packet['focus_coverage']['state'] == 'unclassified'
    assert 'focus_map' not in packet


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
    packet = packaged(bundle)
    assert [row['id'] for row in packet['items']] == [shown(returned['chunk_id'])]
    assert packet['focus_coverage'] == result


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
    item = {'rank': 1, 'id': mem_ref('one')}
    assert set(adapter.json_schema()['required']) == {'rank', 'id'}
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
    metadata = {**packet, 'items': [{**item, 'content': ''} for item in packet['items']]}
    assert len(json.dumps(metadata, ensure_ascii=False)) <= RECALL_PACKET_BUDGET_CHARS
    assert [item['content'] for item in packet['items']] == [item['text'] for item in items]
    assert [item['excerpt'] for item in bundle['items']] == [item['text'] for item in items]
    assert packaged(bundle)['inspection_hint'].count('inspect(id)') == 1
    assert all(encoded.count(item['chunk_id']) == 1 for item in items)
    assert all('evidence_id' not in item and 'search_text_id' not in item for item in packet['items'])
    assert all(not {'facet_posteriors', 'provenance', 'classifier'} & item.keys() for item in packet['items'])
    assert bundle == before


def test_important_warnings_survive_optional_metadata_reduction():
    item = atom(1, 'decision')
    item.update(chunk_id=None, memory_id=mem_ref('corrected'), kind='owned_memory',
                correction={'corrected_memory_id': mem_ref('old'), 'reason': 'The limit changed.'},
                selection_confident=False, usefulness_probability=.749999)
    bundle = compose([item], 'decision')
    presented = bundle['items'][0]['presentation']
    expected = {'replaces': [mem_ref('old')], 'reason': 'The limit changed.'}
    assert presented['correction'] == expected and presented['below_relevance_threshold']
    packet = packaged(bundle)
    assert packet['items'][0]['correction'] == {**expected, 'replaces': [shown(mem_ref('old'))]}
    assert packet['items'][0]['below_relevance_threshold']
    assert packet['inspection_hint'].count('inspect(id)') == 1
    assert 'usefulness_probability' not in packet['items'][0]


@pytest.mark.parametrize('focus', FOCUS_VALUES)
def test_attached_notes_keep_their_text_in_every_focus(focus):
    item = atom(1)
    notes = ['Applies only after startup.\nKeep the previous setting during recovery.',
             'Checked the "fast" path; its limit is unchanged.']
    item.update(chunk_id=None, memory_id=mem_ref('annotated'),
                annotations_summary=[{'content': note, 'event_id': f'evt_{index:064d}',
                                      'at': f'2026-09-0{index + 1}T00:00:00Z'} for index, note in enumerate(notes)])
    packet = packaged(compose([item], focus))
    shown = {'total': 2, 'items': [{'content': notes[1]}, {'content': notes[0]}]}
    assert packet['items'][0]['annotations'] == shown, 'latest change first, whole notes only'
    assert packet['items'][0]['content'] == item['text']
    assert 'correction' not in packet['items'][0]
    assert TypeAdapter(PresentedEvidence).validate_python(
        {key: value for key, value in packet['items'][0].items() if key != 'content'}, strict=True,
    )['annotations'] == shown


def test_passing_items_do_not_carry_a_false_quality_label():
    items = [atom(i, 'decision') for i in range(6)]
    for item in items:
        item.update(selection_confident=True, usefulness_probability=.9)
    packet = packaged(compose(items, 'decision'))
    assert packet['returned'] == 6
    assert all('below_relevance_threshold' not in item and 'best_available' not in item
               for item in packet['items'])


@pytest.mark.parametrize('path', ['docs/two  spaces/\u0111\u01b0\u1eddng.md', 'x' * 160, 'x' * 161])
def test_source_path_is_an_exact_locator_or_omitted(path):
    source = atom(1)
    source['source_path'] = path
    packet = packaged(compose([source], 'general'))
    item = packet['items'][0]
    assert item['content'] == source['text']
    if len(path) <= 160:
        assert item['source_path'] == path
    else:
        assert 'source_path' not in item
        assert item['metadata_omitted']
        assert 'inspect(id)' in packet['inspection_hint']
    assert 'indexed snapshots' in packet['evidence_policy']
    assert 'existing authority' in packet['evidence_policy']


def test_owned_only_recall_does_not_invent_a_source_repair_need():
    owned = atom(1)
    owned.update(chunk_id=None, memory_id=mem_ref('owned-only'), kind='owned_memory',
                 channel='memory', source_path=None)
    packet = packaged(compose([owned], 'general'))
    assert 'verified truth' in packet['evidence_policy']
    assert 'Source excerpts' not in packet['evidence_policy']
    assert packet['items'][0]['content'] == owned['text']


@pytest.mark.parametrize('focus', FOCUS_VALUES)
def test_metadata_budget_counts_the_serialized_package_for_every_focus(focus):
    items = [atom(i, *FOCUS_VALUES[1:]) for i in range(20)]
    for item in items:
        item.update(source_path='source/' * 200, section_path='section/' * 150)
    packet = packaged(compose(items, focus))
    assert [item['content'] for item in packet['items']] == [item['text'] for item in items]
    for item in packet['items']:
        item['content'] = ''
    assert len(json.dumps(packet, ensure_ascii=False)) <= RECALL_PACKET_BUDGET_CHARS
