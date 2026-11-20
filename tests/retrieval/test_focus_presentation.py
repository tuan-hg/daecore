"""Focus is a bounded reading map, never another ranking or inference pass."""
import base64
import copy
import json
from types import SimpleNamespace

import pytest
from pydantic import TypeAdapter

from daecore.classifier.inputs import input_digest
from daecore.classifier.labels import FOCUS_VALUES, strict_roles
from daecore.inference.roles.classifier_artifacts import CLASSIFIER_BUNDLE
from daecore.memory.canonical.database import StoredLabel
from daecore.memory.read_facts import note_facts
from daecore.retrieval.context_composer import RESPONSE_BUDGET_BYTES, compose_context_bundle
from daecore.retrieval.presentation import PresentedEvidence, focus_map
from daecore.server.packets import RECALL_METADATA_TARGET_BYTES, recall_packet, serialized_size
from daecore.server.rendering import EVIDENCE_LINE, SOURCE_EVIDENCE_LINE
from tests._helpers.evidence_ids import corp_ref, mem_ref, shown
from tests._helpers.recall_packet import fuller_reads, packaged, rendered_size


def atom(i, *roles):
    return {
        'chunk_id': corp_ref(str(i)), 'classifier_input_digest': input_digest(str(i)), 'channel': 'corpus', 'kind': 'source_projection',
        'text': f'Exact evidence {i}.\n\nUnchanged wording.', 'source_path': 'docs/source.md',
        'section_path': 'Operations / Recovery',
        'recorded_at': '2026-09-03', 'time_basis': 'dated_in_document',
        'facet_posteriors': {role: .99999 if role in roles else .00001 for role in FOCUS_VALUES[1:]},
        'content_types': list(roles) or ['observation'],
        'classifier_version': CLASSIFIER_BUNDLE.classifier_version, 'tau_version': 'recall-leaning',
        'usefulness_probability': .8, 'selection_confident': True,
    }


def compose(items, focus='general'):
    labels = {item['classifier_input_digest']: StoredLabel(
        tuple(item.get('content_types', ())), item['facet_posteriors'],
        item.get('classifier_version'), item.get('tau_version'))
        for item in items if isinstance(item.get('facet_posteriors'), dict)}
    return compose_context_bundle('the question', items, focus=focus, labels=labels,
                                  selection={'status': 'confident', 'depth': len(items)})


def test_focus_maps_point_to_original_positions_and_never_change_evidence():
    items = [atom(1, 'procedure'), atom(2, 'constraint'), atom(3, 'trap', 'mechanism'), atom(4, 'decision')]
    before = copy.deepcopy(items)
    outputs = {focus: compose(items, focus) for focus in FOCUS_VALUES}
    assert outputs['procedure']['focus_map'] == {'procedure': [1], 'constraint': [2], 'trap': [3]}
    assert outputs['mechanism']['focus_map'] == {'mechanism': [3], 'trap': [3]}
    assert outputs['decision']['focus_map'] == {'constraint': [2], 'decision': [4]}
    assert outputs['constraint']['focus_map'] == {'constraint': [2]}
    packets = {focus: packaged(bundle) for focus, bundle in outputs.items()}
    # Only the focus strength differs: ids, order, words and roles are the same under every focus.
    assert len({json.dumps([{key: value for key, value in item.items() if key != 'focus_strength'}
                            for item in packet['items']]) for packet in packets.values()}) == 1
    assert {focus: [item['rank'] for item in packet['items'] if 'focus_strength' in item]
            for focus, packet in packets.items()} == {
        'general': [], 'decision': [4], 'constraint': [2], 'mechanism': [3], 'procedure': [1], 'trap': [3]}
    assert all('focus_map' not in packet for packet in packets.values())
    for bundle in outputs.values():
        assert [item['excerpt'] for item in bundle['items']] == [item['text'] for item in items]
        assert [item['presentation']['rank'] for item in bundle['items']] == [1, 2, 3, 4]
        assert [item['presentation']['roles'] for item in bundle['items']] == [
            ['procedure'], ['constraint'], ['mechanism', 'trap'], ['decision'],
        ]
    assert items == before


def test_a_focus_strength_needs_the_broader_label_not_only_the_strict_role():
    item = atom(1, 'decision')
    item['content_types'] = ['constraint']
    presented = packaged(compose([item], 'decision'))['items'][0]
    assert presented['labels'] == ['decision'] and 'focus_strength' not in presented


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
    # Unknown labels are disclosed as unknown, never as an absent role.
    assert packet['items'][0]['labels'] is None and 'focus_strength' not in packet['items'][0]
    assert 'focus_coverage' not in packet


def test_the_map_reads_only_returned_evidence_and_carries_no_label_accounting():
    returned = atom(1, 'mechanism')
    bundle = compose([returned], 'procedure')
    packet = packaged(bundle)
    assert [row['id'] for row in packet['items']] == [shown(returned['chunk_id'])]
    assert 'focus_map' not in packet and 'focus_coverage' not in packet


def test_a_broader_label_stays_possible_when_an_unlabeled_passage_joins_it():
    broad = atom(1, 'procedure')
    broad['facet_posteriors']['procedure'] = .3  # the stored label, not the strict cut
    assert focus_map([broad], 'procedure') == {'possible': [1]}
    unlabeled = atom(2)
    unlabeled['facet_posteriors'] = None
    # Unknown information never erases the known broader match.
    assert focus_map([broad, unlabeled], 'procedure') == {'possible': [1], 'unlabeled': [2]}
    strict = atom(3, 'procedure')
    assert focus_map([broad, unlabeled, strict], 'procedure') == {
        'possible': [1], 'unlabeled': [2], 'procedure': [3]}
    # Ordinary recall keeps its map to strict roles and corrections.
    assert focus_map([broad, unlabeled, strict], 'general') == {'procedure': [3]}


def test_a_classified_passage_without_the_role_is_neither_possible_nor_unlabeled():
    assert focus_map([atom(1)], 'trap') == {}
    foreign = atom(2, 'trap')
    foreign['classifier_version'] = 'a different model'
    assert focus_map([foreign], 'trap') == {'unlabeled': [1]}


def test_optional_fields_are_absent_in_the_published_schema_and_value():
    adapter = TypeAdapter(PresentedEvidence)
    item = {'rank': 1, 'id': mem_ref('one'), 'roles': None,
            'recorded_at': '2026-09-03', 'time_basis': 'dated_in_document'}
    assert set(adapter.json_schema()['required']) == {'rank', 'id', 'roles', 'recorded_at', 'time_basis'}
    assert adapter.validate_python(item) == item


def test_twenty_heavy_items_keep_evidence_and_one_reference_each_in_a_bounded_packet():
    items = [atom(i, 'procedure', 'constraint', 'trap') for i in range(20)]
    for item in items:
        # A file path is never trimmed, so it is long but real; the heading path is the heavy part.
        item.update(source_path='docs/' + 'long-name/' * 10, section_path='section/' * 400,
                    provenance=[{'id': corp_ref(str(j)), 'source_path': 'other/' * 300} for j in range(8)],
                    provenance_count=100_000)
    bundle = compose(items, 'procedure')
    before = copy.deepcopy(bundle)
    packet = recall_packet(response=SimpleNamespace(notices=[]), bundle=bundle, duration_ms=1.)
    encoded = json.dumps(packet, ensure_ascii=False)
    metadata = {**packet, 'items': [{**item, 'content': ''} for item in packet['items']]}
    assert serialized_size(metadata) <= RECALL_METADATA_TARGET_BYTES
    assert serialized_size(packet) <= RESPONSE_BUDGET_BYTES
    assert all((item['recorded_at'], item['time_basis']) == ('2026-09-03', 'dated_in_document')
               for item in packet['items'])
    assert [item['content'] for item in packet['items']] == [item['text'] for item in items]
    assert [item['excerpt'] for item in bundle['items']] == [item['text'] for item in items]
    assert fuller_reads(packaged(bundle)) == [()]
    assert all(encoded.count(item['chunk_id']) == 1 for item in items)
    assert all('evidence_id' not in item and 'search_text_id' not in item for item in packet['items'])
    assert all(not {'facet_posteriors', 'provenance', 'classifier'} & item.keys() for item in packet['items'])
    assert bundle == before


def test_important_warnings_survive_optional_metadata_reduction():
    from tests._helpers.read_facts import correction_facts

    item = atom(1, 'decision')
    item.update(chunk_id=None, memory_id=mem_ref('corrected'), kind='owned_memory',
                correction=correction_facts(mem_ref('corrected'), [mem_ref('old')], 'The limit changed.'), corrected=True,
                selection_confident=False, usefulness_probability=.749999)
    bundle = compose([item], 'decision')
    presented = bundle['items'][0]['presentation']
    expected = item['correction']
    assert presented['correction'] == expected and presented['below_relevance_threshold']
    packet = packaged(bundle)
    assert packet['items'][0]['correction']['events'][0]['replaces'] == [shown(mem_ref('old'))]
    assert packet['items'][0]['correction']['events'][0]['reason'] == 'The limit changed.'
    assert packet['items'][0]['below_relevance_threshold']
    assert fuller_reads(packet) == [('lineage', 'bodies')]
    assert 'usefulness_probability' not in packet['items'][0]


@pytest.mark.parametrize('focus', FOCUS_VALUES)
def test_attached_notes_keep_their_text_in_every_focus(focus):
    item = atom(1)
    notes = ['Applies only after startup.\nKeep the previous setting during recovery.',
             'Checked the "fast" path; its limit is unchanged.']
    item.update(chunk_id=None, memory_id=mem_ref('annotated'),
                **note_facts([{'content': note, 'note_id': f'note_{index:016d}',
                               'at': f'2026-09-0{index + 1}T00:00:00Z'} for index, note in enumerate(notes)]))
    packet = packaged(compose([item], focus))
    shown = {'total': 2, 'items': [
        {'note_id': 'note_0000000000000001', 'content': notes[1], 'at': '2026-09-02T00:00:00Z'},
        {'note_id': 'note_0000000000000000', 'content': notes[0], 'at': '2026-09-01T00:00:00Z'},
    ]}
    assert packet['items'][0]['annotations'] == shown, 'latest change first, whole notes only'
    assert packet['items'][0]['content'] == item['text']
    assert 'correction' not in packet['items'][0]
    # The reply publishes the internal `roles` as `labels`.
    assert TypeAdapter(PresentedEvidence).validate_python(
        {('roles' if key == 'labels' else key): value
         for key, value in packet['items'][0].items() if key != 'content'}, strict=True,
    )['annotations'] == shown


def test_passing_items_do_not_carry_a_false_quality_label():
    items = [atom(i, 'decision') for i in range(6)]
    for item in items:
        item.update(selection_confident=True, usefulness_probability=.9)
    packet = packaged(compose(items, 'decision'))
    assert packet['returned'] == 6
    assert all('below_relevance_threshold' not in item and 'best_available' not in item
               for item in packet['items'])


@pytest.mark.parametrize('path', ['docs/two  spaces/\u0111\u01b0\u1eddng.md', 'x' * 160, 'x' * 161, 'x' * 400])
def test_source_path_is_an_exact_locator_at_any_length(path):
    source = atom(1)
    source['source_path'] = path
    packet = packaged(compose([source], 'general'))
    item = packet['items'][0]
    assert item['content'] == source['text']
    # Collapsing its spaces or cutting it could name another file, so it is shown as stored.
    assert item['source_path'] == path
    assert 'metadata_omitted' not in item
    assert packet['evidence_policy'] == SOURCE_EVIDENCE_LINE


def test_owned_only_recall_does_not_invent_a_source_repair_need():
    owned = atom(1)
    owned.update(chunk_id=None, memory_id=mem_ref('owned-only'), kind='owned_memory',
                 channel='memory', source_path=None)
    packet = packaged(compose([owned], 'general'))
    assert packet['evidence_policy'] == EVIDENCE_LINE
    assert packet['items'][0]['content'] == owned['text']


@pytest.mark.parametrize('focus', FOCUS_VALUES)
def test_a_memory_shows_its_times_under_every_focus(focus):
    from tests._helpers.read_facts import correction_facts

    replacement, fresh, same_day, same_second = atom(1), atom(2), atom(3), atom(4)
    for item, name in ((replacement, 'replacement'), (fresh, 'fresh'), (same_day, 'same-day'),
                       (same_second, 'same-second')):
        item.update(chunk_id=None, memory_id=mem_ref(name), kind='owned_memory', channel='memory',
                    source_path=None, time_basis='recorded')
    # A rewrite saved on 2026-10-08 whose forgotten original was first recorded in July.
    replacement.update(recorded_at='2026-10-08T02:20:55.371668+00:00', first_recorded_at='2026-07-16T15:52:57.5Z',
                       correction=correction_facts(mem_ref('replacement'), [], 'Commit hashes replaced by dated descriptions.'),
                       corrected=True)
    replacement['correction']['events'][0]['replaced_forgotten'] = 1
    fresh.update(recorded_at='2026-10-15T17:00:00Z', first_recorded_at='2026-10-15T17:00:00Z')
    # A correction made later the same day still shows when the claim was first recorded.
    same_day.update(recorded_at='2026-10-15T18:30:00Z', first_recorded_at='2026-10-15T09:15:00Z')
    same_second.update(recorded_at='2026-10-15T18:30:00.9Z', first_recorded_at='2026-10-15T18:30:00.1Z')
    packet = packaged(compose([replacement, fresh, same_day, same_second, atom(5)], focus))
    rewritten, saved, corrected, instant, source = packet['items']
    # UTC to the second: the stored time with its fraction cut.
    assert (rewritten['recorded_at'], rewritten['first_recorded_at']) == ('2026-10-08T02:20:55Z',
                                                                          '2026-07-16T15:52:57Z')
    assert saved['recorded_at'] == '2026-10-15T17:00:00Z' and 'first_recorded_at' not in saved
    assert (corrected['recorded_at'], corrected['first_recorded_at']) == ('2026-10-15T18:30:00Z',
                                                                          '2026-10-15T09:15:00Z')
    assert instant['recorded_at'] == '2026-10-15T18:30:00Z' and 'first_recorded_at' not in instant
    assert source['recorded_at'] == '2026-09-03' and source['time_basis'] == 'dated_in_document'


@pytest.mark.parametrize('metadata_budget', [0, 256, 1024])
def test_a_tight_budget_keeps_both_saved_and_first_recorded_dates(monkeypatch, metadata_budget):
    items = []
    for i in range(20):
        item = atom(i)
        item.update(chunk_id=None, memory_id=mem_ref(str(i)), kind='owned_memory', channel='memory',
                    recorded_at='2026-10-08T00:00:00Z', time_basis='recorded', first_recorded_at='2026-07-16T00:00:00Z')
        items.append(item)
    bundle = compose(items)
    monkeypatch.setattr('daecore.server.packet_contracts.RECALL_METADATA_TARGET_BYTES', metadata_budget)
    packet = packaged(copy.deepcopy(bundle))
    assert [item['id'] for item in packet['items']] == [shown(mem_ref(str(i))) for i in range(20)]
    assert all((item['recorded_at'], item['time_basis'], item['first_recorded_at']) ==
               ('2026-10-08T00:00:00Z', 'recorded', '2026-07-16T00:00:00Z') for item in packet['items'])


@pytest.mark.parametrize('focus', FOCUS_VALUES)
def test_metadata_budget_counts_the_serialized_package_for_every_focus(focus):
    items = [atom(i, *FOCUS_VALUES[1:]) for i in range(20)]
    for item in items:
        # The heading path is what the fit can remove; a file path stays whole.
        item.update(source_path='source/' * 10, section_path='section/' * 150)
    packet = packaged(compose(items, focus))
    assert [item['content'] for item in packet['items']] == [item['text'] for item in items]
    for item in packet['items']:
        item['content'] = ''
    assert rendered_size(packet) <= RECALL_METADATA_TARGET_BYTES


def test_origin_attribution_keeps_a_bounded_list_count_and_recovery_route():
    """Many origins remain visible without dropping whole attribution fields."""
    origins = ['ws-' + base64.b32encode(index.to_bytes(16)).decode().rstrip('=').lower() for index in range(64)]
    items = [{**atom(index), 'chunk_id': None, 'memory_id': mem_ref(str(index)), 'kind': 'owned_memory',
              'channel': 'memory', 'origin_workspace_ids': origins} for index in range(20)]
    from daecore.server.rendering import ReplyView

    names = {origin: f'Engineering project number {i:02}' for i, origin in enumerate(origins)}
    reply = packaged(compose(items), view=ReplyView(workspace_names=names))
    assert len(reply['items']) == 20
    for item in reply['items']:
        assert len(item['origin_workspaces']) == 4 and item['origin_workspaces_total'] == 64
    # One reply-level call reads every origin of whichever item it is given.
    assert ('provenance',) in fuller_reads(reply)
