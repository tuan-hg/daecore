"""A reply's suggested calls: each one valid as written, at most three, in a fixed order."""
from __future__ import annotations

from daecore.server.next_calls import NEXT_LIMIT, item_next, items_next
from tests._helpers.evidence_ids import mem_ref

# One item carrying each mark that a fuller read answers.
_MARKED = {
    'corrected': {'corrected': True},
    'whole': {'shortened': True},
    'code_references': {'support': {'code_references': {'missing': 1, 'since': '2026-11-01T00:00:00Z'}}},
    'provenance': {'origin_workspaces_total': 6},
}


def _argument_models():
    from daecore.agent_use.features import AgentFeatures
    from daecore.server.application import create_application

    application = create_application(AgentFeatures(classifier_installed=True))
    return {tool.name: tool.fn_metadata.arg_model for tool in application._tool_manager.list_tools()}


def test_every_suggested_call_is_valid_as_written_once_given_the_id_it_leaves_out():
    from daecore.server.recall_handoff import recall_next

    models = _argument_models()
    memory = mem_ref('suggested')
    calls = [
        recall_next('Why does MemoryStore retry BM25 writes?', workspaces=['alpha-docs'], id_prefix=('mem_',),
                    recorded_from='2026-09-01', recorded_to='2026-09-30'),
    ]
    for mark in _MARKED.values():
        calls += items_next([{'id': memory, **mark}])
        calls += item_next({'id': memory, **mark})
    assert {(call['tool'], tuple(call['arguments'].get('include', ()))) for call in calls} == {
        ('browse', ()), ('inspect', ('lineage', 'bodies')), ('inspect', ()), ('inspect', ('code_references',)),
        ('inspect', ('provenance',))}
    for call in calls:
        assert set(call) == {'tool', 'arguments', 'reason'} and call['reason'], call
        arguments = dict(call['arguments'])
        if call['tool'] == 'inspect' and 'id' not in arguments:
            # The one value a call for several items leaves to fill in.
            arguments['id'] = memory
        models[call['tool']].model_validate(arguments)


def test_a_reply_keeps_three_calls_with_its_own_first_and_the_rest_in_a_fixed_order():
    every = {key: value for mark in _MARKED.values() for key, value in mark.items()}
    item = {'id': mem_ref('marked'), **every}
    own = {'tool': 'browse', 'arguments': {'query': {'where': {'contains': 'MemoryStore'}}}, 'reason': 'Exact search.'}

    calls = items_next([item], first=[own])
    assert len(calls) == NEXT_LIMIT and calls[0] == own
    assert [call['arguments'].get('include') for call in calls[1:]] == [['lineage', 'bodies'], None]
    # Without a call of the tool's own, four kinds compete and the last one is left out.
    assert [call['arguments'].get('include') for call in items_next([item, item])] == [
        ['lineage', 'bodies'], None, ['code_references']]
    # The one item a reply shows names its id and is never offered whole again.
    assert [call['arguments'] for call in item_next(item)] == [
        {'id': item['id'], 'include': ['lineage', 'bodies']}, {'id': item['id'], 'include': ['code_references']},
        {'id': item['id'], 'include': ['provenance']}]
    assert item_next(item, shown={'lineage', 'code_references', 'provenance'}) == []


def test_a_mark_only_one_shown_item_carries_names_that_item():
    marked, plain, other = mem_ref('marked'), mem_ref('plain'), mem_ref('other')
    one = items_next([{'id': marked, 'corrected': True}, {'id': plain}])
    assert [call['arguments'] for call in one] == [{'id': marked, 'include': ['lineage', 'bodies']}]
    assert one == item_next({'id': marked, 'corrected': True})
    # A listed link is read whole through the record that writes it.
    assert [call['arguments'] for call in items_next([{'from': marked, 'kind': 'cites', 'shortened': True}])] == [
        {'id': marked}]
    # Two items carrying it, or metadata left out of an item the reply does not name, leave the id to fill in.
    assert [call['arguments'] for call in items_next([{'id': marked, 'corrected': True},
                                                      {'id': other, 'corrected': True}])] == [
        {'include': ['lineage', 'bodies']}]
    assert [call['arguments'] for call in items_next([{'id': marked, 'shortened': True}], left_out=True)] == [{}]


def test_a_whole_read_is_offered_only_where_something_was_left_out_and_inspect_can_give_it():
    memory = mem_ref('noted')
    # A note shown as the entry's content leaves nothing out: its block has no hint.
    assert items_next([{'id': memory, 'annotations': {'total': 1}}]) == []
    assert [call['arguments'] for call in items_next(
        [{'id': memory, 'annotations': {'total': 2, 'hint': 'Not all notes shown; inspect for every note.'}}])] == [
        {'id': memory}]
    # Inspect gives any document whole, a records file as its records joined, so a shortened excerpt offers it.
    document = 'doc_' + '0' * 16
    assert [call['arguments'] for call in items_next([{'id': document, 'shortened': True}])] == [{'id': document}]


def test_a_shortened_full_text_entry_is_offered_whole():
    from daecore.server.rendering import final_disclosure

    memory = mem_ref('long')
    body = {'items': [{'id': memory, 'content': 'Opening.'}],
            'full_text': [{'id': memory, 'content': 'Opening and more.', 'shortened': True, 'original_chars': 99}]}
    shown = final_disclosure(body, {'tool': 'browse', 'ok': True})
    assert [call['arguments'] for call in shown['next']] == [{'id': memory}]


def test_suggested_ids_shorten_as_items_show_them_and_search_words_stay_as_written():
    from daecore.server.packets import shortened_references

    memory = mem_ref('suggested')
    words = f'{memory} MemoryStore'
    body = {'items': [{'id': memory}], 'next': [
        {'tool': 'inspect', 'arguments': {'id': memory, 'include': ['lineage', 'bodies']}, 'reason': 'History.'},
        {'tool': 'browse', 'arguments': {'query': {'where': {'contains': words}}}, 'reason': 'Exact search.'},
    ]}
    shown = shortened_references(body)
    assert shown['next'][0]['arguments']['id'] == shown['items'][0]['id'] != memory
    assert shown['next'][1]['arguments']['query']['where']['contains'] == words
