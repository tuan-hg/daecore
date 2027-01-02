"""Test single calls: the request, the retries and the errors."""
from __future__ import annotations

import pickle
import time

import pytest
from daecore_sdk import Daecore, DaecoreError

from daecore.relay_support.protocol import LOOK_FIRST, RELAY_REFUSALS
from tests.sdk._plans import HELLO, SILENCE, refused, reply

AGAIN = RELAY_REFUSALS['not_answered']


def failure(call, *args, **arguments) -> DaecoreError:
    with pytest.raises(DaecoreError) as caught:
        call(*args, **arguments)
    return caught.value


def answers(error: DaecoreError):
    return error.action, error.action_by, error.retryable


def test_a_call_sends_what_the_program_gave_and_nothing_else(relay):
    relay.plan(reply(id='mem_1'))
    with relay.connect('Release Notes') as memory:
        memory.remember('We sign every build.', model=None)
        memory.browse(query={'where': {'created_by': {'model': None}}}, cursor=None)
        memory.health()
    remembered, browsed, asked = relay.calls()
    assert (remembered['name'], remembered['arguments']) == ('remember', {'content': 'We sign every build.', 'model': None})
    assert browsed['arguments'] == {'query': {'where': {'created_by': {'model': None}}}}
    assert asked['arguments'] == {}
    for frame in relay.heard():
        assert frame['params']['_meta']['io.modelcontextprotocol/clientInfo']['name'] == 'Release Notes'


def test_a_refusal_that_says_how_long_to_wait_is_asked_again(relay):
    relay.plan(refused('models_warming', retry_after_ms=200), refused('admission_busy', retry_after_ms=100), reply(items=[]))
    with relay.connect() as memory:
        began = time.monotonic()
        assert memory.recall('why')['items'] == []
        assert time.monotonic() - began >= .3
    assert len(relay.calls()) == 3


def test_waiting_ends_with_the_last_refusal(relay):
    relay.plan(refused('models_warming', retry_after_ms=100))
    with relay.connect() as memory:
        memory._timeout = 1
        error = failure(memory.recall, 'why')
    assert (error.code, error.retry_after_ms, error.unconfirmed) == ('models_warming', 100, False)
    assert len(relay.calls()) > 1


@pytest.mark.parametrize('answer', [
    refused('rate_limited', retry_after_ms=60_000),
    refused('not_answered', unconfirmed=True),
    refused('internal_error', retryable=False),
    # Daecore never sends both fields. If it did, `unconfirmed` must win, because a retry could repeat a change.
    refused('odd', unconfirmed=True, retry_after_ms=1),
])
def test_every_other_refusal_is_raised_at_once(relay, answer):
    relay.plan(answer)
    with relay.connect() as memory:
        error = failure(memory.recall, 'why')
    assert len(relay.calls()) == 1
    told = answer['error']['data']
    assert (error.code, error.message) == (told['code'], answer['error']['message'])
    assert answers(error) == (told['action'], told['action_by'], told['retryable'])
    assert (error.unconfirmed, error.retry_after_ms) == (told.get('unconfirmed', False), told.get('retry_after_ms'))
    assert str(error) == f'{error.message} {error.action}' and error.reply == told
    assert len(relay.calls()) == 1


def test_a_tools_own_refusal_comes_with_its_whole_reply(relay):
    told = {'code': 'invalid_request', 'message': 'No such day.', 'retryable': False, 'action': 'Fix it.',
            'action_by': 'agent', 'field': 'since'}
    relay.plan({'reply': {'outcome': 'refused', 'duration_ms': 1.0, 'error': told, 'notices': [{'code': 'n'}]}})
    with relay.connect() as memory:
        error = failure(memory.recent_context, since='yesterday')
    assert (error.code, error.field, error.unconfirmed) == ('invalid_request', 'since', False)
    assert error.reply['notices'] == [{'code': 'n'}]


def test_an_error_without_a_cause_leaves_open_whether_the_call_ran(relay):
    relay.plan({'error': {'code': -32603, 'message': 'Internal server error'}})
    with relay.connect() as memory:
        error = failure(memory.remember, 'x', model=None)
    assert (error.code, error.unconfirmed, error.retryable) == ('protocol_error', True, False)


@pytest.mark.parametrize(('silence', 'code'), [(SILENCE, 'timed_out'), ({'end': 'Nothing answers.'}, 'connection_lost')])
def test_a_call_that_may_have_run_is_never_made_again(relay, silence, code):
    relay.plan(silence)
    with relay.connect() as memory:
        memory._timeout = 1 if silence is SILENCE else 20
        error = failure(memory.remember, 'x', model=None)
    assert (error.code, error.unconfirmed, answers(error)) == (code, True, AGAIN)
    assert ('Nothing answers.' in error.message) is (code == 'connection_lost')
    assert len(relay.calls()) == 1


@pytest.mark.parametrize('silence', [SILENCE, {'end': 'Nothing answers.'}])
def test_repeating_an_acknowledgment_is_never_called_safe(relay, silence):
    relay.plan(silence)
    with relay.connect() as memory:
        memory._timeout = 1 if silence is SILENCE else 20
        named = [{'reference': 'a.py', 'disappearance': 'd'}]
        acknowledged = failure(memory.annotate_memory, 'mem_1', model=None, memory_revision='r', references=named)
        noted = failure(memory.annotate_memory, 'mem_1', model=None, memory_revision='r', content='It still holds.')
    assert (acknowledged.unconfirmed, answers(acknowledged)) == (True, LOOK_FIRST)
    assert (noted.unconfirmed, answers(noted)) == (True, AGAIN)


@pytest.mark.parametrize(('text', 'reason'), [('half an emoji \ud83d', 'Unicode'), (float('nan'), 'JSON')])
def test_what_the_relay_could_not_read_is_refused_before_it_leaves(relay, text, reason):
    relay.plan(reply())
    with relay.connect() as memory:
        error = failure(memory.recall, text)
    assert (error.code, error.unconfirmed, reason in error.message) == ('invalid_request', False, True)
    assert relay.calls() == []


def test_a_missing_key_names_both_versions_when_it_is_read(relay):
    relay.plan(reply(items=[{'id': 'mem_1'}]), version='0.4.0')
    with relay.connect() as memory:
        found = memory.recall('why')
    assert found['items'][0]['id'] == 'mem_1' and found.get('cursor') is None and 'cursor' not in found
    for part, key in ((found, 'returned'), (found['items'][0], 'content')):
        with pytest.raises(KeyError, match=f"Daecore 0.4.0 did not include '{key}' in this reply.*made for Daecore 0.3.19"):
            part[key]


def test_a_reply_is_an_ordinary_dictionary_for_everything_else(relay):
    import copy
    import json

    relay.plan(reply(items=[{'id': 'mem_1'}]))
    with relay.connect() as memory:
        found = memory.recall('why')
    plain = {'outcome': 'served', 'duration_ms': 1.0, 'items': [{'id': 'mem_1'}]}
    assert found == plain == json.loads(json.dumps(found)) == copy.deepcopy(found) == pickle.loads(pickle.dumps(found))


@pytest.mark.parametrize('answer', [
    refused('invalid_arguments', retryable=False),
    {'reply': {'outcome': 'refused', 'error': {'code': 'unknown_tool', 'message': 'Unknown tool.', 'retryable': False,
                                               'action': 'Call another.', 'action_by': 'agent'}}},
])
@pytest.mark.parametrize(('version', 'named'), [('0.4.0', True), ('0.3.19', False)])
def test_a_refusal_that_an_update_can_cause_names_both_versions(relay, answer, version, named):
    relay.plan(answer, version=version)
    with relay.connect() as memory:
        error = failure(memory.recall, 'why')
    assert (f'Daecore {version} is running, but daecore-sdk' in error.message) is named


@pytest.mark.parametrize(('version', 'works'), [('0.3.18', False), ('0.3.19', True), ('0.10.0', True), ('1.0.0rc1', True),
                                                ('a local build', True)])
def test_only_an_older_daecore_is_refused(relay, version, works):
    relay.plan(reply(), version=version)
    if works:
        relay.connect().close()
        return
    error = failure(relay.connect)
    assert (error.code, answers(error)) == ('version_mismatch', ('Run `daecore update`.', 'operator', False))
    assert '0.3.19' in error.message and version in error.message


def test_opening_waits_for_a_service_that_starts_or_updates(relay):
    relay.plan(reply(), hello=[refused('not_ready', retry_after_ms=100), refused('maintenance_active', retry_after_ms=100), HELLO])
    relay.connect().close()
    assert len(relay.heard('server/discover')) == 3


@pytest.mark.parametrize(('hello', 'code'), [
    ([refused('turned_off', retryable=False)], 'turned_off'),
    ([refused('not_ready', retry_after_ms=100)], 'not_ready'),
    ([refused('not_ready', retry_after_ms=100), SILENCE], 'not_ready'),
    ([SILENCE], 'timed_out'),
    ([{'end': 'Daecore could not verify the relay installation.'}], 'connection_lost'),
    # The error that Daecore 0.3.18 sends during an update. It has no `code`.
    ([{'error': {'code': -32010, 'message': 'Daecore is updating; retry in about 30 s', 'data': {
        'maintenance_active': True, 'retryable': True, 'retry_after_sec': 30}}}], 'protocol_error'),
])
def test_opening_fails_with_the_reason(relay, hello, code):
    relay.plan(reply(), hello=hello)
    error = failure(relay.connect, timeout=3)
    assert (error.code, error.unconfirmed) == (code, False)
    assert ('could not verify' in error.message) is (code == 'connection_lost')


def test_pages_follow_the_cursor_through_an_empty_page(relay):
    relay.plan(reply(items=[1], cursor='a'), reply(items=[], cursor='b'), reply(items=[2]))
    query = {'where': {'contains': 'x'}}
    with relay.connect() as memory:
        assert [page['items'] for page in memory.pages(memory.browse, query=query)] == [[1], [], [2]]
    assert [call['arguments'] for call in relay.calls()] == [
        {'query': query}, {'query': query, 'cursor': 'a'}, {'query': query, 'cursor': 'b'}]


def test_an_error_survives_the_way_between_processes():
    sent = DaecoreError('not_answered', 'Lost.', AGAIN, unconfirmed=True, field='x', retry_after_ms=3, reply={'a': 1})
    received = pickle.loads(pickle.dumps(sent))
    assert (str(received), vars(received)) == (str(sent), vars(sent))


@pytest.mark.parametrize(('options', 'field'), [({'app': ' '}, 'app'), ({'app': 'x', 'workspace': 'no such folder'}, 'workspace')])
def test_a_connection_needs_a_name_and_a_folder(options, field):
    error = failure(Daecore, **options)
    assert (error.code, error.field) == ('invalid_request', field)
