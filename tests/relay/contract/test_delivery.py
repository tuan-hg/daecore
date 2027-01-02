"""Count requests at the service even when the host eventually gets a good reply."""
from __future__ import annotations

import json
import os

import pytest

from daecore.relay_support import identity
from daecore.relay_support.protocol import (
    LOOK_FIRST,
    PIDFILE_NAME,
    RELAY_REFUSALS,
    RETRY_AFTER_MS,
    UPDATE_LOCK_NAME,
    maintenance_refusal,
    refusal_fields,
    unauthenticated_jsonrpc_error,
)
from tests.relay.contract._peer import serving
from tests.relay.contract._process import result

# What a call that may have run is told, whatever the service has become since.
NOT_ANSWERED = refusal_fields('not_answered', unconfirmed=True)
NOT_READY = refusal_fields('not_ready', retry_after_ms=RETRY_AFTER_MS)


def _drop(handler):
    handler.close_connection = True
    return True


def _update_starts(relay):
    (relay.home / UPDATE_LOCK_NAME).write_text(json.dumps({'state': 'active', 'pid': os.getpid()}), encoding='utf-8')


@pytest.mark.parametrize('name', ['recall', 'health', 'remember', 'correct_memory'])
def test_lost_result_is_uncertain_and_never_repeats_a_tool(relay, name):
    deliveries = []

    def commit_then_disconnect(handler, frame):
        if frame['method'] != 'tools/call':
            return False
        deliveries.append(frame['id'])
        return _drop(handler) if len(deliveries) == 1 else False

    with serving(relay) as peer:
        peer.respond = commit_then_disconnect
        with relay.connect(url=peer.url) as host:
            failed = host.call('tools/call', 'once', name=name, arguments={'text': 'withhold-me'})
            assert deliveries == ['once']
            assert (failed['error']['code'], failed['error']['data']) == (-32000, NOT_ANSWERED)
            assert 'retry' in failed['error']['message'].lower()
            assert host.call('tools/call', 'next', name=name) == result('next', {'echo': 'next'})
        assert deliveries == ['once', 'next']
        assert 'withhold-me' not in relay.diagnostics


# What becomes of the service while it holds a call, and what the next call is told, which never leaves.
MEANWHILE = [
    ('turned off', -32000, 'daecore enable', refusal_fields('turned_off')),
    ('replaced', -32001, 'daecore restart', refusal_fields('wrong_service')),
    ('gone', -32000, 'was not ready in time, so this call did not run', NOT_READY),
    ('updating', -32000, 'is updating, so this call did not run',
     refusal_fields('maintenance_active', retry_after_ms=RETRY_AFTER_MS)),
]


@pytest.mark.parametrize(('meanwhile', 'number', 'told', 'fields'), MEANWHILE)
def test_only_a_call_that_never_left_is_told_that_daecore_is_gone(relay, meanwhile, number, told, fields):
    taken = []

    def lose_the_reply(handler, frame):
        if frame['method'] == 'tools/call':
            taken.append(frame['id'])
            if meanwhile == 'turned off':
                identity.user_sentinel_path(relay.home).write_bytes(b'{}')
            if meanwhile in ('gone', 'updating'):
                (relay.home / PIDFILE_NAME).unlink()
            if meanwhile == 'updating':
                _update_starts(relay)
            return _drop(handler)
        return bool(taken) and handler.reply(b'', status=404)

    with serving(relay) as peer, relay.connect(url=peer.url) as host:
        peer.respond = lose_the_reply
        lost = host.call('tools/call', 'lost', name='remember')['error']
        refused = host.call('tools/call', 'refused', name='remember')['error']
    assert taken == ['lost']
    assert (lost['code'], lost['data']) == (-32000, NOT_ANSWERED)
    assert 'may not have run; retry it' in lost['message']
    assert (refused['code'], refused['data']) == (number, fields)
    assert told in refused['message']


@pytest.mark.parametrize(('tool', 'arguments', 'again'), [
    ('annotate_memory', {'references': [{'reference': 'build.py'}]}, False),
    ('annotate_memory', {'references': None, 'content': 'A note.'}, True),
    ('remember', {'references': ['an argument this tool does not have']}, True),
])
def test_a_lost_answer_never_calls_repeating_an_acknowledgment_safe(relay, tool, arguments, again):
    with serving(relay) as peer, relay.connect(url=peer.url) as host:
        peer.respond = lambda handler, frame: frame['method'] == 'tools/call' and _drop(handler)
        lost = host.call('tools/call', 1, name=tool, arguments=arguments)['error']
    assert lost['data'] == (NOT_ANSWERED if again else refusal_fields('not_answered', answers=LOOK_FIRST, unconfirmed=True))
    assert ('retry it' in lost['message']) is again and ('inspect the memory' in lost['message']) is not again


def test_a_lost_answer_is_unconfirmed_only_for_a_call(relay):
    """Nothing is at stake when a list of tools gets lost, so the relay asks once more and promises nothing."""
    with serving(relay) as peer, relay.connect(url=peer.url) as host:
        peer.respond = lambda handler, frame: frame['method'] != 'server/discover' and _drop(handler)
        unanswered = host.call('tools/list', 1)['error']
        peer.respond = None
    assert [frame['id'] for frame in peer.matching('tools/list')] == [1, 1]
    assert (unanswered['code'], unanswered['data']) == (-32000, refusal_fields('not_answered'))


def test_a_name_that_no_header_can_carry_is_refused_before_it_leaves(relay):
    with serving(relay) as peer, relay.connect(url=peer.url) as host:
        refused = host.call('tools/call', 1, name='rec\nall')['error']
        assert peer.matching('tools/call') == []
    assert (refused['code'], refused['data']) == (-32602, refusal_fields('invalid_request', field='name'))


def test_every_cause_the_relay_can_name_is_driven_here():
    driven = {fields['code'] for *_rest, fields in MEANWHILE} | {'not_answered', 'invalid_request'}
    assert driven == RELAY_REFUSALS.keys() - {'not_authenticated'}, 'only the service refuses a ticket'


def test_protocol_read_replays_once_after_rediscovery(relay):
    events = []

    def disconnect(handler, frame):
        events.append(frame['method'])
        if frame['method'] == 'tools/list' and events.count('tools/list') <= 3:
            return _drop(handler)
        return False

    with serving(relay) as peer, relay.connect(url=peer.url) as host:
        peer.respond = disconnect
        assert host.call('tools/list', 1)['error']['code'] == -32000
        assert events == ['server/discover', 'tools/list', 'server/discover', 'tools/list']
        assert host.call('tools/list', 2) == result(2, {'echo': 2})
        assert [f['id'] for f in peer.matching('tools/list')] == [1, 1, 2, 2]


@pytest.mark.parametrize('failure', ['auth', 'maintenance'])
def test_proved_pre_dispatch_refusal_allows_one_delivery(relay, failure):
    delivered = []

    def refuse_once(handler, frame):
        if frame['method'] != 'tools/call':
            return False
        if len(peer.matching('tools/call')) == 1:
            if failure == 'auth':
                return handler.reply(unauthenticated_jsonrpc_error(frame['id']), status=401)
            return handler.reply(maintenance_refusal(reason='update'), status=503)
        delivered.append(frame['id'])
        return False

    with serving(relay) as peer:
        peer.respond = refuse_once
        with relay.connect(url=peer.url) as host:
            assert host.call('tools/call', 1, name='remember') == result(1, {'echo': 1})
        attempts = peer.matching('tools/call')
        assert [f['id'] for f in attempts] == [1, 1]
        budgets = [f['params']['_meta']['daecore/toolTimeoutSec'] for f in attempts]
        assert 0 < budgets[1] < budgets[0] <= 30
        assert delivered == [1]


def test_repeated_gate_refusal_is_bounded_and_returned_intact(relay):
    refusal = unauthenticated_jsonrpc_error('write', reconnect_required=False)

    def refuse(handler, frame):
        if frame['method'] == 'tools/call':
            return handler.reply(refusal, status=401)
        return False

    with serving(relay) as peer, relay.connect(url=peer.url) as host:
        peer.respond = refuse
        assert host.call('tools/call', 'write', name='remember') == refusal
        assert len(peer.matching('tools/call')) == 2
        assert host.call('tools/list', 'next') == result('next', {'echo': 'next'})


def test_non_gate_errors_and_missing_answers_never_authorize_replay(relay):
    errors = [(401, 'auth'), (503, 'busy'), (404, 'missing')]
    replies = {
        label: (status, {'jsonrpc': '2.0', 'id': label, 'error': {
            'code': -32601, 'message': 'not a gate denial', 'data': {'retryable': True},
        }}) for status, label in errors
    }
    uncertain = {
        'no-body': (404, b''), 'accepted': (202, b''), 'bad': (200, b'['),
        'wrong-id': (200, result('other', {})), 'opaque': (503, b'unauthorized'),
    }
    wire = {**replies, **uncertain}

    def respond(handler, frame):
        if frame['method'] == 'tools/call':
            status, payload = wire[frame['id']]
            return handler.reply(payload, status=status)
        return False

    with serving(relay) as peer:
        peer.respond = respond
        with relay.connect(url=peer.url) as host:
            for label, (_, expected) in replies.items():
                assert host.call('tools/call', label, name='remember') == expected
            for label in uncertain:
                error = host.call('tools/call', label, name='recall')['error']
                assert (error['code'], error['data']) == (-32000, NOT_ANSWERED), label
            assert host.call('tools/list', 42) == result(42, {'echo': 42})
        assert [f['id'] for f in peer.matching('tools/call')] == list(wire)


@pytest.mark.parametrize('mode', ['unsupported', 'denied'])
def test_discovery_preserves_the_distinction_between_incompatibility_and_refusal(relay, mode):
    error = {'code': -32601 if mode == 'unsupported' else -32602, 'message': 'discovery refused'}

    def refuse(handler, frame):
        return handler.reply({'jsonrpc': '2.0', 'id': frame['id'], 'error': error})

    with serving(relay) as peer, relay.connect(url=peer.url) as host:
        peer.respond = refuse
        answer = host.call('initialize', 1)
        if mode == 'unsupported':
            assert answer['error']['code'] == -32001
            assert 'daecore restart' in answer['error']['message']
        else:
            assert answer['error'] == error
        peer.respond = None
        assert 'serverInfo' in host.call('initialize', 2)['result']
