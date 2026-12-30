"""Count requests at the service even when the host eventually gets a good reply."""
from __future__ import annotations

import pytest

from daecore.relay_support import identity
from daecore.relay_support.protocol import maintenance_refusal, unauthenticated_jsonrpc_error
from tests.relay.contract._peer import serving
from tests.relay.contract._process import result


def _drop(handler):
    handler.close_connection = True
    return True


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
            assert failed['error']['code'] == -32000
            assert 'retry' in failed['error']['message'].lower()
            assert host.call('tools/call', 'next', name=name) == result('next', {'echo': 'next'})
        assert deliveries == ['once', 'next']
        assert 'withhold-me' not in relay.diagnostics


@pytest.mark.parametrize('meanwhile', ['turned off', 'replaced'])
def test_only_a_call_that_never_left_is_told_that_daecore_is_gone(relay, meanwhile):
    taken = []

    def lose_the_reply(handler, frame):
        if frame['method'] == 'tools/call':
            taken.append(frame['id'])
            if meanwhile == 'turned off':
                identity.user_sentinel_path(relay.home).write_bytes(b'{}')
            return _drop(handler)
        return bool(taken) and handler.reply(b'', status=404)

    with serving(relay) as peer, relay.connect(url=peer.url) as host:
        peer.respond = lose_the_reply
        lost = host.call('tools/call', 'lost', name='remember')['error']
        refused = host.call('tools/call', 'refused', name='remember')['error']
    assert taken == ['lost']
    assert lost['code'] == -32000
    assert 'may not have run; retry it' in lost['message']
    assert ('daecore enable' if meanwhile == 'turned off' else 'daecore restart') in refused['message']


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
                assert host.call('tools/call', label, name='recall')['error']['code'] == -32000
            assert host.call('tools/list', 42) == result(42, {'echo': 42})
        assert [f['id'] for f in peer.matching('tools/call')] == list(wire)


@pytest.mark.parametrize('mode', ['unsupported', 'denied'])
def test_discovery_preserves_the_distinction_between_incompatibility_and_refusal(relay, mode):
    error = {'code': -32601 if mode == 'unsupported' else -32035, 'message': 'discovery refused'}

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
