"""Change the service behind the same host pipe and the same TCP address."""
from __future__ import annotations

from threading import Event

import pytest

from tests.relay.contract._peer import DISCOVERY, MCP, serving
from tests.relay.contract._process import WAIT, result

CHANGED = {'jsonrpc': '2.0', 'method': 'notifications/tools/list_changed'}


def test_only_live_subscriptions_follow_the_new_service(relay):
    with serving(relay, ttl=9) as peer:
        with relay.connect(url=peer.url) as host:
            first = peer.current
            assert first.acquired.wait(WAIT)
            assert 'instructions' in host.call('server/discover', 1)['result']
            for rid in ['live', 'closed']:
                host.send('subscriptions/listen', rid, notifications={'toolsListChanged': True})
                assert host.read()['params']['_meta'] == {MCP + 'subscriptionId': rid}
            host.send('notifications/cancelled', requestId='closed')
            assert host.call('ping', 2) == result(2, {})
            peer.replace()
            host.send('tools/list', 3)
            assert host.read() == {**CHANGED, 'params': {'_meta': {MCP + 'subscriptionId': 'live'}}}
            assert host.read() == result(3, {'echo': 3})
            assert [f['method'] for f in peer.current.frames] == ['server/discover', 'tools/list']
            episodes = {f['params']['_meta']['daecore/episode'] for f in peer.matching('server/discover')}
            assert len(episodes) == 1
            assert peer.current.acquired.wait(WAIT)
            assert peer.current.count() == 1
        assert peer.current.releases == peer.current.leases


def test_late_old_replies_cannot_mask_replacement_or_repeat_a_write(relay):
    blocked = {1: Event(), 2: Event()}
    finish = Event()

    def route(handler, frame):
        rid = frame['id']
        if handler.generation is first:
            if frame['method'] in ('tools/call', 'tools/list'):
                blocked[rid].set()
                assert finish.wait(WAIT)
                return handler.reply(result(rid, {'old': True}))
        elif frame['method'] == 'server/discover':
            return handler.reply(result(rid, {**DISCOVERY, 'instructions': 'Replacement'}))
        return False

    with serving(relay) as peer:
        first = peer.current
        peer.respond = route
        with relay.connect(url=peer.url) as host:
            assert 'serverInfo' in host.call('initialize', 0)['result']
            try:
                host.send('tools/call', 1, name='remember')
                host.send('tools/list', 2)
                assert all(event.wait(WAIT) for event in blocked.values())
                peer.replace()
                host.send('ping', 3)
                assert host.read() == CHANGED
                assert host.read() == result(3, {})
            finally:
                finish.set()
            answers = {frame['id']: frame for frame in (host.read(), host.read())}
            assert answers[1]['error']['code'] == -32000
            assert answers[2] == result(2, {'echo': 2})
            assert host.call('initialize', 4)['result']['instructions'] == 'Replacement'
        assert [f['id'] for f in peer.matching('tools/call')] == [1]
        assert [f['id'] for f in peer.matching('tools/list')] == [2, 2]
        assert any(f['method'] == 'tools/list' for f in peer.current.frames)


@pytest.mark.parametrize('action', ['cancel', 'replace'])
def test_change_during_the_credential_challenge_prevents_original_delivery(relay, action):
    started, finish = Event(), Event()

    def hold(answer):
        peer.challenge = None
        started.set()
        assert finish.wait(WAIT)
        return answer

    with serving(relay) as peer:
        first = peer.current
        with relay.connect(url=peer.url) as host:
            assert first.acquired.wait(WAIT)
            assert first.readiness_checked.wait(WAIT)
            assert host.call('ping', 0) == result(0, {})
            peer.challenge = hold
            try:
                host.send('tools/call', 1, name='remember')
                assert started.wait(WAIT)
                if action == 'cancel':
                    host.send('notifications/cancelled', requestId=1)
                else:
                    peer.replace()
                assert host.call('ping', 2) == result(2, {})
            finally:
                finish.set()
            if action == 'replace':
                assert host.read() == result(1, {'echo': 1})
        assert all(f['method'] != 'tools/call' for f in first.frames)
        assert len(peer.matching('tools/call')) == int(action == 'replace')


def test_draining_gate_hands_off_once_to_the_successor(relay, monkeypatch):
    # Bound the drain wait. The successor already owns the port when the refusal arrives.
    monkeypatch.setenv('DAECORE_SPAWN_TIMEOUT', '0')

    def drain(handler, frame):
        if frame['method'] == 'tools/call' and handler.generation is first:
            peer.replace()
            return handler.reply({'error': 'daemon draining'}, status=503)
        return False

    with serving(relay) as peer:
        first = peer.current
        peer.respond = drain
        with relay.connect(url=peer.url) as host:
            assert host.call('tools/call', 'save', name='remember') == result('save', {'echo': 'save'})
        assert [[f['id'] for f in g.frames if f['method'] == 'tools/call'] for g in peer.generations] == [
            ['save'], ['save'],
        ]
