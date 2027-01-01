"""Behavior across a new handshake, lost publication and temporary write fences."""
from __future__ import annotations

import json
import os

import pytest

from daecore.relay_support import home_location
from daecore.relay_support.protocol import UPDATE_LOCK_NAME, update_window_refusal
from tests.relay.contract._peer import serving
from tests.relay.contract._process import WAIT, result


@pytest.mark.parametrize('closed', [{'/health'}, {'/attach/challenge'}, {'/health', '/attach/challenge'}])
def test_server_can_close_between_proof_and_delivery(relay, closed):
    with serving(relay) as peer:
        peer.close_after = closed
        with relay.connect(url=peer.url) as host:
            assert host.call('tools/call', 'one', name='remember') == result('one', {'echo': 'one'})
        assert [f['id'] for f in peer.matching('tools/call')] == ['one']
        for routes in peer.current.connections:
            assert not closed.intersection(routes[:-1])


def test_parseable_json_in_an_incomplete_chunk_is_not_a_receipt(relay):
    def disconnect(handler, frame):
        if frame['method'] != 'tools/call':
            return False
        body = json.dumps(result(frame['id'], {'saved': True})).encode()
        handler.send_response(200)
        handler.send_header('Transfer-Encoding', 'chunked')
        handler.send_header('Content-Type', 'application/json')
        handler.end_headers()
        handler.wfile.write(f'{len(body) + 1:x}\r\n'.encode() + body)
        handler.close_connection = True
        return True

    with serving(relay) as peer:
        peer.respond = disconnect
        with relay.connect(url=peer.url) as host:
            assert host.call('tools/call', 'once', name='remember')['error']['code'] == -32000
            assert host.call('tools/list', 2) == result(2, {'echo': 2})
        assert [f['id'] for f in peer.matching('tools/call')] == ['once']


def test_initialize_after_replacement_answers_before_advertising_changes(relay):
    with serving(relay) as peer, relay.connect(url=peer.url) as host:
        assert 'instructions' in host.call('initialize', 'first')['result']
        peer.replace()
        assert 'instructions' in host.call('initialize', 'second')['result']
        assert host.read() == {'jsonrpc': '2.0', 'method': 'notifications/tools/list_changed'}
        assert host.call('tools/list', 'tools') == result('tools', {'echo': 'tools'})


def test_identity_must_stay_private_after_successful_discovery(relay):
    with serving(relay) as peer, relay.connect(url=peer.url) as host:
        assert host.call('tools/list', 1) == result(1, {'echo': 1})
        path = relay.home / 'daemon.pid'
        alias = relay.home.parent / 'other-name'
        os.link(path, alias)
        try:
            assert host.call('tools/call', 2, name='remember')['error']['code'] == -32000
            assert path.samefile(alias)
        finally:
            alias.unlink()
        assert host.call('tools/call', 3, name='health') == result(3, {'echo': 3})
        assert [f['id'] for f in peer.matching('tools/call')] == [3]


def test_linked_location_stops_the_pipe_until_a_verified_move(relay, monkeypatch):
    state = relay.home.parent / 'state'
    monkeypatch.setenv('LOCALAPPDATA' if os.name == 'nt' else 'XDG_STATE_HOME', str(state))
    pointer = home_location.home_pointer_path()
    assert pointer.is_relative_to(state.resolve())
    pointer.parent.mkdir(parents=True)
    pointer.write_bytes(home_location.encode_home_pointer(relay.home))
    with serving(relay, ttl=4) as peer, relay.connect(url=peer.url, use_pointer=True) as host:
        assert host.call('tools/list', 1) == result(1, {'echo': 1})
        assert peer.current.acquired.wait(WAIT)
        peer.current.acquired.clear()
        alias = state / 'alias'
        os.link(pointer, alias)
        assert host.call('tools/call', 2, name='remember')['error']['code'] == -32000
        peer.current.wait_count(0)
        moved = state / 'moved'
        moved.mkdir(mode=0o700)
        peer.home = moved
        peer.publish()
        (relay.home / 'daemon.pid').unlink()
        replacement = state / 'new-location'
        replacement.write_bytes(home_location.encode_home_pointer(moved))
        replacement.replace(pointer)
        assert peer.current.acquired.wait(WAIT)
        assert peer.current.count() == 1
        assert host.call('tools/call', 3, name='recall') == result(3, {'echo': 3})
        assert [f['id'] for f in peer.matching('tools/call')] == [3]


def test_update_read_window_does_not_queue_writes_for_replay(relay):
    refusal = {'jsonrpc': '2.0', 'id': 'write', 'error': update_window_refusal(19)}

    def frozen(handler, frame):
        return frame['id'] == 'write' and handler.reply(refusal)

    with serving(relay) as peer:
        peer.respond = frozen
        with relay.connect(url=peer.url) as host:
            assert host.call('tools/call', 'write', name='remember') == refusal
            assert host.call('tools/call', 'read', name='recall') == result('read', {'echo': 'read'})
            peer.respond = None
            assert host.call('tools/call', 'next', name='health') == result('next', {'echo': 'next'})
        assert [f['id'] for f in peer.matching('tools/call')] == ['write', 'read', 'next']


def test_an_app_that_connects_as_an_update_ends_gets_its_tools_later(relay, monkeypatch):
    """The old service has closed its read window and refuses every request alike, naming none."""
    lock = relay.home / UPDATE_LOCK_NAME
    lock.write_text(json.dumps({'state': 'active', 'pid': os.getpid()}), encoding='utf-8')
    refusal = {'jsonrpc': '2.0', 'id': None, 'error': update_window_refusal(5)}
    with serving(relay) as peer:
        monkeypatch.setenv('DAECORE_DAEMON_PORT', str(peer.port))
        peer.respond = lambda handler, _frame: handler.reply(refusal, status=503)
        # A lease granted now would announce the tools only when it is renewed, 20 seconds later.
        peer.refuse_leases = True
        with relay.connect() as host:
            assert 'unavailable' in host.call('initialize', 1)['result']['instructions']
            peer.respond, peer.refuse_leases = None, False
            lock.unlink()
            assert host.read() == {'jsonrpc': '2.0', 'method': 'notifications/tools/list_changed'}
            assert host.call('tools/list', 2) == result(2, {'echo': 2})
