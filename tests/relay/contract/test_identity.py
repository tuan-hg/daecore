"""Only the published service can receive content and keep an installation awake."""
from __future__ import annotations

import json
import os
import socket
from socketserver import BaseRequestHandler, TCPServer
from threading import Thread

import pytest

from daecore.relay_support import identity, protocol, startup_files
from tests._helpers.daemon_tls import fixture_certificate
from tests.relay.contract._peer import serving
from tests.relay.contract._process import WAIT, result


def test_explicit_pinned_endpoint_without_a_secret_can_answer_for_itself(relay):
    with serving(relay) as peer:
        peer.publish(attach_token=None)
        peer.refuse_bare_discovery = True
        with relay.connect(url=peer.url.removesuffix('/mcp')) as host:
            assert host.call('initialize', 0) == protocol.unauthenticated_jsonrpc_error(0)
        assert len(peer.matching('server/discover')) == 1
        assert not peer.current.challenges and not peer.current.leases


def test_explicit_http_address_never_receives_plaintext(relay):
    first_bytes = []

    class Probe(BaseRequestHandler):
        def handle(self):
            self.request.settimeout(WAIT)
            first_bytes.append(self.request.recv(1))

    with TCPServer(('127.0.0.1', 0), Probe) as server:
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            url = f'http://127.0.0.1:{server.server_address[1]}/mcp'
            with relay.connect(url=url) as host:
                assert host.call('tools/call', 1, name='remember')['error']['code'] == -32000
        finally:
            server.shutdown()
            thread.join(WAIT)
    # A TCP probe can open the port, but sends no HTTP bytes.
    assert first_bytes and not any(first_bytes)


def test_redirect_never_forwards_a_ticket_or_the_original_body(relay):
    def redirect(handler, frame):
        if frame['method'] == 'tools/call':
            handler.send_response(307)
            handler.send_header('Location', '/unexpected')
            handler.send_header('Content-Length', '0')
            handler.end_headers()
            return True
        return False

    with serving(relay) as peer:
        peer.respond = redirect
        with relay.connect(url=peer.url) as host:
            assert host.call('tools/call', 1, name='remember')['error']['code'] == -32000
            assert host.call('tools/list', 2) == result(2, {'echo': 2})
        assert '/unexpected' not in peer.requests
        assert len(peer.matching('tools/call')) == 1


def test_a_bad_pin_withholds_even_the_challenge(relay):
    with serving(relay) as peer:
        peer.publish(tls_certificate=fixture_certificate())
        with relay.connect(url=peer.url) as host:
            refused = host.call('tools/call', 1, name='remember', arguments={'text': 'withhold-me'})
            assert refused['error']['code'] == -32000
        assert peer.requests == []
        assert 'withhold-me' not in relay.diagnostics


def test_wrong_challenge_never_receives_a_ticket_or_content(relay):
    with serving(relay) as peer:
        peer.challenge = lambda _: '0' * 32
        with relay.connect(url=peer.url) as host:
            refused = host.call('tools/call', 'private', name='remember', arguments={'text': 'withhold-me'})
            assert refused['error']['code'] == -32000
            assert peer.current.challenges
            assert set(peer.requests) <= {'/health', '/attach/challenge'}
            peer.challenge = None
            assert host.call('tools/list', 2) == result(2, {'echo': 2})
        assert not peer.matching('tools/call')
        assert 'withhold-me' not in relay.diagnostics


def test_no_secret_or_ticket_goes_to_a_different_pid(relay):
    with serving(relay) as peer:
        peer.current.health_pid += 1
        # Keep automatic startup fenced while exercising the installation's
        # endpoint. An explicitly supplied URL has different trust semantics.
        lock = relay.home / protocol.UPDATE_LOCK_NAME
        lock.write_text(json.dumps({'state': 'active', 'pid': os.getpid()}), encoding='utf-8')
        with relay.connect() as host:
            assert host.call('tools/call', 1, name='recall')['error']['code'] == -32000
            assert set(peer.requests) == {'/health'}
            lock.unlink()
            peer.current.health_pid -= 1
            assert host.call('tools/list', 2) == result(2, {'echo': 2})
        assert not peer.matching('tools/call')


@pytest.mark.parametrize('workspace', [False, True], ids=['installation', 'workspace'])
def test_enable_and_disable_while_the_pipe_stays_open(relay, workspace):
    sentinel = (identity.project_sentinel_path(relay.home, relay.workspace) if workspace
                else identity.user_sentinel_path(relay.home))
    sentinel.parent.mkdir(exist_ok=True, parents=True)
    sentinel.write_bytes(b'{}')
    with serving(relay, ttl=9) as peer, relay.connect() as host:
        first = host.call('initialize', 1)['result']
        assert first['capabilities'] == {'tools': {'listChanged': True}}
        assert first['protocolVersion'] == '2025-11-25'
        assert 'unavailable' in first['instructions']
        assert host.call('tools/list', 2) == result(2, {'tools': []})
        assert 'daecore enable' in host.call('tools/call', 3, name='health')['error']['message']
        assert peer.requests == []
        sentinel.unlink()
        assert host.read() == {'jsonrpc': '2.0', 'method': 'notifications/tools/list_changed'}
        assert host.call('tools/list', 4) == result(4, {'echo': 4})
        assert peer.current.acquired.wait(WAIT)
        assert peer.current.count() == 1
        sentinel.write_bytes(b'{}')
        assert peer.current.released.wait(WAIT)
        assert peer.current.count() == 0
        assert host.call('tools/call', 5, name='health')['error']['code'] == -32000
        assert not peer.matching('tools/call')


def test_retired_home_refuses_even_a_reachable_service(relay):
    moved = str(relay.workspace.parent / 'new')
    marker = relay.home / startup_files.SET_ASIDE_MARKER_NAME
    marker.write_text(json.dumps({'state': 'decaying', 'target': moved}), encoding='utf-8')
    with serving(relay) as peer:
        with relay.connect(url=peer.url, exit_code=2) as host:
            assert host.process.wait(timeout=WAIT) == 2
        assert 'daecore doctor' in relay.diagnostics
        assert not peer.requests


@pytest.mark.parametrize('problem', ['hardlink', 'missing', 'future-schema', 'other-port'])
def test_an_untrusted_identity_withholds_all_http_and_recovers(relay, problem):
    with serving(relay) as peer:
        path = relay.home / 'daemon.pid'
        alias = relay.home.parent / 'alias'
        if problem == 'hardlink':
            os.link(path, alias)
        elif problem == 'missing':
            path.unlink()
        elif problem == 'future-schema':
            peer.publish(schema=protocol.PIDFILE_SCHEMA + 1)
        else:
            peer.publish(port=peer.port - 1)
        with relay.connect(url=peer.url) as host:
            assert host.call('tools/call', 1, name='remember')['error']['code'] == -32000
            assert not peer.requests
            if problem == 'hardlink':
                assert path.samefile(alias)
                alias.unlink()
            else:
                peer.publish()
            assert host.call('tools/list', 2) == result(2, {'echo': 2})
        assert not peer.matching('tools/call')


def test_explicit_address_never_falls_back_to_local_service(relay):
    with serving(relay) as peer, socket.socket() as closed:
        closed.bind(('127.0.0.1', 0))
        url = f'https://127.0.0.1:{closed.getsockname()[1]}/mcp'
        with relay.connect(url=url, exit_code=2) as host:
            assert host.process.wait(timeout=WAIT) == 2
        assert 'configured Daecore address' in relay.diagnostics
        assert not peer.requests
