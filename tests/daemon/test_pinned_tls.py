"""Real TLS sockets prove that replacing a daemon cannot capture a private frame."""
from __future__ import annotations

import contextlib
import json
import os
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.error import HTTPError
from urllib.request import Request

import pytest
from starlette.applications import Starlette

from daecore.daemon.pidfile import running_record, write_pidfile
from daecore.daemon.ticket_auth import DaemonIdentityError, daemon_http_client
from daecore.daemon.tls import generate_identity, server_config
from daecore.relay_support import identity, protocol


class Handler(BaseHTTPRequestHandler):
    received = []
    redirect = None

    def log_message(self, *_args):
        pass

    def do_GET(self):
        self.reply({'pid': os.getpid(), 'version': 'test', 'drain': {}})

    def do_POST(self):
        body = self.rfile.read(int(self.headers.get('Content-Length', '0')))
        if self.path == protocol.ATTACH_ROUTE_CHALLENGE:
            answer = protocol.challenge_answer('secret', json.loads(body)['nonce'], 1)
            self.reply({'nonce': answer})
        else:
            type(self).received.append(body)
            self.reply({'jsonrpc': '2.0', 'id': 1, 'result': 'served'})

    def reply(self, payload):
        body = json.dumps(payload).encode()
        self.send_response(307 if self.redirect else 200)
        if self.redirect:
            self.send_header('Location', self.redirect)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(body)))
        self.end_headers()
        self.wfile.write(body)


@contextlib.contextmanager
def listener(*, port=0, redirect=None):
    certificate, key = generate_identity()
    config = server_config(Starlette(), host='127.0.0.1', port=port,
                           certificate=certificate, private_key=key, log_level='error')
    handler = type('IsolatedHandler', (Handler,), {'received': [], 'redirect': redirect})
    server = ThreadingHTTPServer(('127.0.0.1', port), handler)
    server.socket = config.ssl.wrap_socket(server.socket, server_side=True)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield server.server_port, certificate, handler
    finally:
        server.shutdown()
        server.server_close()
        thread.join(2)


def publish(home, port, certificate):
    write_pidfile(home / 'daemon.pid', running_record(
        pid=os.getpid(), host='127.0.0.1', port=port, started_at=1,
        tool_timeout_sec=30, version='test', runtime_fingerprint='test',
        python_executable='test', config='test', attach_token='secret',
        tls_certificate=certificate,
    ))
    identity._SECRET_CACHE.clear()


def post_jsonrpc(url, payload):
    host, port = protocol.parse_host_port(url)
    ticket, reason = identity.acquire_ticket_detail(host, port, 'secret', timeout=2)
    if ticket is None:
        raise OSError(reason)
    request = Request(url, data=json.dumps(payload).encode(),
                      headers={'Content-Type': 'application/json', **protocol.ticket_header(ticket)})
    with identity.urlopen(request, timeout=2) as response:
        return json.loads(response.read())


def test_real_tls_request_and_pin_mismatch(checked_daecore_home):
    with listener() as (port, certificate, handler):
        publish(checked_daecore_home, port, certificate)
        url = protocol.http_url('127.0.0.1', port, '/mcp')
        payload = {'jsonrpc': '2.0', 'id': 1, 'method': 'private', 'params': {'content': 'private'}}
        assert post_jsonrpc(url, payload) == {'jsonrpc': '2.0', 'id': 1, 'result': 'served'}
        assert len(handler.received) == 1
        other, _key = generate_identity()
        publish(checked_daecore_home, port, other)
        with pytest.raises(OSError):
            post_jsonrpc(url, payload)
        assert len(handler.received) == 1


def test_listener_replacement_after_challenge_receives_no_private_bytes(checked_daecore_home, monkeypatch):
    original = listener()
    port, certificate, handler = original.__enter__()
    publish(checked_daecore_home, port, certificate)
    replacement = None
    replacement_handler = None
    real_acquire = identity.acquire_ticket_detail
    def swap(*args, **kwargs):
        nonlocal replacement, replacement_handler
        ticket = real_acquire(*args, **kwargs)
        assert ticket[0]
        original.__exit__(None, None, None)
        replacement = listener(port=port)
        _port, _certificate, replacement_handler = replacement.__enter__()
        return ticket
    monkeypatch.setattr(identity, 'acquire_ticket_detail', swap)
    try:
        with pytest.raises(OSError):
            post_jsonrpc(protocol.http_url('127.0.0.1', port, '/mcp'),
                         {'jsonrpc': '2.0', 'id': 1, 'method': 'private'})
        assert handler.received == []
        assert replacement is not None
        assert replacement_handler.received == []
    finally:
        if replacement is not None:
            replacement.__exit__(None, None, None)
        else:
            original.__exit__(None, None, None)


def test_redirects_and_plain_http_are_refused(checked_daecore_home):
    with listener() as (other_port, _other_certificate, other):
        with listener(redirect=protocol.http_url('127.0.0.1', other_port, '/mcp')) as (port, cert, _handler):
            publish(checked_daecore_home, port, cert)
            with pytest.raises(HTTPError) as error:
                identity.urlopen(protocol.http_url('127.0.0.1', port, '/health'), timeout=2)
            assert error.value.code == 307
            assert other.received == []
            with pytest.raises(OSError, match='requires pinned HTTPS'):
                identity.urlopen(f'http://127.0.0.1:{port}/health', timeout=2)


def test_sdk_factory_refuses_a_different_endpoint_before_connecting(checked_daecore_home):
    certificate, _key = generate_identity()
    publish(checked_daecore_home, 17424, certificate)
    for url in ('https://127.0.0.1:17425/mcp', 'https://localhost:17424/mcp',
                'https://[::1]:17424/mcp', 'http://127.0.0.1:17424/mcp'):
        with pytest.raises(DaemonIdentityError):
            daemon_http_client(url)
