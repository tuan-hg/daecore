"""Pinned HTTP reads must release their real sender, even when bytes keep arriving."""
from __future__ import annotations

import json
import time
from http.server import BaseHTTPRequestHandler

import pytest

from tests.relay._support import load_relay, run_http_server


@pytest.mark.parametrize('phase', ['headers', 'body', 'error', 'challenge'])
def test_trickling_http_ends_at_one_deadline(monkeypatch, phase):
    relay = load_relay()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_args):
            pass

        def do_POST(self):
            self.rfile.read(int(self.headers['Content-Length']))
            try:
                if phase == 'headers':
                    data = b'HTTP/1.0 200 OK\r\nX-Slow: ' + b'x' * 100
                else:
                    self.send_response(401 if phase == 'error' else 200)
                    self.send_header('Content-Type', 'application/json')
                    self.end_headers()
                    data = json.dumps({'jsonrpc': '2.0', 'id': 1, 'result': 'x' * 100}).encode()
                for byte in data:
                    self.wfile.write(bytes([byte]))
                    self.wfile.flush()
                    time.sleep(.02)
            except OSError:
                pass  # The client must actually sever this connection.

    with run_http_server(Handler) as (host, port):
        monkeypatch.setattr(relay, 'endpoint_certificate', lambda *_a: Handler.tls_certificate)
        monkeypatch.setattr(relay, '_secret_credential', lambda *_a: 'secret' if phase == 'challenge' else None)
        started = time.monotonic()
        with pytest.raises(relay._DaemonUnreachable):
            relay.post_jsonrpc(f'https://{host}:{port}/mcp', {'jsonrpc': '2.0', 'id': 1, 'method': 'ping'},
                               timeout=.15, explicit=True)
        assert time.monotonic() - started < .8


def test_completed_http_is_parsed_and_does_not_poison_the_next_connection(monkeypatch):
    relay = load_relay()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_args):
            pass

        def do_POST(self):
            frame = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
            data = json.dumps({'jsonrpc': '2.0', 'id': frame['id'], 'result': {'ok': True}}).encode()
            self.send_response(200)
            self.send_header('Content-Length', str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    with run_http_server(Handler) as (host, port):
        monkeypatch.setattr(relay, 'endpoint_certificate', lambda *_a: Handler.tls_certificate)
        monkeypatch.setattr(relay, '_secret_credential', lambda *_a: None)
        for rid in range(3):
            replies = relay.post_jsonrpc(f'https://{host}:{port}/mcp',
                                        {'jsonrpc': '2.0', 'id': rid, 'method': 'ping'},
                                        timeout=1, explicit=True)
            assert replies == [{'jsonrpc': '2.0', 'id': rid, 'result': {'ok': True}}]


def test_execution_expiring_during_tls_sends_no_tool_content(monkeypatch):
    import ssl

    relay = load_relay()
    posted = []
    handshake = ssl.SSLSocket.do_handshake

    def delayed(socket, *args, **kwargs):
        if not socket.server_side:
            time.sleep(.2)
        return handshake(socket, *args, **kwargs)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_args):
            pass

        def do_POST(self):
            posted.append(self.rfile.read(int(self.headers['Content-Length'])))
            self.send_response(202)
            self.end_headers()

    with run_http_server(Handler) as (host, port):
        monkeypatch.setattr(relay, 'endpoint_certificate', lambda *_a: Handler.tls_certificate)
        monkeypatch.setattr(relay, '_secret_credential', lambda *_a: None)
        monkeypatch.setattr(ssl.SSLSocket, 'do_handshake', delayed)
        with pytest.raises(relay._DaemonUnreachable) as caught:
            relay.post_jsonrpc(f'https://{host}:{port}/mcp',
                               {'jsonrpc': '2.0', 'id': 1, 'method': 'tools/call', 'params': {'name': 'remember'}},
                               timeout=2., explicit=True, execution_deadline=time.monotonic() + .1)
        assert caught.value.never_sent
        assert posted == []


def test_stalled_dns_is_bounded_without_retaining_sender_threads(monkeypatch):
    import socket
    import threading
    from concurrent.futures import ThreadPoolExecutor

    from tests._helpers.daemon_tls import tls_context

    relay = load_relay()
    certificate, _ = tls_context()
    monkeypatch.setattr(relay, 'endpoint_certificate', lambda *_a: certificate)
    monkeypatch.setattr(relay, '_secret_credential', lambda *_a: None)
    release, lock, done = threading.Event(), threading.Lock(), threading.Condition()
    counts = {'started': 0, 'finished': 0}

    def stalled(*_a):
        with lock:
            counts['started'] += 1
        assert release.wait(20)  # Outlasts every call, so only the relay can end one.
        with done:
            counts['finished'] += 1
            done.notify_all()
        raise socket.gaierror('no address')

    def send():
        # Sixteen first calls spend about 0.2 s on imports and TLS setup before
        # resolving; the budget must outlast that so resolution is exercised.
        with pytest.raises(relay._DaemonUnreachable):
            relay.post_jsonrpc('https://unresolved.invalid:7424/mcp',
                               {'jsonrpc': '2.0', 'id': 1, 'method': 'ping'}, timeout=2., explicit=True)

    monkeypatch.setattr(socket, 'getaddrinfo', stalled)
    try:
        with ThreadPoolExecutor(16) as senders:
            calls = [senders.submit(send) for _ in range(16)]
            for call in calls:
                call.result(10)
        assert 0 < counts['started'] <= relay.MAX_INFLIGHT_REQUESTS
    finally:
        release.set()
        with done:
            assert done.wait_for(lambda: counts['finished'] == counts['started'], timeout=5)
