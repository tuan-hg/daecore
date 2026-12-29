"""Pinned HTTP reads must release their real sender, even when bytes keep arriving."""
from __future__ import annotations

import json
import time
import urllib.error
from http.server import BaseHTTPRequestHandler
from urllib.request import Request

import pytest

from tests.relay._attachment_support import TicketVerifier, current_pidfile_document, write_pidfile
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
        started = time.monotonic()
        if phase == 'challenge':
            assert relay.acquire_ticket_detail(host, port, 'secret', timeout=.15)[0] is None
        else:
            with pytest.raises(OSError):
                try:
                    with relay.urlopen(Request(f'https://{host}:{port}/mcp', data=b'{}'), timeout=.15) as response:
                        response.read()
                except urllib.error.HTTPError as response:
                    with response:
                        response.read()
        assert time.monotonic() - started < .8


def test_early_timer_wakeup_cannot_look_like_an_empty_response():
    import socket

    relay = load_relay()
    local, peer = socket.socketpair()
    with local, peer:
        peer.settimeout(2)
        attempt = relay.HttpAttempt(time.monotonic() + .1)
        attempt.active_socket = local
        # Simulate an early wake without relying on the OS to schedule one.
        # A reader seeing EOF must already be able to identify the timeout.
        attempt.timer.interval = 0
        attempt.timer.run()
        assert peer.recv(1) == b''
        with pytest.raises(TimeoutError):
            attempt.check()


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
        for rid in range(3):
            request = Request(f'https://{host}:{port}/mcp', data=json.dumps({'id': rid}).encode())
            with relay.urlopen(request, timeout=1) as response:
                replies = [json.loads(response.read())]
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
        monkeypatch.setattr(ssl.SSLSocket, 'do_handshake', delayed)
        with pytest.raises(OSError):
            relay.urlopen(Request(f'https://{host}:{port}/mcp', data=b'secret'), timeout=.1)
        assert posted == []


def test_expiry_that_cuts_a_running_handshake_is_a_timeout(monkeypatch):
    """The timer shuts the socket down and then closes it. Between the two, ssl fails with an AttributeError."""
    import ssl
    import threading

    relay = load_relay()
    cut, tried = threading.Event(), threading.Event()
    handshake, shutdown, close = ssl.SSLSocket.do_handshake, ssl.SSLSocket.shutdown, ssl.SSLSocket.close

    def handshake_once_cut(sock, *args, **kwargs):
        if sock.server_side:
            return handshake(sock, *args, **kwargs)
        assert cut.wait(5)
        try:
            return handshake(sock, *args, **kwargs)
        finally:
            tried.set()

    def cutting(sock, how):
        shutdown(sock, how)
        if not sock.server_side:
            cut.set()

    def close_once_tried(sock):
        if not sock.server_side and cut.is_set():
            assert tried.wait(5)
        close(sock)

    class Handler(BaseHTTPRequestHandler):
        pass

    with run_http_server(Handler) as (host, port):
        monkeypatch.setattr(relay, 'endpoint_certificate', lambda *_a: Handler.tls_certificate)
        monkeypatch.setattr(ssl.SSLSocket, 'do_handshake', handshake_once_cut)
        monkeypatch.setattr(ssl.SSLSocket, 'shutdown', cutting)
        monkeypatch.setattr(ssl.SSLSocket, 'close', close_once_tried)
        with pytest.raises(TimeoutError, match='deadline expired'):
            relay.urlopen(Request(f'https://{host}:{port}/mcp', data=b'secret'), timeout=.2)
    assert tried.is_set()


def test_stalled_dns_is_bounded_without_retaining_sender_threads(monkeypatch):
    import socket
    import threading
    from concurrent.futures import ThreadPoolExecutor

    from tests._helpers.daemon_tls import tls_context

    relay = load_relay()
    certificate, _ = tls_context()
    monkeypatch.setattr(relay, 'endpoint_certificate', lambda *_a: certificate)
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
        with pytest.raises(OSError):
            relay.urlopen(Request('https://unresolved.invalid:7424/mcp', data=b'{}'), timeout=2.)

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


def test_a_failed_proof_read_ends_its_wait_while_a_name_lookup_stalls(monkeypatch):
    import socket
    import threading

    relay = load_relay()
    release, finished = threading.Event(), threading.Event()

    def stalled(*_a):
        try:
            assert release.wait(5)  # Outlasts the wait, so only the probe's own bound can end it.
        finally:
            finished.set()
        raise socket.gaierror('no address')

    monkeypatch.setattr(socket, 'getaddrinfo', stalled)
    started = time.monotonic()
    try:
        health = relay.await_daemon_health('unresolved.invalid', 7424, timeout=.3, read=lambda *_a, **_k: None)
        elapsed = time.monotonic() - started
    finally:
        release.set()
        assert finished.wait(5)
    assert health is None and elapsed < 2, elapsed


def test_a_busy_new_daemon_is_proven_within_the_request_budget(monkeypatch, tmp_path):
    relay = load_relay()
    monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
    tickets = TicketVerifier('busy-secret')
    health_reads = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_args):
            pass

        def reply(self, status, payload):
            body = json.dumps(payload).encode()
            self.send_response(status)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Content-Length', str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            health_reads.append(time.monotonic())
            if len(health_reads) == 1:
                time.sleep(1.5)  # A just-started daemon, busier than one health read allows.
            self.reply(200, {'pid': 4321, 'version': '0.0.0-test', 'drain': {}})

        def do_POST(self):
            body = self.rfile.read(int(self.headers['Content-Length']))
            if self.path == relay.ATTACH_ROUTE_CHALLENGE:
                self.reply(*tickets.challenge(body))
                return
            if not tickets.accept(self.headers.get('Authorization')):
                self.reply(401, relay.unauthenticated_jsonrpc_error(None))
                return
            frame = json.loads(body)
            self.reply(200, {'jsonrpc': '2.0', 'id': frame['id'], 'result': {}})

    with run_http_server(Handler) as (address, port):
        write_pidfile(tmp_path, current_pidfile_document(port=port, attach_token='busy-secret'))
        secret = relay.daemon_secret_for(address, port, timeout=10)
        assert secret == 'busy-secret'
        headers = relay.credential_header(address, port, secret)
        assert headers
        with relay.urlopen(Request(f'https://{address}:{port}/mcp', data=b'{"id":1}', headers=headers),
                           timeout=10) as response:
            rows = [json.loads(response.read())]
    # One health read allows a second; the proof waited the slow one out.
    assert rows == [{'jsonrpc': '2.0', 'id': 1, 'result': {}}]
    assert health_reads and tickets.accepted == 1
