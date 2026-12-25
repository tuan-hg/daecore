"""Real TLS sockets prove that replacing a daemon cannot capture a private frame."""
from __future__ import annotations

import contextlib
import errno
import json
import os
import socket
import ssl
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from urllib.error import HTTPError
from urllib.request import Request

import pytest
import uvicorn
from starlette.applications import Starlette

from daecore.daemon import tls
from daecore.daemon.pidfile import running_record, write_pidfile
from daecore.daemon.status import build_snapshot
from daecore.daemon.ticket_auth import DaemonIdentityError, daemon_http_client
from daecore.daemon.tls import generate_identity, server_config
from daecore.operation_files import publication
from daecore.operation_files.work_area import WorkArea
from daecore.paths import home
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
        version='test', runtime_fingerprint='test',
        python_executable='test', config='test', attach_token='secret',
        tls_certificate=certificate,
    ))


def post_jsonrpc(url, payload):
    host, port = protocol.parse_host_port(url)
    ticket, reason = identity.acquire_ticket_detail(host, port, 'secret', timeout=2)
    if ticket is None:
        raise OSError(reason)
    request = Request(url, data=json.dumps(payload).encode(),
                      headers={'Content-Type': 'application/json', **protocol.ticket_header(ticket)})
    with identity.urlopen(request, timeout=2) as response:
        return json.loads(response.read())


@contextlib.contextmanager
def silent_listener():
    """Takes connections as the operating system does for a stalled daemon, and never answers."""
    with socket.socket() as server:
        server.bind(('127.0.0.1', 0))
        server.listen(8)
        yield server.getsockname()[1]


def closed_port():
    with socket.socket() as probe:
        probe.bind(('127.0.0.1', 0))
        return probe.getsockname()[1]


def test_a_listener_that_took_the_connection_and_ran_out_of_time_timed_out():
    certificate, _key = generate_identity()
    with silent_listener() as port:
        # Long enough to outlast a paused worker before it reaches the connect.
        assert identity.acquire_ticket_detail('127.0.0.1', port, 'secret', timeout=2.0, certificate=certificate) == (
            None, protocol.TICKET_TIMED_OUT,
        )


def test_a_pause_right_after_connecting_still_reads_as_busy(monkeypatch):
    # The listener took the connection, so a stall on this side must not read
    # as nothing listening, which status reports as a stopped daemon.
    certificate, _key = generate_identity()
    budget = 2.0
    started = []

    class PausedClient(socket.socket):
        def connect(self, address):
            super().connect(address)
            # Paused past the whole budget, counted from the call, so a worker paused before it
            # connects still connects in time, as the listener-only case above allows for too.
            time.sleep(max(0., started[0] + budget + .1 - time.monotonic()))

    with silent_listener() as port:
        monkeypatch.setattr(socket, 'socket', PausedClient)
        started.append(time.monotonic())
        assert identity.acquire_ticket_detail('127.0.0.1', port, 'secret', timeout=budget,
                                              certificate=certificate) == (None, protocol.TICKET_TIMED_OUT)


@pytest.mark.parametrize('error', [TimeoutError('handshake'), OSError(10038, 'not a socket')])
def test_a_deadline_that_fires_just_under_the_budget_still_reads_as_busy(monkeypatch, error):
    # Windows ended real timed waits up to 7 ms early, and when the deadline
    # closes the socket the failure says nothing about time.
    clock = [100.0]

    def stalled(_request, *, timeout, certificate, on_connect):
        on_connect()
        clock[0] += timeout - 0.007
        raise error

    monkeypatch.setattr(identity, 'urlopen', stalled)
    monkeypatch.setattr(identity, 'time', SimpleNamespace(monotonic=lambda: clock[0]))
    assert identity.acquire_ticket_detail('127.0.0.1', 1, 'secret', timeout=1.0, certificate='pin') == (
        None, protocol.TICKET_TIMED_OUT,
    )


def test_a_closed_port_is_unreachable_even_when_it_outlasts_the_budget():
    # Windows keeps retrying a refused local connection for about two seconds.
    certificate, _key = generate_identity()
    assert identity.acquire_ticket_detail('127.0.0.1', closed_port(), 'secret', timeout=0.3, certificate=certificate) == (
        None, protocol.TICKET_UNREACHABLE,
    )


def test_a_listener_with_another_certificate_never_reads_as_busy():
    other, _key = generate_identity()
    with listener() as (port, _certificate, _handler):
        assert identity.acquire_ticket_detail('127.0.0.1', port, 'secret', timeout=2, certificate=other) == (
            None, protocol.TICKET_UNREACHABLE,
        )


def test_a_stalled_daemon_reads_as_running_and_busy(checked_daecore_home):
    certificate, _key = generate_identity()
    with silent_listener() as port:
        publish(checked_daecore_home, port, certificate)
        snapshot = build_snapshot()
    assert (snapshot['alive'], snapshot['health_error']) == (True, 'TimeoutError')


def test_a_daemon_that_left_its_port_reads_as_stopped(checked_daecore_home):
    certificate, _key = generate_identity()
    publish(checked_daecore_home, closed_port(), certificate)
    snapshot = build_snapshot()
    assert (snapshot['alive'], snapshot['health_error']) == (False, 'daemon_credential_unproven')


def test_real_tls_request_and_pin_mismatch(checked_daecore_home, monkeypatch):
    with listener() as (port, certificate, handler):
        publish(checked_daecore_home, port, certificate)
        default_loads = []
        load = ssl.SSLContext.load_default_certs

        def observe(context, *args, **kwargs):
            default_loads.append(context)
            return load(context, *args, **kwargs)

        monkeypatch.setattr(ssl.SSLContext, 'load_default_certs', observe)
        url = protocol.http_url('127.0.0.1', port, '/mcp')
        payload = {'jsonrpc': '2.0', 'id': 1, 'method': 'private', 'params': {'content': 'private'}}
        assert post_jsonrpc(url, payload) == {'jsonrpc': '2.0', 'id': 1, 'result': 'served'}
        assert len(handler.received) == 1
        other, _key = generate_identity()
        publish(checked_daecore_home, port, other)
        with pytest.raises(OSError):
            post_jsonrpc(url, payload)
        assert len(handler.received) == 1
        assert not default_loads, 'Pinned requests must not load the system trust store'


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


def _start_config():
    certificate, key = generate_identity()
    return server_config(Starlette(), host='127.0.0.1', port=0,
                         certificate=certificate, private_key=key, log_level='error')


def test_a_busy_work_folder_delays_startup_instead_of_stopping_it(monkeypatch):
    """A writer holding the folder's lock as staging ends must not strand the private key."""
    area = WorkArea(home())
    holding, release = threading.Event(), threading.Event()

    def hold():
        with publication.staged_file(area) as other, other.publication() as path:
            holding.set()
            release.wait(30)
            path.unlink()

    writer = threading.Thread(target=hold)
    load = uvicorn.Config.load

    def load_then_contend(config):
        load(config)
        writer.start()
        assert holding.wait(30)
        threading.Timer(0.3, release.set).start()

    monkeypatch.setattr(uvicorn.Config, 'load', load_then_contend)
    try:
        _start_config()
    finally:
        release.set()
        writer.join(30)
    assert not tuple(area.root.glob('atomic-file-*.tmp'))


def test_a_private_key_that_cannot_be_removed_stops_the_listener(monkeypatch):
    monkeypatch.setattr(tls, 'STAGING_REMOVAL_SECONDS', 0.1)
    unlink = Path.unlink

    def refuse(path, *args, **kwargs):
        if path.name.startswith('atomic-file-'):
            raise PermissionError(errno.EACCES, 'in use', str(path))
        return unlink(path, *args, **kwargs)

    monkeypatch.setattr(Path, 'unlink', refuse)
    with pytest.raises(OSError, match='listener was not started'):
        _start_config()
