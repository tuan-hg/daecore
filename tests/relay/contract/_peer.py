"""A controlled HTTPS peer. Check the wire before scripting any MCP outcome."""
from __future__ import annotations

import json
import os
import secrets
import threading
import time
import traceback
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler

from daecore.daemon import pidfile
from daecore.daemon.attachments import AttachmentRegistry
from daecore.relay_support.protocol import LIFECYCLE_MAINTENANCE_KIND, unauthenticated_jsonrpc_error
from daecore.server.auth_gate import authenticate
from tests._helpers.daemon_tls import tls_context
from tests.relay._attachment_support import current_pidfile_document
from tests.relay._support import TLS_CERTIFICATES, run_http_server
from tests.relay.contract._process import WAIT, result

VERSION = '2026-07-28'
MCP = 'io.modelcontextprotocol/'
INSTRUCTIONS = 'Fixture guidance — use the current workspace.'
INFO = {'name': 'daecore', 'version': '1.2.3'}
DISCOVERY = {
    'resultType': 'complete', 'supportedVersions': [VERSION],
    'capabilities': {'tools': {}, 'resources': {}, 'prompts': {}},
    'instructions': INSTRUCTIONS, '_meta': {MCP + 'serverInfo': INFO},
}


class Generation:
    def __init__(self, certificate, ttl, context=None):
        self.certificate = certificate
        self.context = context
        self.token = secrets.token_hex(32)
        self.registry = AttachmentRegistry(lease_ttl_sec=ttl)
        self.registry.install_attach_token(self.token)
        self.acquired = threading.Event()
        self.readiness_checked = threading.Event()
        self.renewed = threading.Event()
        self.released = threading.Event()
        self.leases = []
        self.lease_keys = []
        self.renewals = []
        self.releases = []
        self.frames = []
        self.tickets = []
        self.challenges = []
        self.connections = []
        self.health_pid = os.getpid()

    def count(self):
        return self.registry.snapshot()['attachments']['conversation']

    def wait_count(self, expected):
        deadline = time.monotonic() + WAIT
        while self.count() != expected:
            if time.monotonic() >= deadline:
                raise AssertionError(f'Expected {expected} live leases, saw {self.count()}')
            time.sleep(0.05)


class Peer:
    def __init__(self, home, host, port, ttl):
        self.home = home
        self.url = f'https://{host}:{port}/mcp'
        self.port = port
        self.ttl = ttl
        self.generations = [Generation(TLS_CERTIFICATES[port], ttl)]
        self.errors = []
        self.requests = []
        self.respond = None
        self.challenge = None
        self.readiness = None
        self.refuse_bare_discovery = False
        self.drop_renewal = False
        self.drop_acquire_reply = False
        self.refuse_leases = False
        self.close_after = set()
        self.publish()

    @property
    def current(self):
        return self.generations[-1]

    def publish(self, **changes):
        record = json.loads(current_pidfile_document(
            pid=os.getpid(), port=self.port, runtime_fingerprint=f'build-{len(self.generations)}',
            tls_certificate=self.current.certificate, attach_token=self.current.token,
        ))
        pidfile.write_pidfile(self.home / 'daemon.pid', {**record, **changes})

    def replace(self):
        """Rotate the listener identity at the same address. Old sockets retain their owner."""
        certificate, context = tls_context()
        self.generations.append(Generation(certificate, self.ttl, context))
        self.publish()

    def matching(self, method):
        return [f for g in self.generations for f in g.frames if f['method'] == method]

    def verify(self):
        assert not self.errors, self.errors
        log = self.home / 'relay.stderr'
        output = log.read_bytes() if log.exists() else b''
        for generation in self.generations:
            for routes in generation.connections:
                assert routes.count('/attach/challenge') <= 1
                assert all(path in {'/health', '/attach/challenge'} for path in routes[:-1])
            assert len(set(generation.challenges)) == len(generation.challenges)
            assert len(set(generation.tickets)) == len(generation.tickets)
            assert generation.token.encode() not in output
            assert all(ticket.encode() not in output for ticket in generation.tickets)
            for key in set(generation.lease_keys) - {None}:
                assert key.encode() not in output
                assert key not in generation.challenges and key not in json.dumps(generation.frames)


class _Handler(BaseHTTPRequestHandler):
    protocol_version = 'HTTP/1.1'
    disable_nagle_algorithm = True

    def log_message(self, *_args):
        pass

    def setup(self):
        super().setup()
        self.connection.settimeout(WAIT)
        self.generation = self.peer.current
        self.routes = []
        # The loopback server defers the handshake until the first read.
        if self.generation.context is not None:
            self.connection.context = self.generation.context

    def reply(self, value, *, status=200, media='application/json'):
        data = value if isinstance(value, bytes) else json.dumps(value).encode()
        self.send_response(status)
        if self.path in self.peer.close_after:
            self.send_header('Connection', 'close')
            self.close_connection = True
        self.send_header('Content-Type', media)
        self.send_header('Content-Length', str(len(data)))
        self.end_headers()
        self.wfile.write(data)
        return True

    def record(self):
        self.peer.requests.append(self.path)
        if not self.routes:
            self.generation.connections.append(self.routes)
        self.routes.append(self.path)

    def do_GET(self):
        self.record()
        if self.generation.token in str(self.headers):
            self.peer.errors.append('raw secret in health request')
        if self.path != '/health' or 'Authorization' in self.headers:
            self.peer.errors.append('unexpected GET or credential sent on public health')
        self.reply({'pid': self.generation.health_pid, 'drain': {'state': 'running'}, 'version': '1'})

    def do_POST(self):
        self.record()
        try:
            self.dispatch()
        except Exception as exc:  # noqa: BLE001 - propagate handler failures to the pytest thread
            # Thread exceptions otherwise reach pytest as a bare AssertionError().
            # Preserve the failed check without including request data or tickets.
            frames = traceback.extract_tb(exc.__traceback__)
            self.peer.errors.append((type(exc).__name__, [(frame.name, frame.lineno) for frame in frames]))
            self.close_connection = True

    def dispatch(self):
        g = self.generation
        raw = self.rfile.read(int(self.headers['Content-Length']))
        assert g.token not in str(self.headers) and g.token.encode() not in raw
        payload = json.loads(raw)
        if self.path == '/attach/challenge':
            assert 'Authorization' not in self.headers and set(payload) == {'nonce'}
            nonce = payload['nonce']
            g.challenges.append(nonce)
            answer = g.registry.issue_challenge(nonce)
            assert answer is not None
            if challenge := self.peer.challenge:
                answer = challenge(answer)
            self.reply({'nonce': answer})
            return
        if self.peer.refuse_bare_discovery and self.path == '/mcp':
            assert 'Authorization' not in self.headers and payload['method'] == 'server/discover'
            g.frames.append(payload)
            self.reply(unauthenticated_jsonrpc_error(payload['id']), status=401)
            return
        assert len(self.headers.get_all('Authorization') or ()) == 1
        headers = {'authorization': self.headers['Authorization']}
        principal, failure = authenticate(headers, verify_ticket=g.registry.ticket_valid)
        assert principal is not None and failure is None
        g.tickets.append(headers['authorization'].split()[-1])
        if self.path == '/attach' and self.peer.refuse_leases:
            self.reply({'kind': LIFECYCLE_MAINTENANCE_KIND}, status=503)
        elif self.path == '/attach':
            assert payload['kind'] == 'conversation'
            key = payload.get('lease_key')
            lease = g.registry.acquire('conversation', lease_key=key)
            g.lease_keys.append(key)
            g.leases.append(lease['attachment_id'])
            if self.peer.drop_acquire_reply:
                self.peer.drop_acquire_reply = False
                self.close_connection = True
                return
            self.reply(lease)
            g.acquired.set()
        elif self.path == '/attach/renew':
            if self.peer.drop_renewal:
                self.peer.drop_renewal = False
                self.close_connection = True
                return
            lease = g.registry.renew(payload['attachment_id'])
            assert lease is not None
            g.renewals.append(payload['attachment_id'])
            self.reply(lease)
            g.renewed.set()
        elif self.path == '/attach/release':
            assert g.registry.release(payload['attachment_id'])
            g.releases.append(payload['attachment_id'])
            self.reply({'released': True})
            g.released.set()
        elif self.path == '/attach/ready':
            readiness = self.peer.readiness() if self.peer.readiness else {'phase': 'ready'}
            self.reply({'readiness': readiness})
            g.readiness_checked.set()
        else:
            assert self.path == '/mcp'
            g.frames.append(payload)
            method = payload['method']
            assert self.headers.get_content_type() == 'application/json'
            assert {item.strip() for item in self.headers['Accept'].split(',')} >= {
                'application/json', 'text/event-stream',
            }
            assert self.headers.get('MCP-Protocol-Version') == VERSION
            assert self.headers.get('Mcp-Method') == method
            assert self.headers.get('Mcp-Session-Id') is None
            assert payload['params']['_meta'][MCP + 'protocolVersion'] == VERSION
            key = {'tools/call': 'name', 'resources/read': 'uri', 'prompts/get': 'name'}.get(method)
            name = payload['params'].get(key) if key else None
            assert self.headers.get('Mcp-Name') == (name if isinstance(name, str) and name else None)
            if self.peer.respond and self.peer.respond(self, payload):
                return
            value = DISCOVERY if method == 'server/discover' else {'echo': payload['id']}
            self.reply(result(payload['id'], value))


@contextmanager
def serving(relay, *, ttl=60):
    class Handler(_Handler):
        pass

    peer = None
    try:
        with run_http_server(Handler) as (host, port):
            peer = Peer(relay.home, host, port, ttl)
            Handler.peer = peer
            yield peer
    finally:
        if peer is not None:
            peer.verify()
