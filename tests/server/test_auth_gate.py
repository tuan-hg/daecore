"""The one authentication gate: who passes, who is refused, and what they see.

The gate is a pure ASGI wrapper driven here with a minimal scope, so these
tests prove the credential rules, the public health tier, the refusal
envelope an old relay forwards to its host, and the content-free refusal
tallies — without a network or a daemon.
"""
from __future__ import annotations

import asyncio
import json

import pytest

from daecore.relay_support import protocol
from daecore.server import auth_gate

_SECRET = 'per-run-attach-secret'
_TICKET = 'ticket-under-test'


@pytest.fixture(autouse=True)
def _fresh_counters():
    auth_gate.reset_refusal_counters()
    yield
    auth_gate.reset_refusal_counters()


def _verify_ticket(ticket: str) -> bool:
    return ticket == _TICKET


async def _inner(scope, receive, send):
    principal = scope.get(auth_gate.PRINCIPAL_SCOPE_KEY)
    payload = json.dumps({
        'passed': True,
        'credential': principal.credential if principal else None,
        'scopes': sorted(principal.scopes) if principal else None,
    }).encode()
    await send({
        'type': 'http.response.start', 'status': 200,
        'headers': [(b'content-type', b'application/json')],
    })
    await send({'type': 'http.response.body', 'body': payload, 'more_body': False})


def _drive(method: str, path: str, *, headers=None, body: bytes = b'', chunks=None):
    app = auth_gate.AuthenticationGateASGI(
        _inner, verify_ticket=_verify_ticket,
    )

    async def run():
        messages = []
        pending = list(chunks) if chunks is not None else [body]

        async def receive():
            if pending:
                chunk = pending.pop(0)
                return {'type': 'http.request', 'body': chunk, 'more_body': bool(pending)}
            return {'type': 'http.disconnect'}

        async def send(message):
            messages.append(dict(message))

        scope = {
            'type': 'http', 'http_version': '1.1', 'method': method, 'path': path,
            'raw_path': path.encode(), 'query_string': b'',
            'headers': [(k.lower().encode(), v.encode('latin-1')) for k, v in (headers or {}).items()],
            'scheme': 'http', 'server': ('127.0.0.1', 7424), 'client': ('127.0.0.1', 1234),
            'root_path': '',
        }
        await app(scope, receive, send)
        return messages

    messages = asyncio.run(run())
    start = next(m for m in messages if m['type'] == 'http.response.start')
    raw = b''.join(m.get('body', b'') for m in messages if m['type'] == 'http.response.body')
    header_map = {k.decode(): v.decode() for k, v in start['headers']}
    return start['status'], header_map, json.loads(raw) if raw else None


def _bearer(ticket: str = _TICKET) -> dict[str, str]:
    return {protocol.AUTHORIZATION_HEADER: f'{protocol.BEARER_SCHEME} {ticket}'}


class TestPublicTier:
    def test_health_get_passes_without_any_credential(self):
        status, _headers, body = _drive('GET', '/health')

        assert status == 200
        assert body == {'passed': True, 'credential': None, 'scopes': None}

    def test_health_get_with_a_valid_bearer_carries_the_principal(self):
        status, _headers, body = _drive('GET', '/health', headers=_bearer())

        assert status == 200
        assert body['credential'] == 'bearer'
        assert body['scopes'] == ['admin', 'attach', 'content']

    def test_health_with_a_wrong_bearer_still_serves_the_public_tier(self):
        status, _headers, body = _drive('GET', '/health', headers=_bearer('stale-run'))

        assert status == 200
        assert body['credential'] is None


class TestBearer:
    @pytest.mark.parametrize('method,path', [
        ('POST', '/mcp'), ('GET', '/mcp'), ('POST', '/retrieval'),
        ('POST', '/attach'), ('POST', '/attach/renew'), ('POST', '/attach/release'),
        ('POST', '/attach/ready'), ('POST', '/admin/replace'),
        ('POST', '/admin/maintenance/quiesce'), ('POST', '/admin/maintenance/reopen'),
        ('GET', '/unknown/route'), ('POST', '/health'),
    ])
    def test_every_non_public_route_refuses_without_a_credential(self, method, path):
        status, headers, _body = _drive(method, path, body=b'{}')

        assert status == 401
        assert headers['www-authenticate'] == auth_gate.WWW_AUTHENTICATE

    @pytest.mark.parametrize('path', ['/mcp', '/retrieval', '/attach', '/admin/replace'])
    def test_a_valid_bearer_passes_everywhere(self, path):
        status, _headers, body = _drive('POST', path, headers=_bearer(), body=b'{}')

        assert status == 200
        assert body['credential'] == 'bearer'

    def test_a_wrong_bearer_is_refused_and_counted_as_invalid(self):
        status, _headers, _body = _drive('POST', '/mcp', headers=_bearer('wrong'), body=b'{}')

        assert status == 401
        assert auth_gate.refusal_snapshot()['refused'][auth_gate.REFUSAL_INVALID] == 1

    def test_a_non_bearer_authorization_scheme_is_invalid_not_absent(self):
        status, _headers, _body = _drive(
            'POST', '/mcp', headers={'Authorization': 'Basic abc'}, body=b'{}',
        )

        assert status == 401
        snapshot = auth_gate.refusal_snapshot()['refused']
        assert snapshot[auth_gate.REFUSAL_INVALID] == 1
        assert snapshot[auth_gate.REFUSAL_UNAUTHENTICATED] == 0

    def test_bearer_scheme_is_case_insensitive_and_whitespace_tolerant(self):
        status, _headers, body = _drive(
            'POST', '/mcp', headers={'Authorization': f'  bearer   {_TICKET}  '}, body=b'{}',
        )

        assert status == 200
        assert body['credential'] == 'bearer'


class TestRefusalEnvelope:
    def test_mcp_refusal_is_a_jsonrpc_error_echoing_the_request_id(self):
        frame = {'jsonrpc': '2.0', 'id': 17, 'method': 'tools/call', 'params': {}}

        status, headers, body = _drive('POST', '/mcp', body=json.dumps(frame).encode())

        assert status == 401
        assert headers['content-type'] == 'application/json'
        assert body['jsonrpc'] == '2.0' and body['id'] == 17
        assert body['error']['code'] == protocol.UNAUTHENTICATED_ERROR_CODE
        assert body['error']['data'] == {
            'kind': protocol.UNAUTHENTICATED_KIND, 'reconnect_required': True,
        }
        assert 'reconnect' in body['error']['message'].lower()

    def test_mcp_refusal_reads_a_chunked_body_to_find_the_id(self):
        frame = json.dumps({'jsonrpc': '2.0', 'id': 'abc', 'method': 'ping'}).encode()

        _status, _headers, body = _drive(
            'POST', '/mcp', chunks=[frame[:10], frame[10:]],
        )

        assert body['id'] == 'abc'

    def test_an_unparseable_or_oversized_body_yields_a_null_id(self):
        _status, _headers, body = _drive('POST', '/mcp', body=b'not json')
        assert body['id'] is None

        huge = b'{"id": 1, "pad": "' + b'x' * (auth_gate._MAX_REFUSED_BODY_BYTES + 1) + b'"}'
        _status, _headers, body = _drive('POST', '/mcp', body=huge)
        assert body['id'] is None

    def test_non_mcp_refusals_carry_the_typed_kind_without_jsonrpc_framing(self):
        status, _headers, body = _drive('POST', '/admin/replace', body=b'{}')

        assert status == 401
        assert body == {'error': 'authentication required', 'kind': protocol.UNAUTHENTICATED_KIND}

    def test_a_refused_mcp_get_stream_does_not_read_a_body(self):
        status, _headers, body = _drive('GET', '/mcp')

        assert status == 401
        assert body['id'] is None


class TestCounters:
    def test_unauthenticated_mcp_calls_are_flagged_as_a_suspected_legacy_relay(self):
        _drive('POST', '/mcp', body=b'{}')
        _drive('POST', '/mcp', body=b'{}')
        _drive('POST', '/admin/replace', body=b'{}')

        snapshot = auth_gate.refusal_snapshot()
        assert snapshot['refused'][auth_gate.REFUSAL_UNAUTHENTICATED] == 3
        assert snapshot['mcp_unauthenticated'] == 2
        assert snapshot['legacy_relay_suspected'] is True

    def test_the_suspected_legacy_relay_signal_decays_after_the_window(self):
        now = [1000.0]
        counters = auth_gate.RefusalCounters(monotonic=lambda: now[0])
        counters.record(auth_gate.REFUSAL_UNAUTHENTICATED, path='/mcp')
        assert counters.snapshot()['legacy_relay_suspected'] is True

        now[0] += auth_gate.LEGACY_RELAY_WINDOW_SEC
        assert counters.snapshot()['legacy_relay_suspected'] is True
        now[0] += 0.01
        snapshot = counters.snapshot()
        assert snapshot['legacy_relay_suspected'] is False
        assert snapshot['mcp_unauthenticated'] == 1

        counters.record(auth_gate.REFUSAL_UNAUTHENTICATED, path='/mcp')
        assert counters.snapshot()['legacy_relay_suspected'] is True
        counters.reset()
        assert counters.snapshot()['legacy_relay_suspected'] is False

    def test_counters_hold_no_paths_headers_or_bodies(self):
        _drive('POST', '/mcp', headers=_bearer('secret-looking-value'), body=b'{"id": 5}')

        text = json.dumps(auth_gate.refusal_snapshot())
        assert 'secret-looking-value' not in text
        assert '/mcp' not in text


class TestScopes:
    def test_required_scope_table(self):
        assert auth_gate.required_scope('/health', 'GET') is None
        assert auth_gate.required_scope('/health', 'POST') == auth_gate.SCOPE_CONTENT
        assert auth_gate.required_scope('/attach', 'POST') == auth_gate.SCOPE_ATTACH
        assert auth_gate.required_scope('/attach/ready', 'POST') == auth_gate.SCOPE_ATTACH
        assert auth_gate.required_scope('/attach/challenge', 'POST') is None
        assert auth_gate.required_scope('/attach/challenge', 'GET') == auth_gate.SCOPE_ATTACH
        assert auth_gate.required_scope('/attachment', 'POST') == auth_gate.SCOPE_CONTENT
        assert auth_gate.required_scope('/admin/replace', 'POST') == auth_gate.SCOPE_ADMIN
        assert auth_gate.required_scope('/mcp', 'POST') == auth_gate.SCOPE_CONTENT
        assert auth_gate.required_scope('/anything', 'GET') == auth_gate.SCOPE_CONTENT

    def test_a_principal_without_the_scope_is_refused_and_counted(self, monkeypatch):
        narrow = auth_gate.Principal('app', frozenset({auth_gate.SCOPE_CONTENT}), 'bearer')
        monkeypatch.setattr(
            auth_gate, 'authenticate',
            lambda headers, *, verify_ticket: (narrow, None),
        )

        status, _headers, _body = _drive('POST', '/admin/replace', headers=_bearer(), body=b'{}')

        assert status == 401
        assert auth_gate.refusal_snapshot()['refused'][auth_gate.REFUSAL_SCOPE] == 1
