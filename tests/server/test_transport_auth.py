"""The authentication gate on the daemon's real wrapped application.

`test_auth_gate.py` proves the credential rules against a bare inner app.
These tests build the application the way the daemon does, through
`_register_admin_routes_once`, and prove what that wiring guarantees: every
registered route is gated or deliberately public, a refused request opens no
span and holds no demand, the challenge mints single-use tickets without
becoming demand, the health document is tiered by credential, and the
attachment handler trusts the gate's principal instead of re-checking a
header.
"""
from __future__ import annotations

import asyncio
import json

import pytest

from daecore.daemon.attachments import AttachmentRegistry, install_registry
from daecore.daemon.drain import get_controller
from daecore.relay_support import identity, protocol
from daecore.server import attachments as server_attachments
from daecore.server import auth_gate
from daecore.server import health as server_health
from daecore.server import maintenance as server_maintenance
from daecore.server.http import builder as server_http
from tests.server._auth_support import mint_ticket, ticket_header

_SECRET = 'run-secret'
_FULL_HEALTH = {
    'pid': 4321,
    'version': '0.2.0',
    'protocol_version': protocol.RELAY_PROTOCOL_VERSION,
    'runtime_fingerprint': 'fp',
    'started_at': 1_700_000_000.0,
    'drain': {'state': 'active', 'detail': 'private'},
    'daecore_home': 'C:/home',
    'attachments': {'attachments': {'conversation': 1}},
    'readiness': {'phase': 'ready'},
    'transport': {'refused': {}},
    'posture': {'private': True},
}


class _Clock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


@pytest.fixture(autouse=True)
def _isolated_singletons():
    from daecore.daemon.attachments import reset_registry_for_tests
    from daecore.daemon.drain import reset_controller_for_tests

    reset_registry_for_tests()
    reset_controller_for_tests()
    auth_gate.reset_refusal_counters()
    yield
    reset_registry_for_tests()
    reset_controller_for_tests()
    auth_gate.reset_refusal_counters()


def _build_app(monkeypatch, observed: dict):
    from starlette.applications import Starlette
    from starlette.responses import PlainTextResponse
    from starlette.routing import Route

    class _Content:
        """An ASGI endpoint, as the streamable-HTTP transport registers its
        content route: Starlette records no method set for it, so the route
        answers every verb and the gate must cover them all."""

        async def __call__(self, scope, receive, send):
            observed['reached'] = observed.get('reached', 0) + 1
            await PlainTextResponse('served')(scope, receive, send)

    inner = Starlette(routes=[Route('/mcp', _Content())])
    monkeypatch.setattr(server_maintenance, 'maintenance_admission_refusal', lambda: None)
    monkeypatch.setattr(server_health, '_build_health_snapshot', lambda **_kw: dict(_FULL_HEALTH))
    return server_http.wrap_http_app(inner)


def _registry(clock: _Clock | None = None) -> AttachmentRegistry:
    installed = install_registry(AttachmentRegistry(monotonic=clock or _Clock()))
    installed.install_attach_token(_SECRET)
    return installed


def _drive(app, method: str, path: str, *, headers=None, body: bytes = b'{}'):
    async def _run():
        messages = []
        sent = False

        async def receive():
            nonlocal sent
            if not sent:
                sent = True
                return {'type': 'http.request', 'body': body, 'more_body': False}
            return {'type': 'http.disconnect'}

        async def send(message):
            messages.append(dict(message))

        scope = {
            'type': 'http', 'http_version': '1.1', 'method': method, 'path': path,
            'raw_path': path.encode(), 'query_string': b'',
            'headers': [
                (k.lower().encode(), v.encode('latin-1')) for k, v in (headers or {}).items()
            ],
            'scheme': 'http', 'server': ('127.0.0.1', 7424), 'client': ('127.0.0.1', 1234),
            'root_path': '',
        }
        await app(scope, receive, send)
        return messages

    messages = asyncio.run(_run())
    start = next(m for m in messages if m['type'] == 'http.response.start')
    raw = b''.join(m.get('body', b'') for m in messages if m['type'] == 'http.response.body')
    return start['status'], raw


def _ticket(registry) -> dict[str, str]:
    return ticket_header(registry, _SECRET)


def test_public_health_does_not_wait_for_private_resource_construction(monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event

    from daecore.server.lifecycle import get_context

    _registry()
    real_snapshot = server_health._build_health_snapshot
    app = _build_app(monkeypatch, {})
    monkeypatch.setattr(server_health, '_build_health_snapshot', real_snapshot)
    context = get_context()
    read_config = context.config
    consulted_config = Event()

    def config():
        consulted_config.set()
        return read_config()

    monkeypatch.setattr(context, 'config', config)
    with ThreadPoolExecutor(max_workers=1) as worker:
        with context._singleton_lock:
            response = worker.submit(_drive, app, 'GET', protocol.HEALTH_ROUTE)
            # The identity needed to authorize process control must remain
            # readable while another thread constructs the private resources.
            status, body = response.result(timeout=1.0)
    assert status == 200
    payload = json.loads(body)
    assert set(payload) == set(protocol.PUBLIC_HEALTH_FIELDS)
    assert identity.health_identifies_daecore(payload)
    assert not consulted_config.is_set()


def test_public_health_answers_while_mcp_reads_config_under_construction(
    monkeypatch, tmp_path,
):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event
    from types import SimpleNamespace

    import httpx

    from daecore import config
    from daecore.server import tool_requests
    from daecore.server.lifecycle import get_context
    from tests._helpers.serving_index import config_for_index

    monkeypatch.delenv('DAECORE_MCP_TOOL_TIMEOUT_SEC', raising=False)
    monkeypatch.setattr(config, 'load_daemon_config', lambda: config_for_index(tmp_path / 'index.db'))
    _registry()
    real_snapshot = server_health._build_health_snapshot
    app = _build_app(monkeypatch, {})
    monkeypatch.setattr(server_health, '_build_health_snapshot', real_snapshot)
    context = get_context()
    context.config()
    read_config = context.config
    consulted_config, answered = Event(), Event()
    observed = {}

    def config_read():
        consulted_config.set()
        return read_config()

    monkeypatch.setattr(context, 'config', config_read)

    async def scenario():
        async def next_call(_ctx):
            return 'remember'

        async def health():
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app),
                base_url='http://localhost',
            ) as client:
                response = await client.get(protocol.HEALTH_ROUTE)
            observed['status'] = response.status_code
            observed['payload'] = response.json()
            answered.set()

        ctx = SimpleNamespace(method='tools/call', params={'name': 'remember', 'arguments': {}})
        middleware = tool_requests.ToolRequestMiddleware()
        tool = asyncio.create_task(middleware(ctx, next_call))
        read = asyncio.create_task(health())
        await asyncio.wait_for(asyncio.gather(tool, read), timeout=5.0)

    with ThreadPoolExecutor(max_workers=1) as worker:
        with context._singleton_lock:
            running = worker.submit(asyncio.run, scenario())
            assert consulted_config.wait(2.0), 'MCP middleware did not consult configuration'
            within_budget = answered.wait(2.0)
        # Release the construction lock before waiting for cleanup, including
        # when the current implementation misses the health budget.
        running.result(timeout=7.0)

    assert within_budget, 'public health missed its two-second budget'
    assert observed['status'] == 200
    assert set(observed['payload']) == set(protocol.PUBLIC_HEALTH_FIELDS)
    assert identity.health_identifies_daecore(observed['payload'])


_STREAMABLE_HTTP_VERBS = frozenset({'GET', 'POST', 'DELETE'})


class TestRouteEnumeration:
    def test_every_registered_route_is_gated_or_explicitly_public(self, monkeypatch):
        _registry()
        app = _build_app(monkeypatch, {})

        public = set()
        gated = set()
        for route in app.routes:
            # A route without a method set is the streamable-HTTP transport's
            # ASGI endpoint; it answers the transport's three verbs.
            methods = route.methods if route.methods is not None else _STREAMABLE_HTTP_VERBS
            for method in sorted(methods):
                if method == 'HEAD':
                    continue
                target = public if auth_gate.required_scope(route.path, method) is None else gated
                target.add((route.path, method))

        assert public == {(protocol.HEALTH_ROUTE, 'GET'), (protocol.ATTACH_ROUTE_CHALLENGE, 'POST')}
        assert gated >= {
            (protocol.MCP_ROUTE, 'GET'), (protocol.MCP_ROUTE, 'POST'), (protocol.MCP_ROUTE, 'DELETE'),
            (protocol.ATTACH_ROUTE_ACQUIRE, 'POST'), (protocol.ATTACH_ROUTE_RENEW, 'POST'),
            (protocol.ATTACH_ROUTE_RELEASE, 'POST'), (protocol.ATTACH_ROUTE_READY, 'POST'),
            ('/retrieval', 'POST'), ('/admin/replace', 'POST'),
            ('/admin/maintenance/quiesce', 'POST'), ('/admin/maintenance/reopen', 'POST'),
        }
        # The installed profiles sweep every route without a credential from a
        # table the verifier owns; a route registered here but absent there
        # would ship unswept, so the two sets are pinned equal. The verifier is
        # a package under `scripts/`, which is importable for this test only.
        from pathlib import Path

        monkeypatch.syspath_prepend(Path(__file__).resolve().parents[2] / 'scripts')
        from installation_verifier import runner as verifier_runner

        swept = {
            (path, method) for method, path, _expected in verifier_runner.UNAUTHENTICATED_ROUTE_SWEEP
        }
        assert swept == public | gated
        assert {
            (path, method): expected
            for method, path, expected in verifier_runner.UNAUTHENTICATED_ROUTE_SWEEP
            if (path, method) in gated
        } == dict.fromkeys(gated, 401)

    def test_the_gate_is_the_outermost_wrapper(self, monkeypatch):
        _registry()
        app = _build_app(monkeypatch, {})

        assert type(app).__name__ == 'AuthenticationGateASGI'


class TestChallenge:
    def test_issues_this_buckets_answer_without_demand_or_drain_accounting(
        self, monkeypatch,
    ):
        registry = _registry()
        observed: dict = {}
        app = _build_app(monkeypatch, observed)
        client_nonce = protocol.new_nonce()

        status, raw = _drive(
            app, 'POST', protocol.ATTACH_ROUTE_CHALLENGE,
            body=json.dumps({'nonce': client_nonce}).encode(),
        )
        body = json.loads(raw)

        assert status == 200
        assert protocol.is_nonce(body['nonce'])
        assert protocol.challenge_answer_matches(_SECRET, client_nonce, body['nonce'])
        assert 'proof' not in body
        assert body['ttl_sec'] == protocol.CHALLENGE_TTL_SEC
        assert observed == {}
        assert get_controller().active_request_count == 0
        assert registry.snapshot()['active_requests'] == 0

    def test_answers_while_draining_so_authenticated_frames_reach_the_drain_gate(
        self, monkeypatch,
    ):
        registry = _registry()
        app = _build_app(monkeypatch, {})
        get_controller().request_drain()

        status, _raw = _drive(
            app, 'POST', protocol.ATTACH_ROUTE_CHALLENGE,
            body=json.dumps({'nonce': protocol.new_nonce()}).encode(),
        )
        assert status == 200

        status, raw = _drive(app, 'POST', protocol.MCP_ROUTE, headers=_ticket(registry))
        assert status == 503
        assert json.loads(raw)['error'] == protocol.DRAIN_REFUSAL_ERROR

    @pytest.mark.parametrize('body', [b'{}', b'not json', b'{"nonce": "short"}', b'[]'])
    def test_a_bad_nonce_is_refused_with_400(self, monkeypatch, body):
        _registry()
        app = _build_app(monkeypatch, {})

        status, _raw = _drive(app, 'POST', protocol.ATTACH_ROUTE_CHALLENGE, body=body)

        assert status == 400

    def test_without_a_registry_the_challenge_is_unavailable(self, monkeypatch):
        app = _build_app(monkeypatch, {})

        status, _raw = _drive(
            app, 'POST', protocol.ATTACH_ROUTE_CHALLENGE,
            body=json.dumps({'nonce': protocol.new_nonce()}).encode(),
        )

        assert status == 503


class TestNegativeMatrix:
    @pytest.mark.parametrize('headers', [
        {},
        {'Authorization': 'Basic abc'},
        {'Authorization': 'Bearer'},
        {'Authorization': f'Bearer {_SECRET}'},
        {'X-Daecore-Attach': _SECRET},
        {'Authorization': 'Bearer ' + 'x' * 65_536},
    ])
    def test_refused_content_requests_never_reach_the_route_or_hold_demand(
        self, monkeypatch, headers,
    ):
        registry = _registry()
        observed: dict = {}
        app = _build_app(monkeypatch, observed)

        status, _raw = _drive(app, 'POST', protocol.MCP_ROUTE, headers=headers)

        assert status == 401
        assert observed == {}
        assert get_controller().active_request_count == 0
        assert registry.snapshot()['active_requests'] == 0

    def test_a_ticket_is_spent_by_its_first_use(self, monkeypatch):
        registry = _registry()
        observed: dict = {}
        app = _build_app(monkeypatch, observed)
        header = _ticket(registry)

        assert _drive(app, 'POST', protocol.MCP_ROUTE, headers=header)[0] == 200
        assert _drive(app, 'POST', protocol.MCP_ROUTE, headers=header)[0] == 401
        assert observed['reached'] == 1

    def test_a_ticket_older_than_its_window_is_refused(self, monkeypatch):
        clock = _Clock()
        registry = _registry(clock)
        app = _build_app(monkeypatch, {})
        header = _ticket(registry)
        clock.now += 2 * protocol.CHALLENGE_TTL_SEC

        assert _drive(app, 'POST', protocol.MCP_ROUTE, headers=header)[0] == 401

    def test_a_ticket_for_a_stale_run_secret_is_refused_after_rotation(self, monkeypatch):
        registry = _registry()
        observed: dict = {}
        app = _build_app(monkeypatch, observed)
        stale = _ticket(registry)

        registry.install_attach_token('next-run-secret')

        assert _drive(app, 'POST', protocol.MCP_ROUTE, headers=stale)[0] == 401
        fresh = protocol.ticket_header(mint_ticket(registry, 'next-run-secret'))
        assert _drive(app, 'POST', protocol.MCP_ROUTE, headers=fresh)[0] == 200
        assert observed['reached'] == 1

    def test_refusals_land_before_the_drain_gate(self, monkeypatch):
        _registry()
        app = _build_app(monkeypatch, {})
        get_controller().request_drain()

        status, raw = _drive(app, 'POST', protocol.MCP_ROUTE)

        # An unauthenticated caller learns nothing about drain state: the
        # answer is the gate's 401, not the drain gate's 503.
        assert status == 401
        assert protocol.is_unauthenticated_refusal(json.loads(raw))

    def test_without_a_registry_every_credential_fails_closed(self, monkeypatch):
        app = _build_app(monkeypatch, {})

        assert _drive(
            app, 'POST', protocol.MCP_ROUTE, headers={'Authorization': 'Bearer v1.a.b.c'},
        )[0] == 401


class TestHealthTiers:
    def test_unauthenticated_health_is_exactly_the_public_field_set(self, monkeypatch):
        _registry()
        app = _build_app(monkeypatch, {})

        status, raw = _drive(app, 'GET', protocol.HEALTH_ROUTE, body=b'')
        body = json.loads(raw)

        assert status == 200
        assert set(body) == set(protocol.PUBLIC_HEALTH_FIELDS)
        assert body['drain'] == {'state': 'active'}
        assert 'daecore_home' not in body

    def test_the_credential_unlocks_the_full_document(self, monkeypatch):
        registry = _registry()
        app = _build_app(monkeypatch, {})

        status, raw = _drive(
            app, 'GET', protocol.HEALTH_ROUTE, headers=_ticket(registry), body=b'',
        )

        assert status == 200
        assert json.loads(raw) == _FULL_HEALTH

    def test_a_wrong_credential_still_serves_the_public_tier(self, monkeypatch):
        _registry()
        app = _build_app(monkeypatch, {})

        status, raw = _drive(
            app, 'GET', protocol.HEALTH_ROUTE, headers={'Authorization': 'Bearer v1.a.b.c'}, body=b'',
        )

        assert status == 200
        assert set(json.loads(raw)) == set(protocol.PUBLIC_HEALTH_FIELDS)


class TestAttachRoutesTrustTheGate:
    @pytest.fixture
    def ready(self, monkeypatch):
        monkeypatch.setattr(
            server_attachments, '_attach_ready_wait',
            lambda _wait: {'phase': 'ready', 'posture': 'model-free'},
        )

    def test_a_ticket_alone_reaches_the_readiness_boundary(self, monkeypatch, ready):
        registry = _registry()
        app = _build_app(monkeypatch, {})

        status, _raw = _drive(
            app, 'POST', protocol.ATTACH_ROUTE_READY,
            headers=_ticket(registry), body=b'{"wait_sec": 1}',
        )

        assert status == 200

    def test_no_credential_is_refused_by_the_gate_not_the_handler(self, monkeypatch, ready):
        _registry()
        app = _build_app(monkeypatch, {})

        status, raw = _drive(app, 'POST', protocol.ATTACH_ROUTE_READY, body=b'{"wait_sec": 1}')

        assert status == 401
        assert b'attachment authentication failed' not in raw
