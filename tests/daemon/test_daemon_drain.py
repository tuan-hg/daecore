"""Graceful drain protocol regression coverage.

State machine: ACTIVE -> DRAINING -> {DRAINED | FORCED}, one-way per process.
Gate semantics: only ACTIVE accepts new traffic; everything else returns 503.
Replace endpoint: triggers drain, blocks until terminal, returns final state.
Downgrade refusal: target version older than current is rejected at the
runtime-replacement boundary so an explicit update cannot install a regression.
"""
from __future__ import annotations

import asyncio
import json
import sys
import threading
import time
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / 'src'
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from daecore.daemon.drain import (  # noqa: E402
    DEFAULT_FORCE_CLOSE_TIMEOUT_SEC,
    DrainController,
    DrainState,
    _is_downgrade,
    get_controller,
    reset_controller_for_tests,
)


class DrainStateMachineTests:
    def test_initial_state_is_active_and_accepts_requests(self):
        c = DrainController()
        assert c.state == DrainState.ACTIVE
        assert c.is_accepting_requests() is True
        assert c.drain_started_at is None

    def test_request_drain_transitions_active_to_draining(self):
        c = DrainController()
        assert c.request_drain() is True
        assert c.state == DrainState.DRAINING
        assert c.is_accepting_requests() is False
        assert c.drain_started_at is not None

    def test_concurrent_replace_requests_idempotent(self):
        """Second request_drain returns False; state stays DRAINING."""
        c = DrainController()
        assert c.request_drain() is True
        assert c.request_drain() is False
        assert c.state == DrainState.DRAINING

    def test_drain_completes_when_in_flight_drops_to_zero(self):
        """wait_for_drain reaches DRAINED after every admitted request exits."""
        c = DrainController(force_close_timeout_sec=2.0, poll_interval_sec=0.01)
        for _ in range(3):
            assert c.try_admit_request() is True
        c.request_drain()

        worker = threading.Thread(
            target=lambda: [c.finish_request() for _ in range(3)],
        )
        worker.start()
        final = c.wait_for_drain()
        worker.join(timeout=1.0)
        assert final == DrainState.DRAINED
        assert c.state == DrainState.DRAINED
        assert c.drain_ended_at is not None

    def test_force_close_fires_when_in_flight_stays_positive(self):
        """30s default trimmed to 0.2s for the test; final state must be FORCED."""
        c = DrainController(force_close_timeout_sec=0.2, poll_interval_sec=0.01)
        assert c.try_admit_request() is True
        c.request_drain()
        final = c.wait_for_drain()
        c.finish_request()
        assert final == DrainState.FORCED
        assert c.state == DrainState.FORCED
        # Force-close fires no earlier than the budget.
        elapsed = c.drain_ended_at - c.drain_started_at
        assert elapsed >= 0.2

    def test_wait_for_drain_noop_when_active(self):
        """Calling wait_for_drain before request_drain returns ACTIVE untouched."""
        c = DrainController()
        result = c.wait_for_drain()
        assert result == DrainState.ACTIVE
        assert c.state == DrainState.ACTIVE


class DrainGateTests:
    """Covers the request-gate contract used by the Starlette middleware.

    `is_accepting_requests()` is the predicate the middleware reads on
    every inbound request to decide whether to short-circuit with 503.
    """

    def test_active_accepts_requests(self):
        c = DrainController()
        assert c.is_accepting_requests() is True

    def test_admission_is_registered_before_a_concurrent_drain_can_finish(self):
        """A request is either counted or refused; no check/register gap exists."""
        c = DrainController(force_close_timeout_sec=1.0, poll_interval_sec=0.001)
        assert c.try_admit_request() is True
        assert c.active_request_count == 1

        assert c.request_drain() is True
        assert c.try_admit_request() is False

        released = threading.Event()

        def finish_request() -> None:
            time.sleep(0.02)
            c.finish_request()
            released.set()

        worker = threading.Thread(target=finish_request)
        worker.start()
        try:
            assert c.wait_for_drain() is DrainState.DRAINED
        finally:
            worker.join(timeout=1.0)

        assert released.is_set()
        assert c.active_request_count == 0

    def test_draining_rejects_new_requests(self):
        c = DrainController()
        c.request_drain()
        assert c.is_accepting_requests() is False

    def test_drained_rejects_new_requests(self):
        c = DrainController(force_close_timeout_sec=0.1, poll_interval_sec=0.01)
        c.request_drain()
        c.wait_for_drain()
        assert c.state == DrainState.DRAINED
        assert c.is_accepting_requests() is False

    def test_forced_rejects_new_requests(self):
        c = DrainController(force_close_timeout_sec=0.1, poll_interval_sec=0.01)
        assert c.try_admit_request() is True
        c.request_drain()
        c.wait_for_drain()
        c.finish_request()
        assert c.state == DrainState.FORCED
        assert c.is_accepting_requests() is False


class ReplaceEndpointDrainTests:
    def test_admin_request_is_not_part_of_content_admission(self):
        """An admin-triggered drain waits only for admitted content work."""
        c = DrainController(force_close_timeout_sec=0.5, poll_interval_sec=0.01)
        c.request_drain()
        final = c.wait_for_drain()

        assert final == DrainState.DRAINED
        assert c.state == DrainState.DRAINED

    def test_health_snapshot_reports_runtime_fingerprint(self, monkeypatch):
        """Launchers need this to reject same-version stale daemons after reinstall."""
        from daecore.server import transport as server_daemon

        monkeypatch.setattr(
            server_daemon,
            "runtime_fingerprint",
            lambda: "runtime-current",
            raising=False,
        )

        assert server_daemon._build_health_snapshot()["runtime_fingerprint"] == "runtime-current"


class DowngradeRefusedTests:
    def test_older_target_is_downgrade(self):
        assert _is_downgrade('0.0.9', '0.1.0') is True
        assert _is_downgrade('0.1.0', '0.2.0') is True
        assert _is_downgrade('1.0.0', '2.0.0') is True

    def test_same_version_is_not_downgrade(self):
        assert _is_downgrade('0.1.0', '0.1.0') is False

    def test_newer_target_is_not_downgrade(self):
        assert _is_downgrade('0.2.0', '0.1.0') is False
        assert _is_downgrade('1.0.0', '0.9.9') is False

    def test_prerelease_suffix_handled(self):
        assert _is_downgrade('1.0.0rc1', '1.0.0rc2') is True
        assert _is_downgrade('1.0.0rc2', '1.0.0rc1') is False
        assert _is_downgrade('1.0.0rc2', '1.0.0') is True
        assert _is_downgrade('1.0.0', '1.0.0rc2') is False

    def test_malformed_target_fails_closed(self):
        assert _is_downgrade('not-a-version', '1.0.0') is True


_DAEMON_VERSION = '1.2.3'


def _build_replace_app(monkeypatch, events: list):
    """Wrap a stub server module so the real `/admin/replace` route is reachable.

    The handler is a closure inside `_register_admin_routes_once`, so building
    the wrapped app is the only seam that reaches it without a bound daemon.
    Two module globals are pinned because the route resolves them at request
    time: the daemon's own version, which every downgrade verdict compares
    against, and the pidfile advertisement, which would otherwise write into
    the ambient installation home.
    """
    from starlette.applications import Starlette
    from starlette.responses import PlainTextResponse
    from starlette.routing import Route

    from daecore.server import transport

    async def _content_route(_request):
        return PlainTextResponse('served')

    inner = Starlette(routes=[Route('/mcp', _content_route, methods=['POST'])])
    stub = types.SimpleNamespace(
        _admin_routes_registered=False,
        mcp=types.SimpleNamespace(streamable_http_app=lambda *_a, **_kw: inner),
    )
    monkeypatch.setattr(transport, '_server_mod', lambda: stub)
    monkeypatch.setattr(transport, 'maintenance_admission_refusal', lambda: None)
    monkeypatch.setattr(transport, '_daecore_version_inline', lambda: _DAEMON_VERSION)
    # The authentication gate wraps the app; every driven request presents
    # this run secret so the drain verdicts below are the ones under test.
    from daecore.daemon.attachments import AttachmentRegistry, install_registry

    install_registry(AttachmentRegistry()).install_attach_token('token')
    monkeypatch.setattr(
        transport,
        '_publish_pidfile_state_draining',
        lambda: events.append('pidfile-draining'),
    )
    transport._register_admin_routes_once()
    return stub.mcp.streamable_http_app()


def _fresh_ticket() -> tuple[bytes, bytes]:
    """One single-use ticket for the registry `_build_replace_app` installed."""
    from daecore.daemon.attachments import get_registry
    from tests.server._auth_support import ticket_header_bytes

    return ticket_header_bytes(get_registry(), 'token')


def _post(app, path: str, body: bytes) -> tuple[int, bytes]:
    """Drive one POST over a minimal ASGI scope; return status and body."""
    async def _run() -> list[dict]:
        messages: list[dict] = []

        async def receive():
            return {'type': 'http.request', 'body': body, 'more_body': False}

        async def send(message):
            messages.append(dict(message))

        await app(
            {
                'type': 'http',
                'http_version': '1.1',
                'method': 'POST',
                'path': path,
                'raw_path': path.encode(),
                'query_string': b'',
                'headers': [
                    (b'content-type', b'application/json'),
                    _fresh_ticket(),
                ],
                'scheme': 'http',
                'server': ('127.0.0.1', 80),
                'client': ('127.0.0.1', 1234),
                'root_path': '',
            },
            receive,
            send,
        )
        return messages

    messages = asyncio.run(_run())
    status = next(m['status'] for m in messages if m['type'] == 'http.response.start')
    payload = b''.join(
        m.get('body', b'') for m in messages if m['type'] == 'http.response.body'
    )
    return status, payload


def _post_replace(app, body: bytes) -> tuple[int, dict]:
    """POST one replacement request and decode the daemon's JSON verdict."""
    status, payload = _post(app, '/admin/replace', body)
    return status, json.loads(payload.decode('utf-8'))


class ReplaceEndpointVersionGateTests:
    """The live route, not just `_is_downgrade`.

    The refusal's whole value is that it lands BEFORE `request_drain`, so a
    rejected candidate leaves the daemon serving. Only the endpoint can prove
    that ordering; the comparison helper cannot.
    """

    @pytest.fixture(autouse=True)
    def _isolated_controller(self):
        # The route drains the process singleton, so an endpoint case would
        # otherwise leave every later reader of `get_controller()` in a
        # terminal state.
        # A triggered replacement also closes receipt issuance before the
        # settlement helper runs; against this storeless stub the helper
        # fails soft and issuance would stay closed for every later
        # in-process test that expects a recall to carry a receipt.
        from daecore.daemon.attachments import reset_registry_for_tests
        from daecore.server.delivery import reset_settlement_state

        reset_controller_for_tests()
        reset_registry_for_tests()
        reset_settlement_state()
        yield
        reset_controller_for_tests()
        reset_registry_for_tests()
        reset_settlement_state()

    def test_the_route_rides_the_real_wrapped_daemon_app(self, monkeypatch):
        """Anchors every verdict below in the daemon's own app.

        A bare router carrying an `/admin/replace` route would answer the
        version cases identically. Serving the inner transport before the
        drain and refusing it afterwards proves the drain gate is installed
        and that the endpoint's drain really closed admission.
        """
        app = _build_replace_app(monkeypatch, [])
        assert _post(app, '/mcp', b'')[0] == 200

        assert _post_replace(app, b'{}')[0] == 200

        assert _post(app, '/mcp', b'')[0] == 503

    def test_body_without_a_schema_drains_as_a_plain_request(self, monkeypatch):
        """Shutdowns and transaction restorations send this compat shape."""
        events: list = []
        app = _build_replace_app(monkeypatch, events)

        status, body = _post_replace(app, b'{}')

        assert status == 200
        assert body['state'] == DrainState.DRAINED.value
        assert body['triggered'] is True
        assert body['target_version'] is None
        assert events == ['pidfile-draining']
        assert get_controller().state == DrainState.DRAINED
        # The settlement report rides every triggered replacement. The stub
        # has no memory store, so the fail-soft helper reports None here;
        # the helper's own policy is proven in the delivery-credit suite.
        assert 'receipts' in body
        assert body['receipts'] is None

    def test_the_drain_and_the_settlement_share_one_force_close_budget(self, monkeypatch):
        """The launcher waits out the daemon's whole force-close budget before
        it may terminate the process, so the settlement policy must run inside
        that budget rather than after it: accepted calls get the budget minus
        the policy's own allowance."""
        from daecore.server.delivery import RECEIPT_SETTLEMENT_BUDGET_SECONDS

        app = _build_replace_app(monkeypatch, [])
        budgets: list[float | None] = []
        real_wait = DrainController.wait_for_drain

        def recording_wait(self, *, timeout_sec=None, cancel_event=None):
            budgets.append(timeout_sec)
            return real_wait(self, timeout_sec=timeout_sec, cancel_event=cancel_event)

        monkeypatch.setattr(DrainController, 'wait_for_drain', recording_wait)

        status, _body = _post_replace(app, b'{}')

        assert status == 200
        assert budgets == [
            get_controller().force_close_timeout_sec - RECEIPT_SETTLEMENT_BUDGET_SECONDS,
        ]

    def test_an_older_candidate_is_refused_before_any_drain(self, monkeypatch):
        events: list = []
        app = _build_replace_app(monkeypatch, events)

        status, body = _post_replace(app, b'{"schema": 1, "target_version": "1.0.0"}')

        assert status == 409
        assert body == {
            'error': 'downgrade refused',
            'current': _DAEMON_VERSION,
            'target': '1.0.0',
        }
        assert get_controller().state == DrainState.ACTIVE
        assert events == []

    def test_an_equal_candidate_is_accepted(self, monkeypatch):
        """A reinstall of the same version is a replacement, not a regression."""
        app = _build_replace_app(monkeypatch, [])

        status, body = _post_replace(app, b'{"schema": 1, "target_version": "1.2.3"}')

        assert status == 200
        assert body['current_version'] == _DAEMON_VERSION
        assert body['target_version'] == '1.2.3'
        assert get_controller().state == DrainState.DRAINED

    def test_a_newer_candidate_is_accepted(self, monkeypatch):
        app = _build_replace_app(monkeypatch, [])

        status, body = _post_replace(app, b'{"schema": 1, "target_version": "2.0.0"}')

        assert status == 200
        assert body['state'] == DrainState.DRAINED.value
        assert body['target_version'] == '2.0.0'
        assert get_controller().state == DrainState.DRAINED

    def test_an_unknown_schema_fails_closed(self, monkeypatch):
        """This daemon cannot know what a future request shape obligates it
        to check, so it refuses rather than draining on an unread promise."""
        events: list = []
        app = _build_replace_app(monkeypatch, events)

        status, body = _post_replace(app, b'{"schema": 2}')

        assert status == 400
        assert body == {
            'error': 'unsupported replacement request schema',
            'schema': 2,
        }
        assert get_controller().state == DrainState.ACTIVE
        assert events == []

    def test_a_boolean_is_not_replacement_schema_one(self, monkeypatch):
        events: list = []
        app = _build_replace_app(monkeypatch, events)

        status, body = _post_replace(app, b'{"schema": true}')

        assert status == 400
        assert body == {
            'error': 'unsupported replacement request schema',
            'schema': True,
        }
        assert get_controller().state == DrainState.ACTIVE
        assert events == []

    def test_a_non_string_candidate_version_is_rejected(self, monkeypatch):
        """The comparison is defined over version strings; any other type
        would settle the downgrade question by accident."""
        app = _build_replace_app(monkeypatch, [])

        status, body = _post_replace(app, b'{"schema": 1, "target_version": 123}')

        assert status == 400
        assert body == {'error': 'target_version must be a string'}
        assert get_controller().state == DrainState.ACTIVE


class GlobalControllerTests:
    def test_get_controller_is_singleton_within_process(self):
        reset_controller_for_tests()
        a = get_controller()
        b = get_controller()
        assert a is b

    def test_reset_helper_swaps_singleton(self):
        reset_controller_for_tests()
        a = get_controller()
        reset_controller_for_tests()
        b = get_controller()
        assert a is not b


class DefaultsTests:
    def test_default_force_close_timeout_is_30s(self):
        """30 s mirrors uvicorn's default graceful shutdown timeout."""
        assert DEFAULT_FORCE_CLOSE_TIMEOUT_SEC == 30.0
