"""The authenticated attachment boundary: /attach, renew, release, ready.

Demand — not a socket, a host process, or a health probe — keeps the daemon
alive, and these four endpoints are how a client declares it. Possession of the
pidfile-published attachment token is the only identity proof, so every route
refuses without it. A conversation lease records host-session demand
independently of content readiness, so a warming or locked diagnostic daemon
does not shut itself down while the host remains connected.

The handler bodies are driven directly with a minimal request double and a
capturing response factory: the Starlette routes are a thin binding over them,
and the executor hop needs a running loop, which ``asyncio.run`` supplies.
"""
from __future__ import annotations

import asyncio
import threading
import time
import types

import pytest

from daecore.server import auth_gate, transport

_TOKEN = 'attach-token-under-test'


class _Headers:
    """Case-insensitive header view, as Starlette hands the handler."""

    def __init__(self, values: dict) -> None:
        self._values = {key.lower(): value for key, value in values.items()}

    def get(self, key: str, default=None):
        return self._values.get(key.lower(), default)


class _FakeRequest:
    """What the handler sees after the gate ran: headers plus the resolved principal.

    The gate is the only verifier, so these direct calls carry the principal
    it would have stored in the ASGI scope (or none) instead of a header.
    """

    def __init__(self, headers: dict, payload, principal) -> None:
        self.headers = _Headers(headers)
        self.scope = {auth_gate.PRINCIPAL_SCOPE_KEY: principal}
        self._payload = payload

    async def json(self):
        if isinstance(self._payload, Exception):
            raise self._payload
        return self._payload


def _capture(body, status_code=200):
    """Stand in for JSONResponse: keep the pair the route would serialize."""
    return body, status_code


def _call(action: str, *, payload=None, token: str | None = _TOKEN):
    principal = (
        auth_gate.Principal('installation', auth_gate.INSTALLATION_SCOPES, auth_gate.CREDENTIAL_BEARER)
        if token == _TOKEN
        else None
    )
    request = _FakeRequest({}, payload, principal)
    return asyncio.run(
        transport._handle_attach_request(request, _capture, action=action),
    )


def _pin_ready(monkeypatch) -> None:
    """Settle readiness on the model-free posture: no model assets touched."""
    from daecore.inference.profile import state as profile_state
    from daecore.memory import engine
    from daecore.server import lifecycle, readiness

    monkeypatch.setattr(
        profile_state,
        'active_profile',
        lambda *_a, **_k: types.SimpleNamespace(provenance='unconfigured'),
    )
    monkeypatch.setattr(lifecycle, '_warmup', lambda: None)
    monkeypatch.setattr(engine, 'warm_write_classifier', lambda: None)
    readiness.get_coordinator().begin()


def _pin_failed(monkeypatch) -> None:
    """Settle readiness on the terminal missing-required-bundle failure."""
    from daecore.inference.model import assets
    from daecore.inference.model import registry as model_registry
    from daecore.inference.profile import state as profile_state
    from daecore.memory import engine
    from daecore.server import lifecycle, readiness

    monkeypatch.setattr(
        profile_state,
        'active_profile',
        lambda *_a, **_k: types.SimpleNamespace(provenance='record'),
    )
    monkeypatch.setattr(
        lifecycle,
        '_get_config',
        lambda: types.SimpleNamespace(embedder_model='test/embedder'),
    )
    monkeypatch.setattr(model_registry, 'embed_bundle', lambda _model: object())
    monkeypatch.setattr(assets, 'bundle_ready', lambda _bundle: False)
    monkeypatch.setattr(engine, 'warm_write_classifier', lambda: None)
    readiness.get_coordinator().begin()


def _pin_warming(monkeypatch, request) -> None:
    """Park readiness in the warming phase for the length of one test."""
    from daecore.inference.model import assets
    from daecore.inference.model import registry as model_registry
    from daecore.inference.profile import state as profile_state
    from daecore.memory import engine
    from daecore.server import lifecycle, readiness

    started = threading.Event()
    release = threading.Event()

    def _warmup() -> None:
        started.set()
        release.wait(timeout=10)

    monkeypatch.setattr(
        profile_state,
        'active_profile',
        lambda *_a, **_k: types.SimpleNamespace(provenance='record'),
    )
    monkeypatch.setattr(
        lifecycle,
        '_get_config',
        lambda: types.SimpleNamespace(embedder_model='test/embedder'),
    )
    monkeypatch.setattr(model_registry, 'embed_bundle', lambda _model: object())
    monkeypatch.setattr(assets, 'bundle_ready', lambda _bundle: True)
    monkeypatch.setattr(lifecycle, '_warmup', _warmup)
    monkeypatch.setattr(engine, 'warm_write_classifier', lambda: None)
    # A parked warm thread must never outlive its test.
    request.addfinalizer(release.set)
    readiness.get_coordinator().begin()
    assert started.wait(timeout=5)


def _reset_process_singletons() -> None:
    from daecore.daemon.attachments import reset_registry_for_tests
    from daecore.daemon.drain import reset_controller_for_tests
    from daecore.server.readiness import reset_coordinator_for_tests

    reset_registry_for_tests()
    reset_controller_for_tests()
    reset_coordinator_for_tests()


@pytest.fixture(autouse=True)
def _clean_daemon_singletons():
    """Registry, drain gate and readiness are process-wide; isolate each test."""
    _reset_process_singletons()
    yield
    _reset_process_singletons()


@pytest.fixture
def registry():
    from daecore.daemon.attachments import AttachmentRegistry, install_registry

    installed = install_registry(AttachmentRegistry())
    installed.install_attach_token(_TOKEN)
    return installed


class AttachAuthenticationTests:
    """The token is the identity; origin, PID and client metadata are not."""

    @pytest.mark.parametrize(
        'action', ['acquire', 'renew', 'release', 'ready'],
    )
    def test_every_route_refuses_without_the_token(self, registry, action):
        body, status = _call(action, payload={'kind': 'conversation'}, token=None)

        assert status == 403
        assert body == {'error': 'attachment authentication failed'}

    def test_a_wrong_token_is_refused(self, registry):
        body, status = _call('ready', token='not-the-token')

        assert status == 403
        assert body == {'error': 'attachment authentication failed'}

    def test_an_empty_token_is_refused(self, registry):
        body, status = _call('ready', token='')

        assert status == 403

    def test_a_non_ascii_header_is_an_auth_failure_not_a_server_error(self, registry):
        body, status = _call('ready', token='caf\u00e9')

        assert status == 403
        assert body == {'error': 'attachment authentication failed'}

    def test_a_refused_request_never_reaches_the_registry(self, registry):
        _call('acquire', payload={'kind': 'conversation'}, token='wrong')

        assert registry.snapshot()['attachments']['conversation'] == 0

    @pytest.mark.parametrize(
        'action', ['acquire', 'renew', 'release', 'ready'],
    )
    def test_no_registry_means_the_boundary_is_unavailable(self, action):
        """Outside a serve context there is no lifetime authority to speak for."""
        body, status = _call(action, payload={'kind': 'conversation'})

        assert status == 503
        assert body['error'] == 'attachment registry unavailable'
        assert body['retryable'] is True


def test_readiness_waits_cannot_starve_lease_control():
    ready_pool = transport._attach_executor('ready')
    control_pool = transport._attach_executor('acquire')

    assert ready_pool is not control_pool


def test_attachment_worker_pools_are_joined_on_server_shutdown():
    transport._attach_executor('ready')
    transport._attach_executor('acquire')

    transport._shutdown_attach_executors()

    assert transport._ATTACH_READY_EXECUTOR is None
    assert transport._ATTACH_CONTROL_EXECUTOR is None


class AttachAcquireTests:
    """An acquire records session demand and reports readiness separately."""

    def test_a_ready_daemon_grants_a_lease_and_reports_its_readiness(
        self, monkeypatch, registry,
    ):
        _pin_ready(monkeypatch)

        body, status = _call('acquire', payload={'kind': 'conversation'})

        assert status == 200
        assert isinstance(body['attachment_id'], str)
        assert body['attachment_id']
        assert body['expires_in_sec'] > 0
        assert body['readiness']['phase'] == 'ready'
        assert body['readiness']['posture'] == 'model-free'
        assert registry.snapshot()['attachments']['conversation'] == 1

    def test_the_shipped_conversation_kind_is_accepted(
        self, monkeypatch, registry,
    ):
        _pin_ready(monkeypatch)

        body, status = _call('acquire', payload={'kind': 'conversation'})

        assert status == 200
        assert registry.snapshot()['attachments']['conversation'] == 1

    def test_an_unknown_kind_is_rejected_without_a_lease(
        self, monkeypatch, registry,
    ):
        _pin_ready(monkeypatch)

        body, status = _call('acquire', payload={'kind': 'transport'})

        assert status == 400
        assert 'unknown attachment kind' in body['error']
        assert registry.snapshot()['attachments'] == {
            'conversation': 0,
            'operation': 0,
        }

    def test_a_missing_kind_is_rejected(self, monkeypatch, registry):
        _pin_ready(monkeypatch)

        _body, status = _call('acquire', payload={})

        assert status == 400

    def test_an_unreadable_body_is_treated_as_empty(self, monkeypatch, registry):
        _pin_ready(monkeypatch)

        _body, status = _call('acquire', payload=ValueError('not json'))

        assert status == 400

    def test_a_non_object_body_is_treated_as_empty(self, monkeypatch, registry):
        _pin_ready(monkeypatch)

        _body, status = _call('acquire', payload=['conversation'])

        assert status == 400

    def test_a_failed_readiness_still_grants_the_session_lease(
        self, monkeypatch, registry,
    ):
        """A locked or missing-model daemon remains alive for diagnostics."""
        _pin_failed(monkeypatch)

        body, status = _call('acquire', payload={'kind': 'conversation'})

        assert status == 200
        assert isinstance(body['attachment_id'], str)
        assert body['readiness']['failure_class'] == 'models-missing'
        assert body['readiness']['repair'] == 'daecore models prepare'
        assert registry.snapshot()['attachments']['conversation'] == 1

    def test_a_warming_daemon_grants_immediately_without_waiting_for_models(
        self, monkeypatch, request, registry,
    ):
        _pin_warming(monkeypatch, request)

        started = time.monotonic()
        body, status = _call('acquire', payload={'kind': 'conversation'})

        assert status == 200
        assert body['readiness']['phase'] == 'warming'
        assert time.monotonic() - started < 1.0
        assert registry.snapshot()['attachments']['conversation'] == 1

    def test_acquire_after_the_final_detach_grace_expires_is_refused(
        self, monkeypatch,
    ):
        """Once shutdown has begun, the registry grants nothing further."""
        from daecore.daemon.attachments import AttachmentRegistry, install_registry

        reasons: list[str] = []
        closing = install_registry(AttachmentRegistry(grace_sec=0.05))
        closing.install_attach_token(_TOKEN)
        _pin_ready(monkeypatch)
        closing.install_shutdown(reasons.append)
        closing.mark_service_started()
        deadline = time.monotonic() + 5.0
        while not closing.snapshot()['shutdown_pending'] and time.monotonic() < deadline:
            time.sleep(0.02)
        assert closing.snapshot()['shutdown_pending']
        assert reasons == ['final-detach']

        body, status = _call('acquire', payload={'kind': 'conversation'})

        assert status == 503
        assert body['error'] == 'daemon shutting down'
        assert body['retryable'] is True


class AttachLeaseLifetimeTests:
    """Renew extends one live lease; release drops it. Both need an id."""

    def _acquire(self, monkeypatch) -> str:
        _pin_ready(monkeypatch)
        body, status = _call('acquire', payload={'kind': 'conversation'})
        assert status == 200
        return body['attachment_id']

    def test_renewing_a_live_lease_returns_a_fresh_deadline(
        self, monkeypatch, registry,
    ):
        attachment_id = self._acquire(monkeypatch)

        body, status = _call('renew', payload={'attachment_id': attachment_id})

        assert status == 200
        assert body['attachment_id'] == attachment_id
        assert body['expires_in_sec'] > 0

    def test_renewing_an_unknown_lease_is_a_404(self, monkeypatch, registry):
        _pin_ready(monkeypatch)

        body, status = _call('renew', payload={'attachment_id': 'no-such-lease'})

        assert status == 404
        assert body == {'error': 'unknown or expired attachment'}

    @pytest.mark.parametrize('action', ['renew', 'release'])
    def test_a_missing_attachment_id_is_rejected(
        self, monkeypatch, registry, action,
    ):
        _pin_ready(monkeypatch)

        body, status = _call(action, payload={})

        assert status == 400
        assert body == {'error': 'attachment_id is required'}

    @pytest.mark.parametrize('attachment_id', ['', 42, None])
    def test_a_malformed_attachment_id_is_rejected(
        self, monkeypatch, registry, attachment_id,
    ):
        _pin_ready(monkeypatch)

        _body, status = _call(
            'release', payload={'attachment_id': attachment_id},
        )

        assert status == 400

    def test_releasing_a_live_lease_reports_the_drop(self, monkeypatch, registry):
        attachment_id = self._acquire(monkeypatch)

        body, status = _call('release', payload={'attachment_id': attachment_id})

        assert status == 200
        assert body == {'released': True}
        assert registry.snapshot()['attachments']['conversation'] == 0

    def test_releasing_an_unknown_lease_is_reported_not_refused(
        self, monkeypatch, registry,
    ):
        """A client that crashed and retried its release is not an error."""
        _pin_ready(monkeypatch)

        body, status = _call('release', payload={'attachment_id': 'gone'})

        assert status == 200
        assert body == {'released': False}


class AttachReadyTests:
    """`/attach/ready` is a pure observation of the shared readiness state."""

    def test_a_ready_daemon_answers_with_its_readiness_payload(
        self, monkeypatch, registry,
    ):
        _pin_ready(monkeypatch)

        body, status = _call('ready', payload={'wait_sec': 5})

        assert status == 200
        assert set(body) == {'readiness'}
        assert body['readiness']['phase'] == 'ready'
        assert body['readiness']['posture'] == 'model-free'

    def test_a_failed_daemon_answers_with_the_failure_and_its_repair(
        self, monkeypatch, registry,
    ):
        _pin_failed(monkeypatch)

        body, status = _call('ready', payload={'wait_sec': 5})

        assert status == 200
        assert body['readiness']['phase'] == 'failed'
        assert body['readiness']['repair'] == 'daecore models prepare'

    def test_an_unparseable_wait_falls_back_to_the_cap(
        self, monkeypatch, registry,
    ):
        _pin_ready(monkeypatch)

        body, status = _call('ready', payload={'wait_sec': 'soon'})

        assert status == 200
        assert body['readiness']['phase'] == 'ready'

    def test_a_missing_body_still_answers(self, monkeypatch, registry):
        _pin_ready(monkeypatch)

        _body, status = _call('ready', payload=RuntimeError('no body'))

        assert status == 200

    def test_active_maintenance_refuses_before_a_readiness_wait(
        self, monkeypatch, registry,
    ):
        refusal = {
            'kind': 'daecore.lifecycle.maintenance',
            'error': 'installation maintenance is active',
        }
        monkeypatch.setattr(
            transport, 'maintenance_admission_refusal', lambda: refusal,
        )
        monkeypatch.setattr(
            transport,
            '_attach_ready_wait',
            lambda _wait: pytest.fail('maintenance must refuse before waiting'),
        )

        body, status = _call('ready', payload={'wait_sec': 55})

        assert status == 503
        assert body == refusal


class AttachReadyWaitTests:
    """The wait is drain-aware: it never outlives the daemon it waits on."""

    def test_a_terminal_readiness_returns_at_once(self, monkeypatch):
        _pin_ready(monkeypatch)

        started = time.monotonic()
        payload = transport._attach_ready_wait(30.0)

        assert payload['phase'] == 'ready'
        assert time.monotonic() - started < 1.0

    def test_a_zero_budget_does_not_block(self):
        started = time.monotonic()
        payload = transport._attach_ready_wait(0.0)

        assert payload['phase'] == 'pending'
        assert time.monotonic() - started < 1.0

    def test_an_unbegun_coordinator_is_observed_without_waiting(self, monkeypatch):
        from daecore.server import readiness

        coordinator = readiness.get_coordinator()
        assert coordinator.begun is False
        monkeypatch.setattr(
            coordinator,
            'wait',
            lambda _timeout: pytest.fail('an unbegun coordinator never completes'),
        )

        assert transport._attach_ready_wait(30.0)['phase'] == 'pending'

    def test_the_wait_aborts_once_the_drain_gate_stops_accepting(self):
        """A readiness long-poll must not hold a replacement to force-close."""
        from daecore.daemon.drain import get_controller

        assert get_controller().request_drain()

        started = time.monotonic()
        payload = transport._attach_ready_wait(30.0)
        elapsed = time.monotonic() - started

        assert payload is None
        assert elapsed < 5.0

    def test_the_ready_route_reports_drain_instead_of_repolling(self, registry):
        from daecore.daemon.drain import get_controller

        assert get_controller().request_drain()

        body, status = _call('ready', payload={'wait_sec': 30.0})

        assert status == 503
        assert body == {
            'error': 'daemon draining',
            'state': 'draining',
            'retryable': True,
        }
