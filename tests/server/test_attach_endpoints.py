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

from daecore.relay_support.protocol import MODEL_REPAIR_COMMAND
from daecore.server import attachments as server_attachments
from daecore.server import auth_gate
from daecore.server import maintenance as server_maintenance
from daecore.server.lifecycle import get_context as serving_context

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
        server_attachments.handle_attach_request(request, _capture, action=action),
    )


def _pin_ready(monkeypatch) -> None:
    """Settle readiness on the model-free posture: no model assets touched."""
    from daecore.inference import profile as execution_profile

    monkeypatch.setattr(
        execution_profile,
        'active_profile',
        lambda *_a, **_k: execution_profile.ActiveProfile(execution_profile.FLOOR_PROFILE, 'unconfigured', None, None),
    )
    monkeypatch.setattr(serving_context(), 'warm', lambda: None)
    serving_context().readiness.begin()


def _pin_failed(monkeypatch) -> None:
    """Settle readiness on the terminal missing-required-bundle failure."""
    from daecore.inference import profile as execution_profile
    from daecore.inference.model import bundle_state
    from daecore.inference.model import registry as model_registry

    monkeypatch.setattr(
        execution_profile,
        'active_profile',
        lambda *_a, **_k: execution_profile.ActiveProfile(execution_profile.FLOOR_PROFILE, 'record', None, None),
    )
    monkeypatch.setattr(
        serving_context(),
        'config',
        lambda: types.SimpleNamespace(embedder_model='test/embedder'),
    )
    monkeypatch.setattr(model_registry, 'embed_bundle', lambda _model: object())
    monkeypatch.setattr(bundle_state, 'bundle_ready', lambda _bundle: False)
    serving_context().readiness.begin()
    assert serving_context().readiness.wait(5).failure_class == 'models-missing'


def _pin_warming(monkeypatch, request) -> None:
    """Park readiness in the warming phase for the length of one test."""
    from daecore.inference import profile as execution_profile
    from daecore.inference.model import bundle_state
    from daecore.inference.model import registry as model_registry

    started = threading.Event()
    release = threading.Event()

    def _warmup() -> None:
        started.set()
        release.wait(timeout=10)

    monkeypatch.setattr(
        execution_profile,
        'active_profile',
        lambda *_a, **_k: execution_profile.ActiveProfile(execution_profile.FLOOR_PROFILE, 'record', None, None),
    )
    monkeypatch.setattr(
        serving_context(),
        'config',
        lambda: types.SimpleNamespace(embedder_model='test/embedder'),
    )
    monkeypatch.setattr(model_registry, 'embed_bundle', lambda _model: object())
    monkeypatch.setattr(bundle_state, 'bundle_ready', lambda _bundle: True)
    monkeypatch.setattr(serving_context(), 'warm', _warmup)
    # A parked warm thread must never outlive its test.
    request.addfinalizer(release.set)
    serving_context().readiness.begin()
    assert started.wait(timeout=5)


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


def test_only_refused_or_slow_renewals_reach_the_event_log(isolated_control, tmp_path, monkeypatch, registry):
    import json

    _pin_ready(monkeypatch)
    events = tmp_path / 'system-home' / 'daemon_events.jsonl'

    def renewals():
        rows = ([json.loads(line) for line in events.read_text(encoding='utf-8').splitlines()]
                if events.exists() else [])
        return [row['kind'] for row in rows if row.get('operation_type') == 'daecore.http.attach.renew']

    body, status = _call('acquire', payload={'kind': 'conversation'})
    assert status == 200
    assert _call('renew', payload={'attachment_id': body['attachment_id']})[1] == 200
    assert renewals() == []
    # An expired lease answers 404 without raising; the refusal stays visible.
    assert _call('renew', payload={'attachment_id': 'no-such-lease'})[1] == 404
    assert renewals() == ['operation.completed']
    # Waiting for admission before the renewal is minted makes it slow too.
    import time

    from daecore.operations import runtime

    admit = runtime.admit_operation

    def slow_admission(*args, **kwargs):
        time.sleep(1.2)
        return admit(*args, **kwargs)

    monkeypatch.setattr(runtime, 'admit_operation', slow_admission)
    assert _call('renew', payload={'attachment_id': body['attachment_id']})[1] == 200
    assert renewals() == ['operation.completed', 'operation.completed']
    rows = [json.loads(line) for line in events.read_text(encoding='utf-8').splitlines()]
    slow = [row for row in rows if row.get('operation_type') == 'daecore.http.attach.renew'][-1]
    assert slow['duration_ms'] >= 1000, 'its recorded duration counts the wait for admission'


def test_readiness_waits_cannot_starve_lease_control(registry):
    serving = serving_context()
    occupied, release = threading.Event(), threading.Event()
    lock = threading.Lock()
    count = 0

    def wait():
        nonlocal count
        with lock:
            count += 1
            if count == 16:
                occupied.set()
        assert release.wait(5)

    futures = [serving.submit_attachment('ready', wait) for _ in range(16)]
    try:
        assert occupied.wait(5)
        body, status = _call('acquire', payload={'kind': 'conversation'})
        assert status == 200 and body['attachment_id']
        assert not release.is_set()
    finally:
        release.set()
        for future in futures:
            future.result(5)


def test_attachment_workers_are_joined_on_server_shutdown():
    from daecore.server.work import ServingClosed

    serving = serving_context()
    workers = [serving.submit_attachment(action, threading.current_thread).result(5)
               for action in ('ready', 'acquire')]
    serving.close()
    assert all(not worker.is_alive() for worker in workers)
    with pytest.raises(ServingClosed):
        serving.submit_attachment('acquire', lambda: None)


def test_shutdown_timeout_preserves_a_running_attachment_request(monkeypatch, registry):
    from concurrent.futures import ThreadPoolExecutor

    entered, release = threading.Event(), threading.Event()
    acquire = registry.acquire

    def blocked(*args, **kwargs):
        entered.set()
        assert release.wait(5)
        return acquire(*args, **kwargs)

    monkeypatch.setattr(registry, 'acquire', blocked)
    serving = serving_context()
    with ThreadPoolExecutor(2) as workers:
        request = workers.submit(_call, 'acquire', payload={'kind': 'conversation'})
        try:
            assert entered.wait(5)
            closing = workers.submit(serving.close, timeout=0.01)
            with pytest.raises(ExceptionGroup, match='shutdown is incomplete'):
                closing.result(1)
            assert not request.done()
        finally:
            release.set()
        assert request.result(5)[1] == 200
        serving.close()


class AttachAcquireTests:
    """An acquire records session demand and reports readiness separately."""

    def test_a_lost_reply_can_be_recovered_only_by_an_authenticated_owner(self, monkeypatch, registry):
        _pin_ready(monkeypatch)
        key = '0123456789abcdef' * 2
        payload = {'kind': 'conversation', 'lease_key': key}
        first, status = _call('acquire', payload=payload)
        assert status == 200
        assert _call('acquire', payload=payload, token=None)[1] == 403
        again, status = _call('acquire', payload=payload)
        assert status == 200 and again['attachment_id'] == first['attachment_id']
        assert key not in str(again) and key not in str(registry.snapshot())
        assert registry.snapshot()['attachments']['conversation'] == 1
        # Older clients supply no key. Their sessions must remain independent.
        for expected in (2, 3):
            assert _call('acquire', payload={'kind': 'conversation'})[1] == 200
            assert registry.snapshot()['attachments']['conversation'] == expected

    @pytest.mark.parametrize('key', [None, [], '', 'z' * 32, '1' * 31, '2' * 33])
    def test_an_invalid_lease_key_cannot_create_an_untracked_lease(self, monkeypatch, registry, key):
        _pin_ready(monkeypatch)
        assert _call('acquire', payload={'kind': 'conversation', 'lease_key': key})[1] == 400
        assert registry.snapshot()['attachments']['conversation'] == 0

    def test_only_conversations_can_retry_with_a_key(self, monkeypatch, registry):
        _pin_ready(monkeypatch)
        assert _call('acquire', payload={'kind': 'operation', 'lease_key': 'a' * 32})[1] == 400
        assert registry.snapshot()['attachments']['operation'] == 0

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
        assert body['readiness']['repair'] == MODEL_REPAIR_COMMAND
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

        started = time.monotonic()
        body, status = _call('ready', payload={'wait_sec': 5})

        assert time.monotonic() - started < 1.0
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
        assert body['readiness']['repair'] == MODEL_REPAIR_COMMAND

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
            server_maintenance, 'maintenance_admission_refusal', lambda: refusal,
        )
        monkeypatch.setattr(
            serving_context().readiness,
            'snapshot',
            lambda: pytest.fail('maintenance must refuse before observing readiness'),
        )

        body, status = _call('ready', payload={'wait_sec': 55})

        assert status == 503
        assert body == refusal


class AttachReadyWaitTests:
    """The wait is drain-aware: it never outlives the daemon it waits on."""

    def test_a_zero_budget_does_not_block(self, monkeypatch, request, registry):
        _pin_warming(monkeypatch, request)
        monkeypatch.setattr(
            serving_context().readiness, 'wait',
            lambda _timeout: pytest.fail('zero budget must not wait'),
        )
        started = time.monotonic()
        body, status = _call('ready', payload={'wait_sec': 0})

        assert status == 200
        assert body['readiness']['phase'] == 'warming'
        assert time.monotonic() - started < 1.0

    def test_an_unbegun_coordinator_is_observed_without_waiting(self, monkeypatch, registry):

        coordinator = serving_context().readiness
        assert coordinator.begun is False
        monkeypatch.setattr(
            coordinator,
            'wait',
            lambda _timeout: pytest.fail('an unbegun coordinator never completes'),
        )

        body, status = _call('ready', payload={'wait_sec': 30.0})
        assert status == 200
        assert body['readiness']['phase'] == 'pending'

    def test_the_ready_route_reports_drain_instead_of_repolling(self, registry):
        from daecore.daemon.drain import get_controller

        assert get_controller().request_drain()

        started = time.monotonic()
        body, status = _call('ready', payload={'wait_sec': 30.0})

        assert time.monotonic() - started < 5.0
        assert status == 503
        assert body == {
            'error': 'daemon draining',
            'state': 'draining',
            'retryable': True,
        }
