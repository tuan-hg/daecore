"""Authenticated attachment control and drain-aware readiness observation."""
from __future__ import annotations

import asyncio
import time

from daecore.relay_support.protocol import (
    ATTACH_ROUTE_ACQUIRE,
    ATTACH_ROUTE_READY,
    ATTACH_ROUTE_RELEASE,
    ATTACH_ROUTE_RENEW,
    DRAIN_REFUSAL_ERROR,
)
from daecore.server import maintenance as server_maintenance
from daecore.server.auth_gate import (
    PRINCIPAL_SCOPE_KEY,
    SCOPE_ATTACH,
)
from daecore.server.http import admission as server_http_admission
from daecore.server.lifecycle import get_context
from daecore.server.work import ServingClosed

# ---------------------------------------------------------------------------
# Daemon start-time helpers
# ---------------------------------------------------------------------------


def attachment_registry():
    """The daemon's attachment registry, or None outside a serve context."""
    try:
        from daecore.daemon.attachments import get_registry

        return get_registry()
    except Exception:  # noqa: BLE001 — transports must serve without a registry
        return None


_ATTACH_READY_WAIT_CAP_SEC = 60.0


# Readiness handlers block worker threads for up to the long-poll cap, while
# lease acquire/renew/release must stay prompt enough to cancel the 30-second
# final-detach grace. Separate pools prevent a burst of readiness observers
# from starving the lifetime-control calls that keep their sessions alive.


def _coerce_wait_sec(raw, default: float) -> float:
    """One tolerant wait-budget parse for the attachment surface.

    Invalid shapes fall back to the default instead of escaping as an
    unhandled 500; an explicit 0 means "answer immediately" and must not be
    or-swallowed into the cap.
    """
    if raw is None:
        return default
    try:
        return float(raw)
    except (TypeError, ValueError):
        return default


def _attach_ready_wait(wait_sec: float) -> dict | None:
    """Wait on the shared readiness state in drain-aware slices.

    Bounded by the caller's requested budget and the cap; aborts early when
    the drain gate stops accepting work so a readiness long-poll can never
    hold a replacement drain to its force-close timeout. ``None`` means the
    daemon began draining while the observation was pending.
    """
    from daecore.daemon.drain import get_controller


    coordinator = get_context().readiness
    budget = max(0.0, min(float(wait_sec), _ATTACH_READY_WAIT_CAP_SEC))
    if get_context().snapshot().stopping or not get_controller().is_accepting_requests():
        return None
    initial = coordinator.snapshot()
    if not coordinator.begun or initial.terminal or budget <= 0:
        return initial.payload()
    deadline = time.monotonic() + budget
    while True:
        if get_context().snapshot().stopping or not get_controller().is_accepting_requests():
            return None
        remaining = deadline - time.monotonic()
        snap = coordinator.wait(min(1.0, max(0.0, remaining)))
        if snap.terminal or remaining <= 0:
            return snap.payload()
        if get_context().snapshot().stopping or not get_controller().is_accepting_requests():
            return None


def _request_principal_has(request, scope_name: str) -> bool:
    """Whether the authentication gate resolved a principal holding ``scope_name``.

    The gate stores its verdict in the ASGI scope before any route runs; a
    request that reached a handler through the gate therefore already proved
    its credential. Only a direct handler call, which no gate preceded, lacks
    the key.
    """
    scope = getattr(request, 'scope', None)
    principal = scope.get(PRINCIPAL_SCOPE_KEY) if isinstance(scope, dict) else None
    return principal is not None and scope_name in principal.scopes


async def handle_attach_request(request, json_response, *, action: str):
    """Attachment-control endpoint bodies behind the authentication gate.

    Possession of the pidfile-published attachment token is the identity
    proof; loopback origin, PID, and MCP client metadata are never identity.
    The gate is the only verifier: a request reaches this handler carrying
    the principal the gate resolved into the ASGI scope, and a request that
    carries none is refused here as defense in depth, never re-checked
    against a header.
    """
    arrived = time.monotonic()
    registry = attachment_registry()
    if registry is None:
        return json_response(
            {'error': 'attachment registry unavailable', 'retryable': True},
            status_code=503,
        )
    if not _request_principal_has(request, SCOPE_ATTACH):
        return json_response(
            {'error': 'attachment authentication failed'}, status_code=403,
        )
    try:
        payload = await request.json()
    except Exception:  # noqa: BLE001 — tolerate empty bodies
        payload = {}
    if not isinstance(payload, dict):
        payload = {}

    from daecore.operations.errors import OperationRefusedError

    route = {
        'acquire': ATTACH_ROUTE_ACQUIRE,
        'renew': ATTACH_ROUTE_RENEW,
        'release': ATTACH_ROUTE_RELEASE,
        'ready': ATTACH_ROUTE_READY,
    }[action]

    def _sync():
        from daecore.daemon.attachments import ATTACHMENT_KINDS
        from daecore.daemon.drain import SHUTDOWN_REFUSAL_ERROR

        # The readiness waits run OUTSIDE central admission: the maintenance
        # coordinator waits on live admission holders before arming its
        # fence, so a long-poll held inside operation_scope would delay
        # maintenance entry by up to the full readiness budget. The drain
        # gate has already applied the maintenance refusal to this route;
        # the admitted section is only the bounded-short registry action.
        if action == 'ready':
            maintenance = server_maintenance.maintenance_admission_refusal()
            if maintenance is not None:
                # Readiness is observational, but a wait that starts after a
                # durable maintenance fence can never become useful in this
                # daemon generation. Refuse before occupying a long-poll
                # worker; the operation scope below remains the final race
                # check when maintenance begins during the wait.
                return maintenance, 503
            wait_value = _coerce_wait_sec(
                payload.get('wait_sec'), _ATTACH_READY_WAIT_CAP_SEC,
            )
            readiness = _attach_ready_wait(wait_value)
            if readiness is None:
                from daecore.daemon.drain import get_controller

                return {
                    'error': DRAIN_REFUSAL_ERROR,
                    'state': get_controller().state.value,
                    'retryable': True,
                }, 503
            return server_http_admission._run_http_operation(route, lambda: ({'readiness': readiness}, 200))
        if action == 'acquire':
            kind = payload.get('kind')
            if not isinstance(kind, str) or kind not in ATTACHMENT_KINDS:
                return {'error': f'unknown attachment kind: {kind!r}'}, 400
            if 'lease_key' in payload and payload['lease_key'] is None:
                return {'error': 'invalid conversation lease key'}, 400

            def _acquire_admitted():
                try:
                    lease = registry.acquire(kind, lease_key=payload.get('lease_key'))
                except ValueError:
                    return {'error': 'invalid conversation lease key'}, 400
                if lease is None:
                    return {'error': SHUTDOWN_REFUSAL_ERROR, 'retryable': True}, 503
                # A host session is demand even while models warm or the
                # content plane is locked. Readiness remains a separate
                # observation/tool-admission concern; coupling it to the
                # lease would make the diagnostic daemon kill itself because
                # no client could attach to a terminally failed posture.
                readiness = get_context().readiness.snapshot().payload()
                return {**lease, 'readiness': readiness}, 200

            return server_http_admission._run_http_operation(route, _acquire_admitted)
        attachment_id = payload.get('attachment_id')
        if not isinstance(attachment_id, str) or not attachment_id:
            return {'error': 'attachment_id is required'}, 400

        def _lease_admitted():
            if action == 'renew':
                lease = registry.renew(attachment_id)
                if lease is None:
                    return {'error': 'unknown or expired attachment'}, 404
                return lease, 200
            released = registry.release(attachment_id)
            return {'released': released}, 200

        return server_http_admission._run_http_operation(route, _lease_admitted, arrived=arrived)

    try:
        body, status = await asyncio.wrap_future(get_context().submit_attachment(action, _sync))
    except OperationRefusedError as exc:
        return server_http_admission._http_operation_refusal(exc)
    except ServingClosed:
        return json_response({'error': 'daemon is stopping'}, status_code=503)
    return json_response(body, status_code=status)
