"""Forward one admitted request to the daemon, and recover when the daemon is gone."""
from __future__ import annotations

import time

from daecore.relay_support import handshake, http_transport, identity, jsonrpc, relay_state, startup


def _settle_retry(state, frame: dict) -> None:
    """Fail one request frame back to the host with retry-me and settle its id.

    The relay pump's last-resort backstop: when any handler raises for a frame,
    answer that frame (so the host retries) instead of letting the exception
    exit the read loop and kill the relay (host MCP dead). A notification (no
    id) has nothing to answer — drop it silently."""
    rid = jsonrpc._frame_id(frame)
    if rid is not None and state.attempt(frame) is not None:
        state.settle(rid)
        state.write(jsonrpc._retry_me_error(rid))


def _deliver_responses(state, frame: dict, frames: list) -> bool:
    """Relay the daemon's response frames and NEVER leave a request hanging.

    A bodyless HTTP error, a malformed 2xx body, or a 202 answered to a
    request all yield zero correlated frames from ``http_transport.post_jsonrpc``; without
    a backstop the host's pending id would wait forever — the silent stall
    the relay exists to prevent. When the inbound frame is a request and no
    response carried its id, settle it with retry-me. Notifications (no id)
    legitimately produce no frames and get no backstop.
    """
    rid = jsonrpc._frame_id(frame)
    if state.attempt(frame) is None:
        return False
    answered = rid is None
    for response in frames:
        if not isinstance(response, dict):
            continue
        response_id = jsonrpc._frame_id(response)
        if jsonrpc._is_notification(response):
            state.write(response)
        elif not answered and type(response_id) is type(rid) and response_id == rid:
            state.write(handshake._for_host(frame, response))
            state.settle(rid)
            answered = True
    if not answered:
        state.settle(rid)
        state.write(jsonrpc._retry_me_error(rid))
    return rid is not None and answered


def _reject_unsendable_name(frame: dict, state) -> bool:
    """Settle a named request whose name cannot ride the required HTTP header."""
    method = jsonrpc._frame_method(frame)
    name_key = http_transport._NAME_BEARING_METHODS.get(method) if isinstance(method, str) else None
    if not name_key:
        return False
    params = frame.get("params")
    value = params.get(name_key) if isinstance(params, dict) else None
    if not isinstance(value, str) or not value or http_transport.header_value_safe(value):
        return False
    # The value must ride Mcp-Name verbatim. Fail honestly before http.client
    # raises inside POST and the host loops on an impossible retry.
    rid = jsonrpc._frame_id(frame)
    state.settle(rid)
    state.write({
        "jsonrpc": "2.0", "id": rid,
        "error": {
            "code": -32602,
            "message": (
                f"request {name_key!r} value contains characters that "
                "cannot be sent as an HTTP header (Mcp-Name); the "
                "call cannot succeed as issued"
            ),
        },
    })
    return True


def _post_attempt(frame, state) -> bool:
    """Post outside the state lock; deliver only to the original pending attempt."""
    url = state.endpoint.url
    with state.locked():
        attempt = state.attempt(frame)
        if attempt is None:
            return False
        timeout = attempt.remaining()
        generation = state.connection.generation
        attempt.epoch = state.epoch
        attempt.dispatched = True
        attempt.never_sent = False
        attempt.outage_sequence = state.outage_sequence
        relay_state._stamp_daemon_meta(frame, state)
    kwargs = {'generation': generation} if generation is not None else {}
    if jsonrpc._frame_method(frame) == 'tools/call':
        kwargs['execution_deadline'] = attempt.execution_deadline
        kwargs['cancellation'] = attempt.cancellation
    try:
        frames = http_transport.post_jsonrpc(url, frame, timeout=timeout, **kwargs)
    except http_transport._EndpointChanged as exc:
        raise http_transport._DaemonUnreachable(
            'daemon endpoint changed shape (bodyless HTTP 404)',
        ) from exc
    except http_transport._DaemonUnreachable as exc:
        with state.locked():
            attempt.never_sent = exc.never_sent
        raise
    with state.locked():
        state.notice_generation(identity._daemon_generation_from_pidfile(url))
        if not state.live(attempt):
            return False
        if attempt.epoch != state.epoch:
            raise http_transport._DaemonUnreachable('daemon changed while answering')
        attempt.remaining()
        return _deliver_responses(state, frame, frames)


def _forward_request(frame, state) -> bool:
    """Translate one admitted request, sharing only connection state with peers."""
    method = jsonrpc._frame_method(frame)
    rid = jsonrpc._frame_id(frame)
    with state.locked():
        if state.attempt(frame) is None:
            return False
        if method == 'subscriptions/listen':
            handshake._open_subscription(frame, state)
            return False
        if method == 'tools/list' and state.awaiting_tools:
            handshake._answer_locally(state, rid, {'tools': []})
            return False
        if startup.native_lifecycle_disabled():
            handshake._settle_unavailable(state, frame)
            return False
    handshake._preflight_attach(frame, state)
    with state.locked():
        attempt = state.attempt(frame)
        if attempt is None:
            return False
        attempt.remaining()
        reason = state.connection.unserviceable
        if reason:
            state.detach()
            state.settle(rid)
            state.write(jsonrpc._unserviceable_error(rid, reason))
            return False
        if method == 'initialize':
            attempt.outage_sequence = state.outage_sequence
            return handshake._answer_initialize(frame, state)
        if method == 'ping':
            handshake._answer_locally(state, rid, {})
            return False
        if _reject_unsendable_name(frame, state):
            return False
    return _post_attempt(frame, state)


def _wait_for_draining_endpoint(host, port, spawn_timeout) -> bool:
    """Wait within the existing drain budget and report whether the endpoint survived."""
    drain_deadline = time.monotonic() + min(30.0, max(0.0, spawn_timeout))
    while time.monotonic() < drain_deadline:
        if not identity.tcp_alive(host, port, timeout=0.5):
            break
        time.sleep(0.25)
    return identity.tcp_alive(host, port)


def _replay_recovered_frame(frame, state) -> bool:
    """Replay one proved safe attempt once, within its original budget."""
    with state.locked():
        attempt = state.attempt(frame)
        if attempt is None:
            return False
        if attempt.replayed:
            _settle_retry(state, frame)
            return False
        attempt.replayed = True
    try:
        return _post_attempt(frame, state)
    except (http_transport._EndpointChanged, http_transport._DaemonUnreachable):
        with state.locked():
            _settle_retry(state, frame)
        return False


def _reattach(frame, attempt, state, connection, draining):
    """Reach a daemon this frame may use and discover it; ``None`` when it cannot."""
    # Leaving ``refresh``'s lock can block on host output, so the budget it checked may be gone.
    attempt.remaining()
    if startup.native_lifecycle_disabled() or startup._update_in_progress():
        return None
    endpoint = state.endpoint
    host, port, spawn_timeout = endpoint.host, endpoint.port, endpoint.spawn_timeout
    initialize = jsonrpc._frame_method(frame) == 'initialize'
    daemon_alive = identity.tcp_alive(host, port)
    if draining and daemon_alive and not initialize:
        daemon_alive = _wait_for_draining_endpoint(
            host, port, min(spawn_timeout, attempt.remaining()),
        )
    if daemon_alive and endpoint.allow_spawn and not identity._local_daemon_identity(host, port):
        return None
    if not daemon_alive:
        if not endpoint.allow_spawn or initialize:
            return None
        if not startup.maybe_spawn_daemon(host, port, min(spawn_timeout, attempt.remaining())):
            return None
    return handshake._discover(state, connection, timeout=attempt.remaining())


def _recover_unreachable_daemon(frame, state, *, never_sent=False, draining=False) -> bool:
    """Share connection recovery; settle or replay each request independently."""
    with state.locked():
        attempt = state.attempt(frame)
        if attempt is None:
            return False
        attempt.never_sent = never_sent or not attempt.dispatched
        if startup.native_lifecycle_disabled():
            handshake._settle_unavailable(state, frame)
            return False
        # A failure from an older generation cannot invalidate a newer cache.
        if attempt.epoch == state.epoch:
            state.detach()

    try:
        ready = state.refresh(
            lambda connection, _remaining: _reattach(frame, attempt, state, connection, draining),
            attempt, recovered=True,
        )
    except (http_transport._EndpointChanged, http_transport._DaemonUnreachable):
        ready = False
    with state.locked():
        if not state.live(attempt):
            return False
        if not ready:
            handshake._settle_unavailable(state, frame)
            return False
        reason = state.connection.unserviceable
        if reason:
            state.detach()
            state.settle(jsonrpc._frame_id(frame))
            state.write(jsonrpc._unserviceable_error(jsonrpc._frame_id(frame), reason))
            return False
        if jsonrpc._frame_method(frame) == 'initialize':
            attempt.outage_sequence = state.outage_sequence
            return handshake._answer_initialize(frame, state)
        if not state.is_replay_safe(frame) and not attempt.never_sent:
            _settle_retry(state, frame)
            return False
    return _replay_recovered_frame(frame, state)
