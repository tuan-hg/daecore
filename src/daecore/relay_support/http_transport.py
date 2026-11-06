"""Authenticated JSON-RPC exchange with typed non-execution and reconnect outcomes."""
from __future__ import annotations

import json
import time

from daecore.relay_support import identity, protocol

# The daemon's MCP protocol. The SDK server routes on the
# ``MCP-Protocol-Version`` HTTP header: this value selects the 2026-07-28
# sessionless path (no initialize, no ``Mcp-Session-Id``).
_DAEMON_MCP_PROTOCOL_VERSION = "2026-07-28"


class _EndpointChanged(Exception):
    """The daemon address answered a POST with a bodyless HTTP 404: the
    process behind it no longer serves the sessionless MCP surface, so the
    cached ``server/discover`` result is stale and the relay must re-attach."""


class _DaemonUnreachable(Exception):
    """The POST could not reach the daemon (connection refused / reset / timeout).

    ``never_sent`` is True ONLY for a provable non-execution: a REFUSED
    connection (the OS rejected the SYN, so the request body was never
    delivered), a pre-dispatch gate refusal (drain / maintenance, which
    answer 503 before any tool runs), or an unproven listener (no proved
    secret, or a failed challenge, so the frame was never built) -- safe to
    replay exactly once. A
    connect/read TIMEOUT or a mid-flight reset leaves ``never_sent=False``:
    the POST may have been received and applied, so a non-idempotent
    tools/call must NOT be auto-replayed.

    ``draining`` marks the drain-gate refusal specifically: the daemon is
    exiting but still TCP-bound, so recovery must wait for the port to drop
    before demand-starting the successor.
    """

    def __init__(self, *args, never_sent: bool = False, draining: bool = False):
        super().__init__(*args)
        self.never_sent = never_sent
        self.draining = draining


def _is_connection_refused(exc: BaseException) -> bool:
    """True only for a REFUSED connection -- the peer rejected the SYN, so the
    request body was never transmitted and a tool on the other side never ran.
    urllib wraps it as ``URLError(reason=ConnectionRefusedError)``; a bare
    ``ConnectionRefusedError`` can also surface. A timeout (connect OR read) and a
    reset are NOT refused (the POST may already have landed), so they return
    False -- the conservative side for an at-most-once write."""
    if isinstance(exc, ConnectionRefusedError):
        return True
    return isinstance(getattr(exc, 'reason', None), ConnectionRefusedError)


def _parse_sse_frames(body: str) -> list[dict]:
    """Extract every JSON object carried by ``data:`` lines in an SSE body.

    With ``json_response=False`` the daemon answers each POST with a buffered
    ``text/event-stream`` body. A synchronous tool yields exactly one ``data:``
    event today, but parsing EVERY event (not just the first ``data:`` line)
    keeps the relay correct if a future tool emits a
    notification before its result -- otherwise that notification would be
    silently dropped. A multi-line ``data:`` field per the SSE spec is the
    newline-join of its ``data:`` lines within one event (blank-line delimited).
    """
    frames: list[dict] = []
    data_lines: list[str] = []

    def _flush() -> None:
        if not data_lines:
            return
        payload = "\n".join(data_lines)
        try:
            obj = json.loads(payload)
        except ValueError:
            obj = None
        if isinstance(obj, dict):
            frames.append(obj)
        data_lines.clear()

    for raw_line in body.splitlines():
        line = raw_line.rstrip("\r")
        if line == "":
            _flush()
            continue
        if line.startswith(":"):
            continue  # SSE comment / keep-alive
        if line.startswith("data:"):
            data_lines.append(line[5:].lstrip(" "))
        # event:/id:/retry: fields carry no JSON-RPC payload for this relay.
    _flush()
    return frames


def parse_response_body(body: str, content_type: str) -> list[dict]:
    """Return the JSON-RPC frames in a daemon POST response.

    Handles both response modes the daemon may use: SSE (default,
    ``json_response=False``) and plain ``application/json`` (if an operator flips
    ``json_response=True`` daemon-side). A plain-JSON body is a single object.
    """
    ctype = (content_type or "").lower()
    stripped = body.strip()
    if "text/event-stream" in ctype or stripped.startswith(("event:", "data:", ":")):
        return _parse_sse_frames(body)
    if not stripped:
        return []
    try:
        obj = json.loads(stripped)
    except ValueError:
        return []
    return [obj] if isinstance(obj, dict) else []


# Method -> params key whose value is mirrored as the ``Mcp-Name`` header.
# Mirrors the SDK's shared client-emit / server-validate table so both ends
# agree on the field by construction (``resources/read`` names by ``uri``).
_NAME_BEARING_METHODS = {
    "tools/call": "name",
    "prompts/get": "name",
    "resources/read": "uri",
}


def header_value_safe(value: str) -> bool:
    """True when a host-controlled string can ride an HTTP header unmangled.

    ``http.client`` rejects CR/LF in a header value with ``ValueError``
    (header-injection guard) and encodes values latin-1 (``UnicodeEncodeError``
    above U+00FF); neither is in the transport's except-contract, so unsafe
    values must never reach ``urlopen``. Printable ASCII covers every
    legitimate tool/prompt name and resource URI.
    """
    return all(31 < ord(ch) < 127 for ch in value)


class _Unproven(Exception):
    """The listener did not prove this run's secret; nothing was sent."""

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


class _Unauthenticated(Exception):
    """The daemon's authentication gate refused a frame before dispatch.

    Carries the daemon's typed error frames so the caller can settle the
    request with the reconnect instruction when no fresh credential exists.
    """

    def __init__(self, frames: list[dict]) -> None:
        super().__init__("transport authentication refused")
        self.frames = frames
# Endpoints the operator named explicitly (``DAECORE_DAEMON_URL`` or a
# caller-supplied URL). Such an endpoint is an operator decision the relay
# does not spawn automatically. Explicit selection still requires a local
# certificate pin; it does not permit plaintext, proxying, or redirects.
_EXPLICIT_URLS: set[str] = set()
# The longest one identity step (the health proof behind the secret, or the
# ticket challenge) may wait within a request's own budget.
_IDENTITY_STEP_SEC = 5.0


def _identity_unproven(reason: str) -> _DaemonUnreachable:
    return _DaemonUnreachable(f"daemon identity unproven ({reason})", never_sent=True)


class _Exchange:
    """One frame's authenticated POST; identity, retry and send spend one budget.

    The two retries differ on purpose. A failed challenge may mean a replaced
    daemon, so only a changed secret is worth another try. A gate refusal
    proves the frame never ran, so any secret may resend it once, and with no
    secret the daemon's own refusal is the answer.
    """

    def __init__(self, url, host, port, payload, *, timeout, generation, execution_deadline, cancellation):
        self.url = url
        self.host = host
        self.port = port
        self.payload = payload
        self.generation = generation
        self.execution_deadline = execution_deadline
        self.cancellation = cancellation
        self.deadline = time.monotonic() + timeout

    def deliver(self, *, explicit: bool) -> list[dict]:
        self._check_generation()
        secret = self._secret()
        if secret is None:
            return self._deliver_without_secret(explicit)
        try:
            return self._send(secret)
        except _Unproven as first:
            return self._resend_unproven(secret, first)
        except _Unauthenticated as refused:
            return self._resend_refused(refused)

    def _deliver_without_secret(self, explicit: bool) -> list[dict]:
        if not explicit:
            raise _DaemonUnreachable("daemon identity unproven", never_sent=True)
        try:
            return self._send(None)
        except _Unauthenticated as refused:
            return refused.frames

    def _resend_unproven(self, secret: str, first: _Unproven) -> list[dict]:
        fresh = self._reread_secret()
        if not fresh or fresh == secret:
            raise _identity_unproven(first.reason) from first
        try:
            return self._send(fresh)
        except _Unproven as again:
            raise _identity_unproven(again.reason) from again

    def _resend_refused(self, refused: _Unauthenticated) -> list[dict]:
        fresh = self._reread_secret()
        if fresh is None:
            return refused.frames
        try:
            return self._send(fresh)
        except _Unauthenticated as again:
            return again.frames
        except _Unproven as again:
            raise _identity_unproven(again.reason) from again

    def _reread_secret(self) -> str | None:
        self._check_generation()
        identity._forget_secret(self.host, self.port)
        return self._secret()

    def _remaining(self) -> float:
        remaining = self.deadline - time.monotonic()
        if remaining <= 0:
            raise _DaemonUnreachable('relay request deadline expired before dispatch', never_sent=True)
        return remaining

    def _check_generation(self) -> None:
        if self.generation is not None and identity._daemon_generation_from_pidfile(self.url) != self.generation:
            raise _DaemonUnreachable('daemon generation changed before dispatch', never_sent=True)

    def _secret(self) -> str | None:
        # One slow health read must not leave a busy, just-started daemon
        # unproven; the proof itself is unchanged.
        return identity._secret_credential(self.host, self.port, timeout=min(self._remaining(), _IDENTITY_STEP_SEC))

    def _send(self, secret: str | None) -> list[dict]:
        self._check_generation()
        headers = daemon_headers(self.payload)
        if secret is not None:
            ticket, reason = identity.acquire_ticket_detail(
                self.host, self.port, secret, timeout=min(self._remaining(), _IDENTITY_STEP_SEC))
            if ticket is None:
                raise _Unproven(reason)
            headers.update(protocol.ticket_header(ticket))
        self._check_generation()
        kwargs = ({'prepare_body': self._prepare_body}
                  if self.execution_deadline is not None or self.generation is not None else {})
        if self.cancellation is not None:
            kwargs['cancellation'] = self.cancellation
        return _post_jsonrpc_once(self.url, self.payload, timeout=self._remaining(), headers=headers, **kwargs)

    def _prepare_body(self) -> bytes:
        # The pinned connection calls this after TCP/TLS, immediately before
        # sending any request bytes. Response headroom cannot authorize an
        # expired tool or revive its execution allowance.
        self._check_generation()
        if self.execution_deadline is not None and self.payload.get('method') == 'tools/call':
            allowance = self.execution_deadline - time.monotonic()
            if allowance <= 0:
                raise _DaemonUnreachable('tool deadline expired before dispatch', never_sent=True)
            params = self.payload.setdefault('params', {})
            meta = params.setdefault('_meta', {})
            meta[protocol.TOOL_TIMEOUT_META_KEY] = min(allowance, protocol.TOOL_TIMEOUT_SEC)
        return json.dumps(self.payload).encode('utf-8')


def post_jsonrpc(
    url: str,
    payload: dict,
    *,
    timeout: float,
    explicit: bool | None = None,
    generation=None,
    execution_deadline: float | None = None,
    cancellation=None,
) -> list[dict]:
    """POST one JSON-RPC frame carrying a per-frame ticket for this run's secret.

    No content leaves for the default endpoint without a proved secret: the
    secret comes from one pidfile snapshot bound to the listener's health PID,
    and each frame first challenges the listener and sends only when the
    server proof matches. A listener that cannot be proved (no pidfile, a
    squatter, a daemon without the challenge route) is ``_DaemonUnreachable``
    with ``never_sent`` set: the frame provably never left, and recovery may
    wait for or start the real daemon. Because a respawned daemon mints a new
    secret, an unproven challenge first forgets the cached secret and re-reads
    the pidfile once.

    An operator-explicit endpoint (``explicit``, or a URL ``run_relay`` was
    handed) still needs an endpoint-bound local TLS certificate. If it has a
    pin but no usable attach secret, its gate can answer a credential-free
    frame with a typed refusal. Selection never disables transport identity.

    The daemon's authentication gate refuses before dispatch, so its typed
    401 is provable non-execution too: the relay forgets the cached secret,
    re-reads the pidfile once, mints a fresh ticket, and resends once. A
    second refusal settles the frame with the daemon's reconnect error so the
    host sees the cause instead of a silent stall.
    """
    try:
        host, port = protocol.parse_host_port(url)
    except ValueError:
        raise _DaemonUnreachable("daemon endpoint unparseable", never_sent=True) from None
    if explicit is None:
        explicit = url in _EXPLICIT_URLS
    exchange = _Exchange(
        url, host, port, payload, timeout=timeout, generation=generation, execution_deadline=execution_deadline,
        cancellation=cancellation,
    )
    return exchange.deliver(explicit=explicit)


def daemon_headers(payload: dict) -> dict:
    """HTTP headers for one JSON-RPC POST to the daemon.

    The SDK routes on ``MCP-Protocol-Version`` (the 2026-07-28 sessionless
    path) and the spec requires ``Mcp-Method`` (+ ``Mcp-Name`` for named
    calls). A value that cannot ride a header is skipped (the daemon then
    rejects the request with a structured error frame instead of the relay
    crashing in ``http.client``); ``_forward_request`` pre-empts that case
    with an invalid-params answer before the POST.
    """
    headers = {
        "Content-Type": "application/json",
        "Accept": "application/json, text/event-stream",
        "MCP-Protocol-Version": _DAEMON_MCP_PROTOCOL_VERSION,
    }
    method = payload.get("method")
    if isinstance(method, str) and method and header_value_safe(method):
        headers["Mcp-Method"] = method
    params = payload.get("params")
    name_key = _NAME_BEARING_METHODS.get(method) if isinstance(method, str) else None
    name = params.get(name_key) if name_key and isinstance(params, dict) else None
    if isinstance(name, str) and name and header_value_safe(name):
        headers["Mcp-Name"] = name
    return headers


def _raise_pre_dispatch_refusal(exc, body: str, error_frames: list[dict]) -> None:
    """Classify only typed gate refusals that prove the frame never executed."""
    if exc.code not in (401, 503):
        return
    try:
        refusal = json.loads(body)
    except ValueError:
        refusal = None
    if exc.code == 401:
        if protocol.is_unauthenticated_refusal(refusal):
            # The authentication gate refused BEFORE dispatch. The caller
            # may resend once with a fresh credential, or deliver these frames.
            raise _Unauthenticated(error_frames) from exc
        return
    if not isinstance(refusal, dict):
        return
    if refusal.get("error") == protocol.DRAIN_REFUSAL_ERROR:
        # The drain gate refused BEFORE dispatch. Recovery waits for the
        # draining listener to release its port, then delivers the frame once
        # to the successor; TCP aliveness alone cannot establish readiness.
        raise _DaemonUnreachable(
            protocol.DRAIN_REFUSAL_ERROR, never_sent=True, draining=True,
        ) from exc
    if refusal.get("kind") == protocol.LIFECYCLE_MAINTENANCE_KIND:
        # Maintenance also refuses before dispatch, but deliberately holds
        # the daemon: recovery must not wait for a drain or spawn a sibling.
        raise _DaemonUnreachable("daemon in maintenance", never_sent=True) from exc


def _http_error_frames(exc) -> list[dict]:
    """Keep protocol error replies distinct from endpoint loss and gate refusals."""
    from http.client import HTTPException

    try:
        body = exc.read().decode("utf-8", errors="replace")
    except TimeoutError as timeout:
        raise _DaemonUnreachable(str(timeout)) from timeout
    except (OSError, ValueError, HTTPException):
        body = ""
    finally:
        exc.close()
    error_frames = parse_response_body(body, exc.headers.get("Content-Type", ""))
    if exc.code == 404:
        if error_frames:
            # METHOD_NOT_FOUND is the daemon's answer, not endpoint loss.
            return error_frames
        raise _EndpointChanged() from exc
    _raise_pre_dispatch_refusal(exc, body, error_frames)
    # Other HTTP errors can carry JSON-RPC replies. Deliver them so the host
    # sees the daemon's answer instead of silently waiting for its request.
    return error_frames


def _post_jsonrpc_once(
    url: str,
    payload: dict,
    *,
    timeout: float,
    headers: dict,
    prepare_body=None,
    cancellation=None,
) -> list[dict]:
    """POST one JSON-RPC frame; return the daemon's response frames.

    ``headers`` is the complete envelope (daemon headers plus any credential);
    a typed 401 raises ``_Unauthenticated`` for ``post_jsonrpc`` to settle.

    The frames are the JSON-RPC objects the daemon returned for this request
    (empty for a 202 with no body). An HTTP 404 with a JSON-RPC error body is
    the SDK's METHOD_NOT_FOUND answer and is delivered like any other; a
    BODYLESS 404 means the process at the address no longer serves the
    sessionless surface and raises ``_EndpointChanged``.
    ``_DaemonUnreachable`` on a transport failure.
    """
    from http.client import HTTPException
    from urllib.error import HTTPError

    data = json.dumps(payload).encode("utf-8")
    request = identity._build_request(url, data=data, headers=headers, method="POST")
    kwargs = {'before_send': prepare_body} if prepare_body is not None else {}
    if cancellation is not None:
        kwargs['cancellation'] = cancellation
    try:
        with identity.urlopen(request, timeout=timeout, **kwargs) as response:  # noqa: S310 - localhost daemon
            status = response.status
            content_type = response.headers.get("Content-Type", "")
            raw = response.read()
    except HTTPError as exc:
        return _http_error_frames(exc)
    except (OSError, HTTPException) as exc:
        raise _DaemonUnreachable(
            str(exc), never_sent=_is_connection_refused(exc),
        ) from exc

    if status == 202:
        # Accepted notification / response with no body.
        return []
    body_text = raw.decode("utf-8", errors="replace")
    return parse_response_body(body_text, content_type)
