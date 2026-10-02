"""Bounded authenticated client for the daemon's one-shot retrieval route."""
from __future__ import annotations

import json
import time
from dataclasses import dataclass
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from daecore.relay import (
    ATTACH_ROUTE_ACQUIRE,
    ATTACH_ROUTE_RELEASE,
    UNAUTHENTICATED_KIND,
    credential_header,
    health_identifies_daecore,
    http_url,
    parse_host_port,
)
from daecore.retrieval.contracts import (
    RetrievalContractError,
    RetrievalRequest,
    RetrievalResponse,
)

_DEFAULT_DEADLINE_SEC = 30.0
_MAX_DEADLINE_SEC = 300.0
_CONTROL_RESPONSE_BYTES = 65_536
# Search returns up to ten whole 200 KiB memories, plus pending memory and
# metadata. JSON escaping can expand each source byte to six response bytes.
_SEARCH_RESPONSE_BYTES = 16 * 1024 * 1024
# Inspection retains its separate transport allowance.
_INSPECTION_RESPONSE_BYTES = 8 * 1024 * 1024


@dataclass(frozen=True, slots=True)
class DaemonRetrievalError(RuntimeError):
    message: str
    code: str = 'daemon_unavailable'
    retryable: bool = True

    def __str__(self) -> str:
        return self.message


class _Deadline:
    def __init__(self, seconds: float) -> None:
        self._ends = time.monotonic() + max(0.0, seconds)

    @property
    def remaining(self) -> float:
        return max(0.0, self._ends - time.monotonic())

    def require(self) -> float:
        remaining = self.remaining
        if remaining <= 0:
            raise DaemonRetrievalError(
                'the search deadline expired before the daemon answered',
                code='deadline_exceeded',
            )
        return remaining


def _deadline_seconds() -> float:
    from daecore import envconf

    try:
        configured = float(envconf.get('DAECORE_MCP_TOOL_TIMEOUT_SEC'))
    except (TypeError, ValueError):
        configured = _DEFAULT_DEADLINE_SEC
    if configured <= 0:
        configured = _DEFAULT_DEADLINE_SEC
    return min(_MAX_DEADLINE_SEC, max(1.0, configured))


def _post_json(
    url: str,
    token: str,
    payload: dict,
    *,
    timeout: float,
    byte_limit: int,
) -> tuple[int, dict]:
    # One per-request ticket minted from the pidfile secret after the daemon
    # proved it; a listener that fails the challenge receives nothing.
    host, port = parse_host_port(url)
    credential = credential_header(host, port, token, timeout=max(0.1, min(2.0, timeout)))
    if credential is None:
        raise DaemonRetrievalError('the daemon identity could not be verified')
    request = Request(
        url,
        data=json.dumps(payload, separators=(',', ':')).encode('utf-8'),
        headers={'Content-Type': 'application/json', **credential},
        method='POST',
    )
    try:
        with urlopen(request, timeout=max(0.1, timeout)) as response:  # noqa: S310
            status = int(response.status)
            raw = response.read(byte_limit + 1)
    except HTTPError as exc:
        status = int(exc.code)
        raw = exc.read(byte_limit + 1)
    except (OSError, TimeoutError, URLError) as exc:
        raise DaemonRetrievalError(
            f'the Daecore daemon did not answer: {type(exc).__name__}',
        ) from exc
    if len(raw) > byte_limit:
        raise DaemonRetrievalError(
            'the daemon retrieval response exceeded its size limit',
            code='response_too_large',
            retryable=False,
        )
    try:
        decoded = json.loads(raw.decode('utf-8'))
    except (UnicodeError, ValueError) as exc:
        raise DaemonRetrievalError(
            'the daemon returned an invalid retrieval response',
            code='invalid_response',
            retryable=False,
        ) from exc
    if not isinstance(decoded, dict):
        raise DaemonRetrievalError(
            'the daemon returned a non-object retrieval response',
            code='invalid_response',
            retryable=False,
        )
    return status, decoded


def _credentials(
    host: str,
    port: int,
    *,
    timeout: float,
) -> tuple[str, int, str]:
    from daecore.daemon import process_control as control
    from daecore.daemon.pidfile import STATE_RUNNING, read_pidfile

    record = read_pidfile(control.pidfile_path())
    if (
        record is None
        or record.kind != 'current'
        or record.state != STATE_RUNNING
        or not record.complete_current_identity
    ):
        raise DaemonRetrievalError('the daemon identity record is unavailable')
    fields = record.fields
    published_host = str(fields['host'])
    published_port = int(fields['port'])
    token = fields.get('attach_token')
    if (
        published_host != host
        or published_port != port
        or not isinstance(token, str)
        or not token
    ):
        raise DaemonRetrievalError('the daemon identity record names another endpoint')
    health = control.daemon_health(
        host,
        port,
        timeout=max(0.01, min(2.0, timeout)),
    )
    if (
        not health_identifies_daecore(health)
        or health.get('pid') != record.pid
    ):
        raise DaemonRetrievalError('the daemon identity could not be verified')
    return published_host, published_port, token


def ensure_daemon_for_demand(
    *,
    budget_sec: float | None = None,
) -> tuple[str, str, int, bool]:
    """Return one trusted endpoint, demand-starting or replacing if needed.

    This is the package-backed counterpart of the native-free relay's route.
    Process identity, stale-runtime replacement, and spawning stay with process
    control; this entry point owns the startup budget. An explicit endpoint
    belongs to its operator: an unreachable remote URL never becomes authority
    to start a local process.
    """
    from daecore import envconf, relay
    from daecore.daemon import process_control as control

    total_budget = (
        float(envconf.get('DAECORE_LAUNCHER_SPAWN_BUDGET_SEC'))
        if budget_sec is None
        else max(0.0, float(budget_sec))
    )
    deadline = time.monotonic() + total_budget

    def remaining() -> float:
        return max(0.0, deadline - time.monotonic())

    url, host, port, explicit_url = control.resolve_endpoint()
    if control.daemon_trusted(host, port, explicit_url=explicit_url):
        return url, host, port, explicit_url
    if explicit_url:
        raise RuntimeError(
            f'explicit daemon endpoint {host}:{port} is unavailable'
        )

    from daecore.daemon.automatic_recovery import (
        attempt_automatic_maintenance_recovery,
    )

    attempt_automatic_maintenance_recovery()
    if control.daemon_trusted(host, port, explicit_url=False):
        return url, host, port, explicit_url

    lock_timeout = min(5.0, remaining())
    if lock_timeout <= 0:
        raise RuntimeError('daemon demand-start deadline expired before spawn')
    with control.spawn_lock(timeout_sec=lock_timeout) as held:
        if not held:
            wait_budget = min(control.peer_spawn_wait_timeout(), remaining())
            if wait_budget > 0 and control.wait_for_daemon(
                host,
                port,
                timeout_sec=wait_budget,
                explicit_url=False,
            ):
                return url, host, port, explicit_url
            raise RuntimeError(
                'daemon spawn lock was unavailable and no peer daemon became ready'
            )
        # The first probe preceded lock acquisition. Recheck under the lock so
        # concurrent CLI and MCP demand-starts converge on one process.
        if control.daemon_trusted(host, port, explicit_url=False):
            return url, host, port, explicit_url
        if relay.tcp_alive(host, port) and not control.recover_untrusted_daemon(host, port):
            raise RuntimeError(
                f'daemon at {host}:{port} is live but could not be replaced safely'
            )
        spawn_budget = remaining()
        if spawn_budget <= 0:
            raise RuntimeError('daemon demand-start deadline expired before spawn')
        if not control.spawn_and_wait(
            host,
            port,
            False,
            budget_sec=spawn_budget,
        ):
            raise RuntimeError(f'daemon did not become ready at {host}:{port}')
        return url, host, port, explicit_url


def execute_daemon_retrieval(
    request: RetrievalRequest,
    *,
    deadline_sec: float | None = None,
) -> RetrievalResponse:
    """Demand-start, attach, execute, and release under one deadline."""
    deadline = _Deadline(
        _deadline_seconds() if deadline_sec is None else float(deadline_sec)
    )
    try:
        _mcp_url, host, port, explicit_url = ensure_daemon_for_demand(
            budget_sec=deadline.require(),
        )
    except DaemonRetrievalError:
        raise
    except Exception as exc:
        raise DaemonRetrievalError(
            f'the Daecore daemon could not start: {type(exc).__name__}: {exc}',
        ) from exc
    if explicit_url:
        raise DaemonRetrievalError(
            'daemon-backed CLI search requires the local authenticated daemon; '
            'remove DAECORE_DAEMON_URL and retry',
            code='explicit_daemon_url_unsupported',
            retryable=False,
        )
    host, port, token = _credentials(
        host,
        port,
        timeout=deadline.require(),
    )
    status, attached = _post_json(
        http_url(host, port, ATTACH_ROUTE_ACQUIRE),
        token,
        {'kind': 'operation'},
        timeout=deadline.require(),
        byte_limit=_CONTROL_RESPONSE_BYTES,
    )
    attachment_id = attached.get('attachment_id')
    if status != 200 or not isinstance(attachment_id, str) or not attachment_id:
        raise DaemonRetrievalError(
            str(attached.get('error') or 'the daemon refused the search attachment'),
            code='attachment_refused',
        )
    try:
        _status, payload = _post_json(
            http_url(host, port, '/retrieval'),
            token,
            request.to_payload(),
            timeout=deadline.require(),
            byte_limit=(_SEARCH_RESPONSE_BYTES if request.mode == 'search'
                        else _INSPECTION_RESPONSE_BYTES),
        )
        if payload.get('kind') == UNAUTHENTICATED_KIND:
            # The gate refused before the route ran; its body is the typed
            # refusal, not a retrieval envelope.
            raise DaemonRetrievalError(
                'the daemon refused the retrieval credential',
                code='authentication_refused',
            )
        try:
            response = RetrievalResponse.from_payload(payload)
        except RetrievalContractError as exc:
            raise DaemonRetrievalError(
                f'the daemon returned an incompatible retrieval response: {exc}',
                code='invalid_response',
                retryable=False,
            ) from exc
        if response.request and response.request != request.to_payload():
            raise DaemonRetrievalError(
                'the daemon retrieval response belongs to another request',
                code='invalid_response',
                retryable=False,
            )
        if (_status == 200) != response.ok:
            raise DaemonRetrievalError(
                'the daemon response status contradicted its retrieval result',
                code='invalid_response',
                retryable=False,
            )
        return response
    finally:
        remaining = deadline.remaining
        if remaining > 0:
            try:
                _post_json(
                    http_url(host, port, ATTACH_ROUTE_RELEASE),
                    token,
                    {'attachment_id': attachment_id},
                    timeout=min(2.0, remaining),
                    byte_limit=_CONTROL_RESPONSE_BYTES,
                )
            except DaemonRetrievalError:
                # The in-memory lease expires by itself. Never replace the
                # completed search result with a cleanup-only transport fault.
                pass


__all__ = [
    'DaemonRetrievalError',
    'ensure_daemon_for_demand',
    'execute_daemon_retrieval',
]
