"""Bounded authenticated client for the daemon's one-shot retrieval route."""
from __future__ import annotations

import json
import time
from collections.abc import Callable
from dataclasses import dataclass
from urllib.error import HTTPError, URLError
from urllib.request import Request

from daecore import envconf
from daecore.relay_support import protocol
from daecore.relay_support.identity import credential_header, health_identifies_daecore, urlopen
from daecore.relay_support.protocol import (
    ATTACH_ROUTE_ACQUIRE,
    ATTACH_ROUTE_RELEASE,
    UNAUTHENTICATED_KIND,
    http_url,
    parse_host_port,
)
from daecore.retrieval.contracts import (
    RetrievalContractError,
    RetrievalRequest,
    RetrievalResponse,
)

_RESPONSE_DEADLINE_MESSAGE = (
    'Daecore did not answer before the response deadline; the request may still be running.'
)
_PREPARATION_DEADLINE_MESSAGE = 'Daecore preparation timed out before the search could start.'

_CONTROL_RESPONSE_BYTES = 65_536
# Search returns up to ten whole 200 KiB memories, plus pending memory and
# metadata. JSON escaping can expand each source byte to six response bytes.
_SEARCH_RESPONSE_BYTES = 16 * 1024 * 1024
# Inspection retains its separate transport allowance.
_INSPECTION_RESPONSE_BYTES = 8 * 1024 * 1024


@dataclass(slots=True)
class DaemonRetrievalError(RuntimeError):
    message: str
    code: str = 'daemon_unavailable'
    retryable: bool = True

    def __str__(self) -> str:
        return self.message


class _Deadline:
    def __init__(self, seconds: float, *, message: str = _RESPONSE_DEADLINE_MESSAGE) -> None:
        self._ends = time.monotonic() + max(0.0, seconds)
        self._message = message

    @property
    def remaining(self) -> float:
        return max(0.0, self._ends - time.monotonic())

    def require(self) -> float:
        remaining = self.remaining
        if remaining <= 0:
            raise DaemonRetrievalError(
                self._message,
                code='deadline_exceeded',
            )
        return remaining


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
    deadline = _Deadline(timeout)
    host, port = parse_host_port(url)
    try:
        credential = credential_header(host, port, token, timeout=min(2.0, deadline.require()))
        deadline.require()
        if credential is None:
            raise DaemonRetrievalError('Daecore identity could not be verified')
        request = Request(
            url,
            data=json.dumps(payload, separators=(',', ':')).encode('utf-8'),
            headers={'Content-Type': 'application/json', **credential},
            method='POST',
        )
        try:
            with urlopen(request, timeout=deadline.require()) as response:  # noqa: S310
                status = int(response.status)
                raw = response.read(byte_limit + 1)
        except HTTPError as exc:
            with exc:
                status = int(exc.code)
                raw = exc.read(byte_limit + 1)
        deadline.require()
    except (OSError, TimeoutError, URLError) as exc:
        from daecore.term import reason

        if isinstance(exc, TimeoutError) or isinstance(getattr(exc, 'reason', None), TimeoutError):
            raise DaemonRetrievalError(_RESPONSE_DEADLINE_MESSAGE, code='deadline_exceeded') from exc
        raise DaemonRetrievalError(f'Daecore did not answer: {reason(exc)}') from exc
    if len(raw) > byte_limit:
        raise DaemonRetrievalError(
            'the Daecore search response exceeded its size limit',
            code='response_too_large',
            retryable=False,
        )
    try:
        decoded = json.loads(raw.decode('utf-8'))
    except (UnicodeError, ValueError) as exc:
        raise DaemonRetrievalError(
            'Daecore returned an invalid search response',
            code='invalid_response',
            retryable=False,
        ) from exc
    if not isinstance(decoded, dict):
        raise DaemonRetrievalError(
            'Daecore returned a non-object search response',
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
    from daecore.daemon import trust
    from daecore.daemon.pidfile import STATE_RUNNING, read_pidfile

    deadline = _Deadline(timeout, message=_PREPARATION_DEADLINE_MESSAGE)
    record = read_pidfile(trust.pidfile_path())
    if (
        record is None
        or record.kind != 'current'
        or record.state != STATE_RUNNING
        or not record.complete_current_identity
    ):
        raise DaemonRetrievalError('the Daecore identity record is unavailable')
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
        raise DaemonRetrievalError('the Daecore identity record names another endpoint')
    health = trust.daemon_health(
        host,
        port,
        timeout=min(2.0, deadline.require()),
    )
    if (
        not health_identifies_daecore(health)
        or health.get('pid') != record.pid
    ):
        raise DaemonRetrievalError('Daecore identity could not be verified')
    return published_host, published_port, token


def ensure_daemon_for_demand(
    *,
    budget_sec: float | None = None,
    starting: Callable[[], None] | None = None,
) -> tuple[str, str, int, bool]:
    """Return one trusted endpoint, demand-starting or replacing if needed.

    This is the package-backed counterpart of the native-free relay's route.
    Process identity, stale-runtime replacement, and spawning stay with process
    control; this entry point owns the startup budget. An explicit endpoint
    belongs to its operator: an unreachable remote URL never becomes authority
    to start a local process. ``starting`` is called once, before Daecore is
    recovered or started, so a caller can say it is waiting for that.
    """
    from daecore.daemon import spawning, trust

    total_budget = (
        float(envconf.get('DAECORE_LAUNCHER_SPAWN_BUDGET_SEC'))
        if budget_sec is None
        else max(0.0, float(budget_sec))
    )
    deadline = time.monotonic() + total_budget

    def remaining() -> float:
        return max(0.0, deadline - time.monotonic())

    url, host, port, explicit_url = trust.resolve_endpoint()
    if trust.daemon_trusted(host, port, explicit_url=explicit_url):
        return url, host, port, explicit_url
    if explicit_url:
        raise RuntimeError(
            f'the explicit Daecore endpoint {host}:{port} is unavailable'
        )
    if starting is not None:
        starting()

    from daecore.daemon.automatic_recovery import (
        attempt_automatic_maintenance_recovery,
    )

    attempt_automatic_maintenance_recovery()
    if remaining() <= 0:
        # Recovery runs to completion; an expired budget then ends preparation either way.
        raise DaemonRetrievalError(_PREPARATION_DEADLINE_MESSAGE, code='deadline_exceeded')
    if trust.daemon_trusted(host, port, explicit_url=False):
        return url, host, port, explicit_url

    spawn_budget = remaining()
    if spawn_budget <= 0:
        raise RuntimeError('the Daecore start deadline expired before launch')
    if not spawning.spawn_and_wait(
        host, port, False, budget_sec=spawn_budget, recover_untrusted=True,
    ):
        raise RuntimeError(f'Daecore did not become ready at {host}:{port}')
    return url, host, port, explicit_url


def execute_daemon_retrieval(
    request: RetrievalRequest,
    *,
    starting: Callable[[], None] | None = None,
    ready: Callable[[], None] | None = None,
) -> RetrievalResponse:
    """Prepare once, then give retrieval and attachment cleanup independent budgets.

    ``starting`` is called before Daecore is started on demand, and ``ready``
    once Daecore answers, before the retrieval, so a caller can name each wait.
    """
    preparation = _Deadline(float(envconf.get('DAECORE_LAUNCHER_SPAWN_BUDGET_SEC')),
                            message=_PREPARATION_DEADLINE_MESSAGE)
    try:
        _mcp_url, host, port, explicit_url = ensure_daemon_for_demand(
            budget_sec=preparation.require(), starting=starting,
        )
    except DaemonRetrievalError:
        raise
    except Exception as exc:
        from daecore.term import reason

        raise DaemonRetrievalError(f'Daecore could not start: {reason(exc)}') from exc
    if explicit_url:
        raise DaemonRetrievalError(
            'CLI search requires the local authenticated Daecore service; '
            'remove DAECORE_DAEMON_URL and retry',
            code='explicit_daemon_url_unsupported',
            retryable=False,
        )
    if ready is not None:
        ready()
    host, port, token = _credentials(
        host,
        port,
        timeout=preparation.require(),
    )
    status, attached = _post_json(
        http_url(host, port, ATTACH_ROUTE_ACQUIRE),
        token,
        {'kind': 'operation'},
        timeout=preparation.require(),
        byte_limit=_CONTROL_RESPONSE_BYTES,
    )
    attachment_id = attached.get('attachment_id')
    if status != 200 or not isinstance(attachment_id, str) or not attachment_id:
        raise DaemonRetrievalError(
            str(attached.get('error') or 'Daecore refused the search attachment'),
            code='attachment_refused',
        )
    try:
        preparation.require()
        _status, payload = _post_json(
            http_url(host, port, '/retrieval'),
            token,
            request.to_payload(),
            timeout=protocol.TOOL_RESPONSE_TIMEOUT_SEC,
            byte_limit=(_SEARCH_RESPONSE_BYTES if request.mode == 'search'
                        else _INSPECTION_RESPONSE_BYTES),
        )
        if payload.get('kind') == UNAUTHENTICATED_KIND:
            # The gate refused before the route ran; its body is the typed
            # refusal, not a retrieval envelope.
            raise DaemonRetrievalError(
                'Daecore refused the search credential',
                code='authentication_refused',
            )
        try:
            response = RetrievalResponse.from_payload(payload)
        except RetrievalContractError as exc:
            raise DaemonRetrievalError(
                f'Daecore returned an incompatible search response: {exc}',
                code='invalid_response',
                retryable=False,
            ) from exc
        if response.request and response.request != request.to_payload():
            raise DaemonRetrievalError(
                'the Daecore search response belongs to another request',
                code='invalid_response',
                retryable=False,
            )
        if (_status == 200) != response.ok:
            raise DaemonRetrievalError(
                'the Daecore response status contradicted its search result',
                code='invalid_response',
                retryable=False,
            )
        return response
    finally:
        try:
            _post_json(
                http_url(host, port, ATTACH_ROUTE_RELEASE),
                token,
                {'attachment_id': attachment_id},
                timeout=2.0,
                byte_limit=_CONTROL_RESPONSE_BYTES,
            )
        except Exception:  # noqa: BLE001 - cleanup cannot replace the search outcome
            # Lease expiry remains the fallback; cleanup cannot replace the primary outcome.
            pass


__all__ = [
    'DaemonRetrievalError',
    'ensure_daemon_for_demand',
    'execute_daemon_retrieval',
]
