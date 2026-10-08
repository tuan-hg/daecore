"""One authentication gate for every daemon route.

Possession of the per-run attach secret published in the pidfile proves that a
caller can read this installation's home; loopback origin, process name, and
MCP client metadata never do. The gate runs outside drain admission, so a
refused request never becomes demand, never enters the drain counter, and never
opens a request span. Routes map to scopes; every first-party caller holds all
three today, and pairing later mints narrower principals through this same
verifier rather than a second one.

The public health tier and the credential challenge are the only
unauthenticated requests; every other route accepts exactly one credential
shape, the per-frame ticket. The wire contract itself (header spellings, the
ticket shape, the typed refusal frame) is owned by the relay module so the
relay and the daemon cannot drift apart.
"""
from __future__ import annotations

import json
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass

from daecore.relay_support.protocol import (
    ATTACH_ROUTE_ACQUIRE,
    ATTACH_ROUTE_CHALLENGE,
    AUTHORIZATION_HEADER,
    BEARER_SCHEME,
    HEALTH_ROUTE,
    MCP_ROUTE,
    UNAUTHENTICATED_KIND,
    unauthenticated_jsonrpc_error,
)

SCOPE_CONTENT = 'content'
SCOPE_ATTACH = 'attach'
SCOPE_ADMIN = 'admin'
INSTALLATION_SCOPES = frozenset({SCOPE_CONTENT, SCOPE_ATTACH, SCOPE_ADMIN})

CREDENTIAL_BEARER = 'bearer'

PRINCIPAL_SCOPE_KEY = 'daecore.principal'
WWW_AUTHENTICATE = 'Bearer realm="daecore"'

REFUSAL_UNAUTHENTICATED = 'unauthenticated'
REFUSAL_INVALID = 'invalid'
REFUSAL_SCOPE = 'scope'
# How long after the last bare MCP frame Doctor and ``status`` keep pointing at
# a host relay that predates the gate. A reconnected host stops sending them,
# so the signal clears on its own instead of outliving the remediation.
LEGACY_RELAY_WINDOW_SEC = 600.0

_MAX_REFUSED_BODY_BYTES = 1 << 20


@dataclass(frozen=True)
class Principal:
    """Who is calling, as far as the transport can prove."""

    kind: str
    scopes: frozenset[str]
    credential: str


def required_scope(path: str, method: str) -> str | None:
    """The scope a route demands; ``None`` is the public tier.

    Every path the daemon does not deliberately publish fails closed onto the
    content scope, so an unknown or future route cannot be probed anonymously.
    """
    if path == HEALTH_ROUTE and method.upper() == 'GET':
        return None
    if path == ATTACH_ROUTE_CHALLENGE and method.upper() == 'POST':
        # The challenge is how a caller obtains a credential; it carries no
        # content and proves nothing about the caller.
        return None
    if _is_attach_path(path):
        return SCOPE_ATTACH
    if path.startswith('/admin/'):
        return SCOPE_ADMIN
    return SCOPE_CONTENT


def _is_attach_path(path: str) -> bool:
    return path == ATTACH_ROUTE_ACQUIRE or path.startswith(ATTACH_ROUTE_ACQUIRE + '/')


def _header_map(scope: dict) -> dict[str, str]:
    headers: dict[str, str] = {}
    for raw_name, raw_value in scope.get('headers') or ():
        try:
            name = bytes(raw_name).decode('latin-1').lower()
            value = bytes(raw_value).decode('latin-1')
        except (TypeError, ValueError):
            continue
        headers.setdefault(name, value)
    return headers


def _bearer_token(headers: dict[str, str]) -> str | None:
    """The bearer token from ``Authorization``, or None when the header is absent.

    An empty string means the header was present but did not carry a usable
    bearer credential, which is a failed authentication rather than an absent one.
    """
    raw = headers.get(AUTHORIZATION_HEADER.lower())
    if raw is None:
        return None
    scheme, _, token = raw.strip().partition(' ')
    if scheme.lower() != BEARER_SCHEME.lower():
        return ''
    return token.strip()


def authenticate(
    headers: dict[str, str],
    *,
    verify_ticket: Callable[[str], bool],
) -> tuple[Principal | None, str | None]:
    """Resolve a principal from the request headers.

    The bearer carries a per-frame ticket checked by ``verify_ticket``.
    Returns ``(principal, None)`` on success or ``(None, refusal_kind)`` when
    no accepted credential proves the caller.
    """
    bearer = _bearer_token(headers)
    if bearer is not None:
        if bearer and verify_ticket(bearer):
            return Principal('installation', INSTALLATION_SCOPES, CREDENTIAL_BEARER), None
        return None, REFUSAL_INVALID
    return None, REFUSAL_UNAUTHENTICATED


class RefusalCounters:
    """Content-free tallies of refused requests since the daemon started.

    Doctor and ``status`` read them so an operator sees "a host relay predates
    transport authentication" instead of silent tool errors. No path, header
    value, or body ever enters the counters.
    """

    def __init__(self, *, monotonic: Callable[[], float] = time.monotonic) -> None:
        self._lock = threading.Lock()
        self._monotonic = monotonic
        self._counts: dict[str, int] = {
            REFUSAL_UNAUTHENTICATED: 0,
            REFUSAL_INVALID: 0,
            REFUSAL_SCOPE: 0,
        }
        self._mcp_unauthenticated = 0
        self._mcp_unauthenticated_at: float | None = None

    def record(self, kind: str, *, path: str) -> None:
        with self._lock:
            self._counts[kind] = self._counts.get(kind, 0) + 1
            if kind == REFUSAL_UNAUTHENTICATED and _is_mcp_path(path):
                self._mcp_unauthenticated += 1
                self._mcp_unauthenticated_at = self._monotonic()

    def snapshot(self) -> dict[str, object]:
        with self._lock:
            last = self._mcp_unauthenticated_at
            recent = last is not None and (
                self._monotonic() - last <= LEGACY_RELAY_WINDOW_SEC
            )
            return {
                'refused': dict(self._counts),
                'mcp_unauthenticated': self._mcp_unauthenticated,
                'legacy_relay_suspected': recent,
            }

    def reset(self) -> None:
        with self._lock:
            for key in self._counts:
                self._counts[key] = 0
            self._mcp_unauthenticated = 0
            self._mcp_unauthenticated_at = None


_counters = RefusalCounters()


def refusal_snapshot() -> dict[str, object]:
    return _counters.snapshot()


def reset_refusal_counters() -> None:
    _counters.reset()


def _is_mcp_path(path: str) -> bool:
    return path == MCP_ROUTE or path.startswith(MCP_ROUTE + '/')


async def _drain_body(receive, *, limit: int) -> bytes | None:
    """Read a refused request's body up to ``limit``; None when it overflows."""
    chunks: list[bytes] = []
    total = 0
    while True:
        message = await receive()
        if message.get('type') == 'http.disconnect':
            break
        body = message.get('body', b'') or b''
        total += len(body)
        if total > limit:
            return None
        chunks.append(body)
        if not message.get('more_body', False):
            break
    return b''.join(chunks)


def _request_id_from_body(body: bytes | None):
    if not body:
        return None
    try:
        frame = json.loads(body.decode('utf-8'))
    except (UnicodeDecodeError, ValueError):
        return None
    if not isinstance(frame, dict):
        return None
    request_id = frame.get('id')
    if isinstance(request_id, bool) or not isinstance(request_id, int | str):
        return None
    return request_id


def refusal_body(path: str, request_id) -> dict:
    """The typed refusal payload; JSON-RPC shaped on the MCP route.

    A relay started before the enforcement cut forwards any non-404, non-503
    error body verbatim, so on ``/mcp`` the refusal echoes the request id and
    carries the reconnect instruction the host will display.
    """
    if _is_mcp_path(path):
        return unauthenticated_jsonrpc_error(request_id, reconnect_required=True)
    return {'error': 'authentication required', 'kind': UNAUTHENTICATED_KIND}


class AuthenticationGateASGI:
    """Pure ASGI wrapper: authenticate, then admit or refuse before any span."""

    def __init__(
        self,
        app,
        *,
        verify_ticket: Callable[[str], bool],
    ) -> None:
        self._app = app
        self._verify_ticket = verify_ticket

    def __getattr__(self, name):
        # Tests and tooling reach Starlette attributes through the wrapper.
        return getattr(self._app, name)

    async def __call__(self, scope, receive, send):
        if scope.get('type') != 'http':
            await self._app(scope, receive, send)
            return
        path = scope.get('path') or ''
        method = str(scope.get('method') or 'GET')
        principal, failure = authenticate(
            _header_map(scope), verify_ticket=self._verify_ticket,
        )
        scope[PRINCIPAL_SCOPE_KEY] = principal
        needed = required_scope(path, method)
        if needed is None:
            await self._app(scope, receive, send)
            return
        if principal is None:
            _counters.record(failure or REFUSAL_UNAUTHENTICATED, path=path)
            await self._refuse(scope, receive, send, path=path)
            return
        if needed not in principal.scopes:
            _counters.record(REFUSAL_SCOPE, path=path)
            await self._refuse(scope, receive, send, path=path)
            return
        await self._app(scope, receive, send)

    async def _refuse(self, scope, receive, send, *, path: str) -> None:
        request_id = None
        if _is_mcp_path(path) and str(scope.get('method') or '').upper() == 'POST':
            request_id = _request_id_from_body(
                await _drain_body(receive, limit=_MAX_REFUSED_BODY_BYTES),
            )
        payload = json.dumps(refusal_body(path, request_id)).encode('utf-8')
        await send({
            'type': 'http.response.start',
            'status': 401,
            'headers': [
                (b'content-type', b'application/json'),
                (b'content-length', str(len(payload)).encode('ascii')),
                (b'www-authenticate', WWW_AUTHENTICATE.encode('ascii')),
            ],
        })
        await send({'type': 'http.response.body', 'body': payload, 'more_body': False})


__all__ = [
    'CREDENTIAL_BEARER',
    'INSTALLATION_SCOPES',
    'PRINCIPAL_SCOPE_KEY',
    'LEGACY_RELAY_WINDOW_SEC',
    'REFUSAL_INVALID',
    'REFUSAL_SCOPE',
    'REFUSAL_UNAUTHENTICATED',
    'SCOPE_ADMIN',
    'SCOPE_ATTACH',
    'SCOPE_CONTENT',
    'WWW_AUTHENTICATE',
    'AuthenticationGateASGI',
    'Principal',
    'RefusalCounters',
    'authenticate',
    'refusal_body',
    'refusal_snapshot',
    'required_scope',
    'reset_refusal_counters',
]
