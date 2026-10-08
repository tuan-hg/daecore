"""Per-request daemon tickets for first-party ``httpx2`` clients.

The MCP SDK talks to the daemon over an ``httpx2`` client (its own fork of
httpx, which also carries the SSE support the streamable transport needs),
and every request it makes needs its own single-use ticket. This ``Auth``
flow performs the relay-owned challenge before each request: it sends a
client nonce to ``/attach/challenge``, checks that the daemon's answer was
minted from the installation's attach secret, and only then attaches the ticket.
A listener that fails the challenge receives nothing derived from the secret
and the request is abandoned with :class:`DaemonIdentityError`.

Only the challenge response is read here. The authenticated request's
response is left untouched so the SDK's streaming reads, including the
long-lived server-to-client event stream, are never buffered by the flow.
"""
from __future__ import annotations

import json

import httpx2

from daecore.relay_support.protocol import (
    ATTACH_ROUTE_CHALLENGE,
    http_url,
    new_nonce,
    ticket_from_challenge,
    ticket_header,
)

_CHALLENGE_TIMEOUT_SEC = 5.0


class DaemonIdentityError(RuntimeError):
    """The listener did not prove it holds this installation's attach secret."""


class DaemonTicketAuth(httpx2.Auth):
    """Challenge-then-ticket authentication for one daemon endpoint."""

    requires_request_body = False
    requires_response_body = False

    def __init__(self, secret: str, host: str, port: int) -> None:
        self._secret = secret
        self._host = host
        self._port = port

    def _challenge_request(self, request: httpx2.Request, nonce: str) -> httpx2.Request:
        # A request built inside an auth flow carries no timeout of its own
        # and would wait forever. The challenge is one small loopback
        # exchange: inherit the outer request's limits, capped so a long SSE
        # read timeout never applies to it.
        outer = request.extensions.get('timeout') or {}
        timeout = {
            key: _CHALLENGE_TIMEOUT_SEC if outer.get(key) is None
            else min(float(outer[key]), _CHALLENGE_TIMEOUT_SEC)
            for key in ('connect', 'read', 'write', 'pool')
        }
        return httpx2.Request(
            'POST',
            http_url(self._host, self._port, ATTACH_ROUTE_CHALLENGE),
            content=json.dumps({'nonce': nonce}).encode('utf-8'),
            headers={'Content-Type': 'application/json'},
            extensions={'timeout': timeout},
        )

    def _attach(self, request: httpx2.Request, nonce: str, response: httpx2.Response) -> None:
        ticket = self._ticket_from(nonce, response)
        if ticket is None:
            raise DaemonIdentityError(
                f'daemon at {self._host}:{self._port} did not prove the attach secret',
            )
        request.headers.update(ticket_header(ticket))

    def sync_auth_flow(self, request: httpx2.Request):
        nonce = new_nonce()
        response = yield self._challenge_request(request, nonce)
        response.read()
        self._attach(request, nonce, response)
        yield request

    async def async_auth_flow(self, request: httpx2.Request):
        nonce = new_nonce()
        response = yield self._challenge_request(request, nonce)
        await response.aread()
        self._attach(request, nonce, response)
        yield request

    def _ticket_from(self, nonce: str, response: httpx2.Response) -> str | None:
        if response.status_code != 200:
            return None
        try:
            payload = json.loads(response.content.decode('utf-8'))
        except (UnicodeDecodeError, ValueError):
            return None
        if not isinstance(payload, dict):
            return None
        return ticket_from_challenge(self._secret, nonce, payload.get('nonce'))


__all__ = ['DaemonIdentityError', 'DaemonTicketAuth']
