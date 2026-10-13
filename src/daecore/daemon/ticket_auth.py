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
import time
from pathlib import Path

import httpx2

from daecore.relay_support import identity
from daecore.relay_support.protocol import (
    ATTACH_ROUTE_CHALLENGE,
    http_url,
    new_nonce,
    parse_host_port,
    ticket_from_challenge,
    ticket_header,
)

_CHALLENGE_TIMEOUT_SEC = 5.0
_CHALLENGE_MAX_BYTES = 4096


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
        host, port = parse_host_port(str(request.url))
        if request.url.scheme != 'https' or not identity.same_daemon_endpoint(
            host, port, self._host, self._port,
        ):
            raise DaemonIdentityError('daemon credential cannot be sent to a different endpoint')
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
            headers={'Content-Type': 'application/json', 'Accept-Encoding': 'identity'},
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
        try:
            self._check_envelope(response)
            body = bytearray()
            deadline = time.monotonic() + _CHALLENGE_TIMEOUT_SEC
            chunks = [response.content] if response.is_stream_consumed else response.iter_raw()
            for chunk in chunks:
                self._append_chunk(body, chunk, deadline)
            # httpx reads intermediate auth responses again for its history.
            # Cache only the bounded payload; the network stream is exhausted.
            response._content = bytes(body)
        finally:
            response.close()
        self._attach(request, nonce, response)
        yield request

    async def async_auth_flow(self, request: httpx2.Request):
        nonce = new_nonce()
        response = yield self._challenge_request(request, nonce)
        try:
            self._check_envelope(response)
            body = bytearray()
            deadline = time.monotonic() + _CHALLENGE_TIMEOUT_SEC
            if response.is_stream_consumed:
                self._append_chunk(body, response.content, deadline)
            else:
                async for chunk in response.aiter_raw():
                    self._append_chunk(body, chunk, deadline)
            response._content = bytes(body)
        finally:
            await response.aclose()
        self._attach(request, nonce, response)
        yield request

    @staticmethod
    def _check_envelope(response: httpx2.Response) -> None:
        if response.status_code != 200:
            raise DaemonIdentityError('daemon challenge was refused')
        if response.headers.get('Content-Encoding', 'identity').strip().lower() != 'identity':
            raise DaemonIdentityError('daemon challenge uses an unsupported content encoding')

    @staticmethod
    def _append_chunk(body: bytearray, chunk: bytes, deadline: float) -> None:
        if time.monotonic() >= deadline or len(body) + len(chunk) > _CHALLENGE_MAX_BYTES:
            raise DaemonIdentityError('daemon challenge exceeds its response budget')
        body.extend(chunk)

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


def daemon_http_client(url: str, *, pidfile: Path | None = None) -> httpx2.AsyncClient:
    """Bind SDK requests, credentials and TLS to one local identity snapshot."""
    host, port = parse_host_port(url)
    if not url.startswith('https://'):
        raise DaemonIdentityError('local daemon traffic requires pinned HTTPS')
    try:
        certificate, secret = identity.endpoint_identity(host, port, pidfile=pidfile)
        context = identity.tls_client_context(certificate)
    except (OSError, ValueError) as exc:
        raise DaemonIdentityError(str(exc)) from exc
    return httpx2.AsyncClient(
        auth=DaemonTicketAuth(secret, host, port), verify=context,
        follow_redirects=False, trust_env=False, timeout=httpx2.Timeout(30.0, read=300.0),
    )


__all__ = ['DaemonIdentityError', 'DaemonTicketAuth', 'daemon_http_client']
