"""Mint real per-request tickets for tests that drive the daemon's wrapped app.

Every ticket is single-use, so a helper is called once per driven request.
The registry under test answers the challenge exactly as the route would and
the ticket is derived by the same relay helper every first-party client uses.
"""
from __future__ import annotations

from daecore.relay_support import protocol


def mint_ticket(registry, secret: str) -> str:
    """One fresh ticket for ``secret`` against ``registry``."""
    client_nonce = protocol.new_nonce()
    answer = registry.issue_challenge(client_nonce)
    assert answer is not None, 'registry has no attach secret installed'
    ticket = protocol.ticket_from_challenge(secret, client_nonce, answer)
    assert ticket is not None, 'the registry answered with another secret'
    return ticket


def ticket_header(registry, secret: str) -> dict[str, str]:
    return protocol.ticket_header(mint_ticket(registry, secret))


def ticket_header_bytes(registry, secret: str) -> tuple[bytes, bytes]:
    """The ASGI header pair for one fresh ticket."""
    (name, value), = ticket_header(registry, secret).items()
    return name.lower().encode(), value.encode()


__all__ = ['mint_ticket', 'ticket_header', 'ticket_header_bytes']
