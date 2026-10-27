"""How a recorded client is named on screen: exactly as it named itself.

MCP clients name themselves when they connect, and Daecore records that name.
Screens show it unchanged rather than guessing which app it belongs to. Only
Daecore's own identities read differently: its command line records its
writes as ``operator``, and a client that sent no name is recorded as ``unknown``.
"""
from __future__ import annotations

_OWN = {'operator': 'CLI', 'unknown': 'unnamed client'}


def client_label(name: str) -> str:
    """A recorded client name as shown; only Daecore's own identities change."""
    return _OWN.get(name, name)


__all__ = ['client_label']
