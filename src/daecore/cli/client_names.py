"""How a recorded client is named on screen: exactly as it was recorded.

MCP clients name themselves when they connect, and Daecore records that name,
or the name setup supplied for a host it connected. Screens show it unchanged
rather than guessing which app it belongs to. Only Daecore's own identities read
differently: its command line records its writes as ``operator``, and a client
that sent no name is recorded as ``unknown``.

Devin CLI's client sends only ``rmcp``, its library's name, so setup labels
Devin's own connection ``devin``. When Devin uses a connection set up for
another agent app, it can appear as ``rmcp``. Screens explain the pair together.
"""
from __future__ import annotations

from collections.abc import Iterable

from daecore import term

_OWN = {'operator': 'CLI', 'unknown': 'unnamed client'}


def client_label(name: str) -> str:
    """A recorded client name as shown; only Daecore's own identities change."""
    return _OWN.get(name, name)


def explain_same_app(names: Iterable[str], *, stream) -> None:
    """Say when two recorded names on screen are one app reached two ways."""
    if {'devin', 'rmcp'} <= set(names):
        term.step('info', 'Both devin and rmcp are Devin CLI',
                  detail='its own connection, and one set up for another agent app', stream=stream)


__all__ = ['client_label', 'explain_same_app']
