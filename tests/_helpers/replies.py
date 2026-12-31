"""Tool replies and the internal packets they render.

The tool guard validates and audits an internal packet, then serializes its
rendering. Tests that pin what a producer built read the recorded packet;
tests of what an agent receives read the reply itself.
"""
from __future__ import annotations

import json

_RECORDED: list[tuple[object, dict, object]] = []


def record_serializations(monkeypatch) -> None:
    """Keep each serialized reply beside the packet and view it rendered."""
    from daecore.server.packets import PendingToolResult

    serialize = PendingToolResult.serialize

    def recording(self, started):
        result = serialize(self, started)
        _RECORDED.append((result, self.packet, self.view))
        return result

    _RECORDED.clear()
    monkeypatch.setattr(PendingToolResult, 'serialize', recording)


def serialized(result) -> tuple[dict, object]:
    """The validated internal packet ``result`` rendered, and its view."""
    for reply, packet, view in reversed(_RECORDED):
        if reply is result:
            return packet, view
    raise AssertionError('no internal packet was recorded for this reply')


def internal_packet(result) -> dict:
    """The validated internal packet that ``result`` rendered."""
    return serialized(result)[0]


def shown_packet(result) -> dict:
    """The validated internal packet with its references in the short form
    replies show, for tests that pin what a producer built."""
    from daecore.server.packets import shortened_references

    return shortened_references(internal_packet(result))


def rendered(result) -> dict:
    """The JSON body an agent receives."""
    return json.loads(result.content[0].text)


def run_tool_inline(_name, _ctx, fn, *, finalize=None, **_gates):
    """Stands in for ``tool_calls.runtime.run_mcp_tool`` without its worker, deadline or gates:
    the body, then the reply the guard prepares from it, as the timed worker would."""
    result = fn()
    return result if finalize is None else finalize(result)


__all__ = ['internal_packet', 'record_serializations', 'rendered', 'run_tool_inline', 'serialized', 'shown_packet']
