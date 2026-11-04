"""Shared utility helpers for the Daecore MCP server.

Covers resource serialization and content-free memory health. No dependency on daecore.server.__init__
so these can be imported without triggering a circular import.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field

from daecore import exception_text
from daecore.server.lifecycle import get_context


def _resource_json(payload: dict, *, compact: bool = False, sort_keys: bool = True) -> str:
    if compact:
        return json.dumps(payload, ensure_ascii=False, separators=(",", ":"), sort_keys=sort_keys)
    return json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=sort_keys)


@dataclass(frozen=True, slots=True)
class MemoryHealth:
    """Canonical availability and counts from one database snapshot."""
    posture: str
    counts: dict = field(default_factory=dict)
    error: str | None = None


def _memory_health_block() -> MemoryHealth:
    try:


        with get_context().inspection_store() as store:
            if store is None:
                return MemoryHealth(posture='unavailable', error='Generated memory has not been initialized.')
            return MemoryHealth(posture='ready', counts=store.database.health_counts())
    except Exception as exc:  # noqa: BLE001 - health reports an unavailable store instead of failing
        return MemoryHealth(posture='unavailable', error=exception_text.reason(exc))
