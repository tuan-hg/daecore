"""Canonical wall-clock helpers — tz-aware UTC now, ISO-8601 ``Z`` formatting.

Root leaf: any package (assurance, storage, server, memory) can take or render
a timestamp without acquiring a memory-schema dependency. Parsing lives in
:mod:`daecore.relay`, which validates the same timestamps in control-plane
records without importing this package.
"""
from __future__ import annotations

from datetime import UTC, datetime

from daecore.relay import parse_time


def utc_now() -> datetime:
    return datetime.now(UTC)


def format_time(value: datetime) -> str:
    return value.astimezone(UTC).isoformat().replace('+00:00', 'Z')


def sortable_time(value: str | None) -> str | None:
    """Normalize optional stored dates to UTC for exact chronological ordering.

    Fixed fractional precision makes string ordering agree with time ordering.
    Undated or malformed evidence has no temporal position.
    """
    if not value:
        return None
    try:
        parsed = datetime.fromisoformat(value.replace('Z', '+00:00'))
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=UTC)
        return parsed.astimezone(UTC).isoformat(timespec='microseconds').replace('+00:00', 'Z')
    except (ValueError, OverflowError):
        return None


__all__ = ['format_time', 'parse_time', 'sortable_time', 'utc_now']
