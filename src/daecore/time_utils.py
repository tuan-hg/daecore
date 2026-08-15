"""Canonical wall-clock helpers — tz-aware UTC now, ISO-8601 ``Z`` formatting.

Root leaf: imports stdlib only, so any package (assurance, salience, storage,
server, memory) can take or render a timestamp without acquiring a
memory-schema dependency.
"""
from __future__ import annotations

from datetime import UTC, datetime


def utc_now() -> datetime:
    return datetime.now(UTC)


def format_time(value: datetime) -> str:
    return value.astimezone(UTC).isoformat().replace('+00:00', 'Z')


def parse_time(value: object) -> datetime | None:
    """Parse a timezone-qualified ISO-8601 value and normalize it to UTC."""
    if not isinstance(value, str) or not value:
        return None
    normalized = value[:-1] + '+00:00' if value.endswith(('Z', 'z')) else value
    try:
        parsed = datetime.fromisoformat(normalized)
    except ValueError:
        return None
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        return None
    return parsed.astimezone(UTC)
