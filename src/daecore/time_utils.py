"""Canonical wall-clock helpers — tz-aware UTC now, ISO-8601 ``Z`` formatting.

Root leaf: any package (assurance, storage, server, memory) can take or render
a timestamp without acquiring a memory-schema dependency. Parsing lives in
:mod:`daecore.relay_support.protocol`, which validates the same timestamps in
control-plane records without importing this package.
"""
from __future__ import annotations

import re
from datetime import UTC, date, datetime, time

from daecore.relay_support.protocol import parse_time

# An ISO 8601 date and time that names its offset, at the start of a value.
_LEADING_TIMESTAMP = re.compile(
    r'\d{4}-\d{2}-\d{2}[Tt ]\d{2}:\d{2}(?::\d{2}(?:\.\d+)?)? ?'
    r'(?:[Zz]|[+-]\d{2}(?::?\d{2})?)(?![\w:.+-])'
)


def utc_now() -> datetime:
    return datetime.now(UTC)


def format_time(value: datetime) -> str:
    return value.astimezone(UTC).isoformat().replace('+00:00', 'Z')


def format_seconds(value: datetime) -> str:
    """A UTC time cut to whole seconds, as compact replies show it."""
    return format_time(value.replace(microsecond=0))


def utc_date_bound(value: str | None, *, upper: bool = False) -> str | None:
    """An inclusive UTC day boundary shared by filters and chronological reads."""
    if value is None:
        return None
    if not isinstance(value, str) or re.fullmatch(r'\d{4}-\d{2}-\d{2}', value) is None:
        raise ValueError('date bounds must use YYYY-MM-DD')
    try:
        parsed = date.fromisoformat(value)
    except ValueError as exc:
        raise ValueError('date bounds must be valid calendar dates') from exc
    return sortable_time(datetime.combine(parsed, time.max if upper else time.min, UTC).isoformat())


def utc_instant(value: str | None) -> str | None:
    """A written time that names its offset, as a UTC ISO-8601 instant.

    A source's timestamp is converted here before any day is taken from it.
    A time without an offset cannot be placed on the UTC axis, and one whose
    conversion leaves the representable years is not an instant either.
    Keep fractional seconds at the parser's microsecond resolution.
    """
    if not isinstance(value, str):
        return None
    try:
        parsed = parse_time(value.strip())
    except OverflowError:
        return None
    if parsed is None:
        return None
    return format_time(parsed)


def leading_instant(value: str | None) -> str | None:
    """The UTC instant of the offset-naming timestamp a written value starts with.

    Whatever follows the timestamp -- a comment, a word -- is ignored, so a
    written time reaches UTC before any day is taken from the value.
    """
    if not isinstance(value, str):
        return None
    value = value.strip()
    instant = utc_instant(value)
    if instant is not None:
        return instant
    stamp = _LEADING_TIMESTAMP.match(value)
    return utc_instant(stamp.group(0)) if stamp is not None else None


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


__all__ = ['format_seconds', 'format_time', 'leading_instant', 'parse_time', 'sortable_time', 'utc_date_bound',
           'utc_instant', 'utc_now']
