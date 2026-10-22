"""Canonical wall-clock helpers — tz-aware UTC now, ISO-8601 ``Z`` formatting.

Root leaf: any package (assurance, storage, server, memory) can take or render
a timestamp without acquiring a memory-schema dependency. Parsing lives in
:mod:`daecore.relay_support.protocol`, which validates the same timestamps in
control-plane records without importing this package.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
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


def civil_date(value: str | None) -> date | None:
    """A ``YYYY-MM-DD`` filter date, checked without choosing a calendar."""
    if value is None:
        return None
    if not isinstance(value, str) or re.fullmatch(r'\d{4}-\d{2}-\d{2}', value) is None:
        raise ValueError('date bounds must use YYYY-MM-DD')
    try:
        return date.fromisoformat(value)
    except ValueError as exc:
        raise ValueError('date bounds must be valid calendar dates') from exc


def _range_sql(expression: str, low: str | None, high: str | None, parameters: list[str]) -> str:
    clauses = []
    for operator, bound in (('>=', low), ('<=', high)):
        if bound is not None:
            clauses.append(f'{expression} {operator} ?')
            parameters.append(bound)
    return f"({' AND '.join(clauses)})" if clauses else '1'


@dataclass(frozen=True)
class DateSelection:
    """The instants a range of civil dates selects in one calendar.

    ``days`` are the requested dates and ``spans`` inclusive sortable UTC
    ranges, either end open where no date bounds it. The UTC calendar yields
    one span; a calendar whose dates repeat or vanish may yield several, or
    none, which selects no instant and differs from an absent bound.
    """

    days: tuple[date | None, date | None]
    spans: tuple[tuple[str | None, str | None], ...]

    @property
    def hull(self) -> tuple[str | None, str | None] | None:
        """One range covering every span, for an index to seek; None when no instant is selected."""
        if not self.spans:
            return None
        lows, highs = [low for low, _ in self.spans], [high for _, high in self.spans]
        return None if None in lows else min(lows), None if None in highs else max(highs)

    def contains(self, position: str) -> bool:
        """Whether a sortable UTC position falls within a span."""
        return any((low is None or low <= position) and (high is None or position <= high)
                   for low, high in self.spans)

    def sql(self, expression: str) -> tuple[str, list[str]]:
        """SQL testing that sortable ``expression`` falls within a span, with its parameters.

        Several spans sit inside their hull, so an index on ``expression``
        still seeks one range rather than one per span.
        """
        parameters: list[str] = []
        if not self.spans:
            return '0', parameters
        if len(self.spans) == 1:
            return _range_sql(expression, *self.spans[0], parameters), parameters
        hull = _range_sql(expression, *self.hull, parameters)
        spans = ' OR '.join(_range_sql(expression, low, high, parameters) for low, high in self.spans)
        return f'({hull} AND ({spans}))', parameters


class Calendar:
    """How a reply shows instants and which instants a date filter selects.

    Stored times stay canonical UTC. An agent's request takes one calendar
    from :func:`calendar` and hands it to everything it formats or selects;
    a caller that passes none gets :data:`UTC_CALENDAR`.
    """

    def show(self, instant: datetime, *, exact: bool = False) -> str:
        """An instant as a reply shows it: to the second, or ``exact`` at its stored precision."""
        return format_time(instant) if exact else format_seconds(instant)

    def select(self, first: date | None, last: date | None) -> DateSelection:
        """The instants dated ``first`` through ``last``: here one span of whole UTC days."""
        lower = None if first is None else sortable_time(datetime.combine(first, time.min, UTC).isoformat())
        upper = None if last is None else sortable_time(datetime.combine(last, time.max, UTC).isoformat())
        return DateSelection((first, last), ((lower, upper),))


# Times and days as stored, for every caller that is not an agent's request.
UTC_CALENDAR = Calendar()


def calendar() -> Calendar:
    """The calendar an agent's request shows times and selects days in; tests replace it here."""
    return UTC_CALENDAR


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


__all__ = ['Calendar', 'DateSelection', 'UTC_CALENDAR', 'calendar', 'civil_date', 'format_seconds', 'format_time',
           'leading_instant', 'parse_time', 'sortable_time', 'utc_instant', 'utc_now']
