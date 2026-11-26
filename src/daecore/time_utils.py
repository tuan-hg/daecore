"""Canonical wall-clock helpers — tz-aware UTC now, ISO-8601 ``Z`` formatting —
and the calendars that show instants and select dates.

Root leaf: any package (assurance, storage, server, memory) can take or render
a timestamp without acquiring a memory-schema dependency. Parsing lives in
:mod:`daecore.relay_support.protocol`, which validates the same timestamps in
control-plane records without importing this package.
"""
from __future__ import annotations

import copy
import re
import threading
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import UTC, date, datetime, time, timedelta, timezone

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


# The dates a filter accepts, on every system: the widest range whose local days Windows, converting from
# 1601, can bound exactly, as a day's bounds need the day either side.
FIRST_FILTER_DATE, LAST_FILTER_DATE = date(1601, 1, 3), date(9999, 12, 28)


def civil_date(value: str | None) -> date | None:
    """A ``YYYY-MM-DD`` filter date, checked without choosing a calendar."""
    if value is None:
        return None
    if not isinstance(value, str) or re.fullmatch(r'\d{4}-\d{2}-\d{2}', value) is None:
        raise ValueError('date bounds must use YYYY-MM-DD')
    try:
        day = date.fromisoformat(value)
    except ValueError as exc:
        raise ValueError('date bounds must be valid calendar dates') from exc
    if not FIRST_FILTER_DATE <= day <= LAST_FILTER_DATE:
        raise ValueError(f'date bounds must be from {FIRST_FILTER_DATE} through {LAST_FILTER_DATE}')
    return day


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

    def show(self, instant: datetime) -> str:
        """An instant as a reply shows it, to the second."""
        return format_seconds(instant)

    def wall(self, instant: datetime) -> datetime:
        """An instant at its wall-clock time, with the offset then in force: here UTC."""
        return instant.astimezone(UTC)

    def select(self, first: date | None, last: date | None) -> DateSelection:
        """The instants dated ``first`` through ``last``: here one span of whole UTC days."""
        lower = None if first is None else sortable_time(datetime.combine(first, time.min, UTC).isoformat())
        upper = None if last is None else sortable_time(datetime.combine(last, time.max, UTC).isoformat())
        return DateSelection((first, last), ((lower, upper),))

    def place(self, day: date) -> str:
        """Where a record dated only ``day`` sorts among instants: here its UTC midnight."""
        return datetime.combine(day, time.min, UTC).isoformat(timespec='microseconds').replace('+00:00', 'Z')


# Times and days as stored, for every caller that is not an agent's request.
UTC_CALENDAR = Calendar()

# A local calendar computes in whole microseconds since 1970: exact, and free of
# the year limits of a date one day past the last.
_EPOCH = datetime(1970, 1, 1, tzinfo=UTC)
_EPOCH_DAY = _EPOCH.toordinal()
_MICROSECOND = timedelta(microseconds=1)
_DAY = 86_400_000_000
# The instants a sortable time can name, years 1 through 9999.
_FIRST = (datetime.min.replace(tzinfo=UTC) - _EPOCH) // _MICROSECOND
_LAST = (datetime.max.replace(tzinfo=UTC) - _EPOCH) // _MICROSECOND
# How far apart a local calendar reads a zone's offset around a midnight.
_SAMPLE = 3_600_000_000
# Midnights a local calendar keeps, well above an index's distinct day-only dates.
_KEPT_MIDNIGHTS = 50_000

# Half-open ranges [low, high) of microseconds, sorted and disjoint; None is unbounded.
_Ranges = list[tuple[int | None, int | None]]


def _sortable_at(micros: int) -> str:
    return (_EPOCH + timedelta(microseconds=micros)).isoformat(timespec='microseconds').replace('+00:00', 'Z')


def _intersect(left: _Ranges, right: _Ranges) -> _Ranges:
    out: _Ranges = []
    i = j = 0
    while i < len(left) and j < len(right):
        (left_low, left_high), (right_low, right_high) = left[i], right[j]
        low = right_low if left_low is None else left_low if right_low is None else max(left_low, right_low)
        high = right_high if left_high is None else left_high if right_high is None else min(left_high, right_high)
        if low is None or high is None or low < high:
            out.append((low, high))
        if left_high is None or (right_high is not None and right_high < left_high):
            j += 1
        else:
            i += 1
    return out


def _complement(ranges: _Ranges) -> _Ranges:
    out: _Ranges = []
    low = None
    for start, end in ranges:
        if start is not None:
            out.append((low, start))
        if end is None:
            return out
        low = end
    out.append((low, None))
    return out


class LocalCalendar(Calendar):
    """A zone's calendar: local wall times, and the instants whose local date falls in a range.

    ``zone`` gives local time minus UTC at a UTC instant from ``zone.first``
    through ``zone.last``, as :class:`daecore.local_zone.Zone` does. A date's
    bounds come from the zone's offsets within a day either side of its
    midnight, read hourly and bisected to the microsecond at each change, so
    they are exact while consecutive offset changes are more than an hour
    apart; real zones keep an offset for days. A midnight whose surrounding
    day the zone cannot convert falls at its UTC midnight. The zone is fixed
    for the calendar's life, so each midnight is computed once.
    """

    def __init__(self, zone) -> None:
        self._zone = zone
        self._first = (zone.first - _EPOCH) // _MICROSECOND
        self._last = (zone.last - _EPOCH) // _MICROSECOND
        self._midnights: dict[int, tuple[tuple[int, int | None], ...]] = {}

    def show(self, instant: datetime) -> str:
        """An instant as a reply shows it: local wall time to the second, with the offset then in force.

        An instant the zone cannot convert shows in UTC.
        """
        utc = instant.astimezone(UTC)
        local = self._local(utc)
        return format_seconds(utc) if local is None else local.replace(microsecond=0).isoformat()

    def wall(self, instant: datetime) -> datetime:
        """An instant at its local wall-clock time, with the offset then in force; in UTC where the
        zone cannot convert it."""
        utc = instant.astimezone(UTC)
        return self._local(utc) or utc

    def _local(self, utc: datetime) -> datetime | None:
        micros = (utc - _EPOCH) // _MICROSECOND
        if not self._first <= micros <= self._last:
            return None
        # The offset at the exact instant, which an offset changing within a second needs to show
        # the date a filter selects by.
        offset = timedelta(microseconds=self._offset(micros))
        return (utc + offset).replace(tzinfo=timezone(offset))

    def select(self, first: date | None, last: date | None) -> DateSelection:
        """The instants whose local date is ``first`` through ``last``.

        A repeated midnight counts from its first occurrence and a missing one
        from the first instant that exists; a day that returns to the one
        before for a while yields several spans, and a day the zone skipped none.
        """
        everything: _Ranges = [(None, None)]
        lower = everything if first is None else [*self._from_midnight(first.toordinal())]
        upper = everything if last is None else _complement([*self._from_midnight(last.toordinal() + 1)])
        spans = []
        for low, high in _intersect(lower, upper):
            if (high is not None and high <= _FIRST) or (low is not None and low > _LAST):
                continue
            spans.append((None if low is None or low <= _FIRST else _sortable_at(low),
                          None if high is None or high > _LAST else _sortable_at(high - 1)))
        return DateSelection((first, last), tuple(spans))

    def place(self, day: date) -> str:
        """Where a record dated only ``day`` sorts: the first instant of that local day, or the
        first instant after it when the zone skipped the day."""
        return _sortable_at(self._from_midnight(day.toordinal())[0][0])

    def _offset(self, micros: int) -> int:
        offset = self._zone.offset(_EPOCH + timedelta(microseconds=micros)) // _MICROSECOND
        if not -_DAY < offset < _DAY:
            raise ValueError(f'the time zone {self._zone.name} gave an offset of a day or more')
        return offset

    def _from_midnight(self, day: int) -> tuple[tuple[int, int | None], ...]:
        """The instants whose local time is at or after the midnight that starts ``day``, a date ordinal."""
        kept = self._midnights.get(day)
        if kept is not None:
            return kept
        midnight = (day - _EPOCH_DAY) * _DAY
        # Every offset is under a day, so before this window the local date is earlier and after it later.
        start, end = midnight - _DAY, midnight + _DAY
        if start < self._first or end > self._last:
            merged = [(midnight, None)]
        else:
            ranges = [(max(low, midnight - offset), high) for low, high, offset in self._runs(start, end)
                      if max(low, midnight - offset) < high]
            merged = []
            for low, high in [*ranges, (end, None)]:
                if merged and merged[-1][1] == low:
                    merged[-1] = (merged[-1][0], high)
                else:
                    merged.append((low, high))
        if len(self._midnights) >= _KEPT_MIDNIGHTS:
            self._midnights.clear()
        kept = self._midnights[day] = tuple(merged)
        return kept

    def _runs(self, start: int, end: int) -> Iterator[tuple[int, int, int]]:
        """``(low, high, offset)``: the constant-offset runs from ``start`` to ``end``."""
        low, offset = start, self._offset(start)
        sample = start
        while sample < end:
            following = min(sample + _SAMPLE, end)
            later = self._offset(following)
            while later != offset:
                before, after = max(sample, low), following
                while after - before > 1:
                    middle = (before + after) // 2
                    if self._offset(middle) == offset:
                        before = middle
                    else:
                        after = middle
                yield low, after, offset
                low, offset = after, self._offset(after)
            sample = following
        yield low, end, offset


_machine_calendar: Calendar | None = None
_machine_calendar_lock = threading.Lock()


def calendar() -> Calendar:
    """The calendar an agent's request shows times and selects days in: this machine's zone, read
    once per process, so a zone change applies from the next start. Tests replace it here."""
    global _machine_calendar
    with _machine_calendar_lock:
        if _machine_calendar is None:
            from daecore.local_zone import machine_zone

            _machine_calendar = LocalCalendar(machine_zone())
        return _machine_calendar


def epoch_instant(value: float | str | None) -> datetime | None:
    """Epoch seconds, stored as a number or its text, as an instant; None when the value is no number or
    names no representable time."""
    try:
        return None if value is None else _EPOCH + timedelta(seconds=float(value))
    except (TypeError, ValueError, OverflowError):
        return None


def shown_epoch(value: float | str | None, calendar: Calendar) -> str | None:
    """Epoch seconds, stored as a number or its text, as ``calendar`` shows the instant; a value that
    is no number, or names no representable time, stays None like an unknown one."""
    instant = epoch_instant(value)
    return None if instant is None else calendar.show(instant)


def shown_times(value, paths, calendar: Calendar):
    """A copy of ``value`` with the times at ``paths`` shown by ``calendar``.

    A path is a tuple of steps whose last one holds a time: a key, ``'[]'`` for every item of a list or
    ``'*'`` for every value of a mapping. Text that names its offset shows as an instant and a number as
    epoch seconds; any other value, and a path that is absent, stays as it was.
    """
    def shown(value):
        if isinstance(value, int | float) and not isinstance(value, bool):
            return shown_epoch(value, calendar)
        if isinstance(value, str) and (instant := parse_time(value)) is not None:
            return calendar.show(instant)
        return value

    def show(node, path):
        key, rest = path[0], path[1:]
        if key == '[]':
            slots = range(len(node)) if isinstance(node, list) else ()
        elif key == '*':
            slots = list(node) if isinstance(node, dict) else ()
        else:
            slots = (key,) if isinstance(node, dict) and key in node else ()
        for slot in slots:
            if rest:
                show(node[slot], rest)
            else:
                node[slot] = shown(node[slot])

    value = copy.deepcopy(value)
    for path in paths:
        show(value, path)
    return value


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


__all__ = ['FIRST_FILTER_DATE', 'LAST_FILTER_DATE', 'Calendar', 'DateSelection', 'LocalCalendar', 'UTC_CALENDAR',
           'calendar', 'civil_date', 'epoch_instant',
           'format_seconds', 'format_time', 'leading_instant', 'parse_time', 'shown_epoch', 'shown_times',
           'sortable_time', 'utc_instant', 'utc_now']
