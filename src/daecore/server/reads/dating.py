"""How a dated record reads and sorts in the exact-search lanes.

A source passage's position comes from its document's date, else the
instant the index first saw its current revision. Only the first is a date
in the reader's sense: a passage known only by its first
indexing sorts after every dated record and falls outside date-bounded
filters. Each item names where its date came from.
"""
from __future__ import annotations

import functools
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from datetime import date, timedelta

from daecore.evidence_dates import CORPUS_DATE_BASIS_KEY
from daecore.memory.filtering import recorded_windows
from daecore.read_vocabulary import DATE_GROUPS
from daecore.time_utils import UTC_CALENDAR, Calendar, parse_time

# The sort position of an undated passage: below every date when the newest
# come first, above every date when the oldest do. A continuation can stop on
# one, so cursors carry them as positions.
UNDATED_NEWEST_FIRST = ''
UNDATED_OLDEST_FIRST = '~'
UNDATED_POSITIONS = frozenset({UNDATED_NEWEST_FIRST, UNDATED_OLDEST_FIRST})

# The stored basis of a document's date, over the passage table alias given.
STORED_BASIS_SQL = "json_extract({alias}.metadata, '$." + CORPUS_DATE_BASIS_KEY + "')"

# The function a read registers so a date known only to the day sorts at its local midnight.
_LOCAL_MIDNIGHT = 'daecore_local_midnight'
# The function a count registers to read the local day a stored position falls on.
_LOCAL_DAY = 'daecore_local_day'
# The groupings that read a record's date.
DATE_DIMENSIONS = frozenset({*DATE_GROUPS, 'recorded_within'})


def dated_sql(alias: str) -> str:
    """Whether a passage has its document's date."""
    return f"{alias}.timeline_basis <> 'updated_at'"


def sort_key_sql(alias: str, *, descending: bool, calendar: Calendar = UTC_CALENDAR) -> str:
    """A passage's sort position: its date, or a value that places an undated
    passage after every dated record in the requested direction.

    A date known only to the day is stored at its UTC midnight and sorts where
    ``calendar`` places it, through the function :func:`day_placement`
    registers for the statement.
    """
    undated = UNDATED_NEWEST_FIRST if descending else UNDATED_OLDEST_FIRST
    dated = f'{alias}.timeline_at'
    if calendar is not UTC_CALENDAR:
        dated = f"CASE WHEN {alias}.timeline_precision = 'day' THEN {_LOCAL_MIDNIGHT}({dated}) ELSE {dated} END"
    return f"CASE WHEN {dated_sql(alias)} THEN {dated} ELSE '{undated}' END"


@contextmanager
def day_placement(conn, calendar: Calendar) -> Iterator[None]:
    """Let ``conn`` run :func:`sort_key_sql` for ``calendar`` within the block."""
    if calendar is UTC_CALENDAR:
        yield
        return
    conn.create_function(_LOCAL_MIDNIGHT, 1, functools.partial(_placed, calendar), deterministic=True)
    try:
        yield
    finally:
        conn.create_function(_LOCAL_MIDNIGHT, 1, None)


class DateBuckets:
    """Where a record's date falls for one read: its local day, and that day's week, month, year and rolling windows.

    A date known only to the day is that day; an instant is the day its
    calendar shows. One rule serves every kind of record, so a bucket and the
    date range that lists it agree.
    """

    def __init__(self, calendar: Calendar, today: date):
        self.calendar = calendar
        self.windows = recorded_windows(today)

    def day(self, at: str, precision: str) -> date:
        """The local day of a dated record's timeline position."""
        if precision == 'day':
            return date.fromisoformat(at[:10])
        return self.calendar.wall(parse_time(at)).date()

    def keys(self, dimension: str, day: date | None) -> list[str | None]:
        """The buckets of ``dimension`` holding ``day``; an undated record is in the null bucket of a
        calendar split and in no rolling window."""
        if dimension == 'recorded_within':
            return [] if day is None else [name for name, (first, last) in self.windows.items() if first <= day <= last]
        if day is None:
            return [None]
        if dimension == 'week':
            return [(day - timedelta(days=day.weekday())).isoformat()]
        return [f'{day.year:04d}-{day.month:02d}' if dimension == 'month' else f'{day.year:04d}']

    def sql(self, alias: str) -> str:
        """The local day of a passage or document under ``alias`` as text, null when it is undated.

        It runs inside :meth:`reading`, which supplies the function it calls.
        """
        day = (f'substr({alias}.timeline_at, 1, 10)' if self.calendar is UTC_CALENDAR
               else f'{_LOCAL_DAY}({alias}.timeline_at, {alias}.timeline_precision)')
        return f'CASE WHEN {dated_sql(alias)} THEN {day} END'

    @contextmanager
    def reading(self, conn) -> Iterator[None]:
        """Let ``conn`` run :meth:`sql` within the block."""
        conn.create_function(_LOCAL_DAY, 2, lambda at, precision: self.day(at, precision).isoformat(),
                             deterministic=True)
        try:
            yield
        finally:
            conn.create_function(_LOCAL_DAY, 2, None)

    def placed(self, dimension: str) -> Callable[[str | None], list[str | None]]:
        """The buckets of ``dimension`` for a value of :meth:`sql`, worked out once for each day."""
        return functools.cache(lambda day: self.keys(dimension, None if day is None else date.fromisoformat(day)))


# Kept for the process: a calendar's placements never change, and each page sorts every day-only row.
@functools.lru_cache(maxsize=65_536)
def _placed(calendar: Calendar, stored: str) -> str:
    return calendar.place(date.fromisoformat(stored[:10]))


__all__ = ['DATE_DIMENSIONS', 'STORED_BASIS_SQL', 'UNDATED_NEWEST_FIRST', 'UNDATED_OLDEST_FIRST',
           'UNDATED_POSITIONS', 'DateBuckets', 'dated_sql', 'day_placement', 'sort_key_sql']
