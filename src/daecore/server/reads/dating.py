"""How a dated record reads and sorts in the exact-search lanes.

A source passage's position comes from its own date, else its document's
date, else the instant the index first saw its current revision. Only the
first two are dates in the reader's sense: a passage known only by its first
indexing sorts after every dated record and falls outside date-bounded
filters. Each item names where its date came from.
"""
from __future__ import annotations

import functools
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import date

from daecore.retrieval.corpus_date import DATED_IN_DOCUMENT, LAST_COMMITTED
from daecore.storage.index.schema import CORPUS_DATE_BASIS_KEY
from daecore.time_utils import UTC_CALENDAR, Calendar

FIRST_INDEXED = 'first_indexed'
UNKNOWN = 'unknown'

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


def passage_basis(timeline_basis: str, stored_basis: object) -> str:
    """The label for a passage's date, from the column that dated it.

    A document date stamped before its basis was recorded reads `unknown`
    until the passage is indexed again; it still sorts and filters as a date.
    """
    if timeline_basis == 'date':
        return DATED_IN_DOCUMENT
    if timeline_basis == 'corpus_date':
        return stored_basis if stored_basis in (DATED_IN_DOCUMENT, LAST_COMMITTED) else UNKNOWN
    return FIRST_INDEXED


def dated_sql(alias: str) -> str:
    """Whether a passage has a date of its own or of its document."""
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


# Kept for the process: a calendar's placements never change, and each page sorts every day-only row.
@functools.lru_cache(maxsize=65_536)
def _placed(calendar: Calendar, stored: str) -> str:
    return calendar.place(date.fromisoformat(stored[:10]))


__all__ = ['FIRST_INDEXED', 'STORED_BASIS_SQL', 'UNDATED_NEWEST_FIRST', 'UNDATED_OLDEST_FIRST',
           'UNDATED_POSITIONS', 'UNKNOWN', 'dated_sql', 'day_placement', 'passage_basis', 'sort_key_sql']
