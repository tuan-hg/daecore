"""Exact eligible populations, bounded chronological pages and complete statistics."""
from __future__ import annotations

import time
from collections.abc import Callable

from daecore.request_deadline import read_budget
from daecore.time_utils import UTC_CALENDAR, Calendar

from . import _exact_paging, _exact_snapshot, _exact_statistics
from ._exact_request import GROUP_DIMENSIONS, Request, compile_request
from ._exact_statistics import DEFAULT_STATS_LIMITS
from ._exact_types import (
    DEFAULT_PAGE_LIMITS,
    CompleteStatsRead,
    Creator,
    ExactMatch,
    ExactPage,
    ExactPrefix,
    IncompleteStatsRead,
    Omission,
    PageLimits,
    Position,
    RecordFacts,
    ScanWork,
    StatsLimits,
    continuation_for,
)


def read_exact_page(request: Request, *, searcher, memory_database, selection, policy_snapshot,
                    cursor: str | None = None, limits: PageLimits = DEFAULT_PAGE_LIMITS,
                    calendar: Calendar = UTC_CALENDAR) -> ExactPage:
    """One detached page at the common confirmed frontier of all active lanes."""
    with read_budget():
        return _exact_paging.read_exact_page(
            request, sources=_exact_snapshot.Sources(searcher, memory_database, selection, policy_snapshot),
            cursor=cursor, limits=limits, calendar=calendar,
        )


def fetch_stats(request: Request, *, searcher, memory_database, selection, policy_snapshot,
                cursor: str | None = None,
                limits: StatsLimits = DEFAULT_STATS_LIMITS,
                clock: Callable[[], float] = time.monotonic) -> CompleteStatsRead | IncompleteStatsRead:
    """Exact counts over the eligible population, plus its groups and reports."""
    with read_budget(clock=clock) as budget:
        return _exact_statistics.fetch_stats(
            request, sources=_exact_snapshot.Sources(searcher, memory_database, selection, policy_snapshot),
            cursor=cursor, limits=limits, clock=budget.clock,
        )


__all__ = [
    'Request', 'PageLimits', 'Position', 'Omission', 'ScanWork', 'Creator', 'RecordFacts',
    'ExactMatch', 'ExactPrefix', 'ExactPage', 'StatsLimits', 'CompleteStatsRead', 'IncompleteStatsRead',
    'compile_request', 'continuation_for', 'DEFAULT_PAGE_LIMITS', 'GROUP_DIMENSIONS',
    'DEFAULT_STATS_LIMITS', 'read_exact_page', 'fetch_stats',
]
