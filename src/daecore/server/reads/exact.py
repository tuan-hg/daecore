"""Exact eligible populations, bounded chronological pages and complete statistics."""
from __future__ import annotations

import time
from collections.abc import Callable

from daecore.memory.filtering import Filters
from daecore.request_deadline import read_budget
from daecore.time_utils import UTC_CALENDAR, Calendar

from . import _exact_paging, _exact_snapshot, _exact_statistics
from ._exact_statistics import DEFAULT_STATS_LIMITS
from ._exact_types import (
    DEFAULT_PAGE_LIMITS,
    GROUP_DIMENSIONS,
    GROUP_DIMENSIONS_MAX,
    ORDERS,
    CompleteStatsRead,
    Creator,
    ExactMatch,
    ExactPage,
    ExactPrefix,
    ExactRequest,
    IncompleteStatsRead,
    Omission,
    PageLimits,
    Position,
    RecordFacts,
    ScanWork,
    StatsLimits,
    compile_group_by,
    continuation_for,
)


def read_exact_page(request: ExactRequest, *, searcher, memory_database, selection, policy_snapshot,
                    cursor: str | None = None, limits: PageLimits = DEFAULT_PAGE_LIMITS,
                    count_totals: bool = False, calendar: Calendar = UTC_CALENDAR) -> ExactPage:
    """One detached page at the common confirmed frontier of all active lanes."""
    with read_budget():
        return _exact_paging.read_exact_page(
            request, sources=_exact_snapshot.Sources(searcher, memory_database, selection, policy_snapshot),
            cursor=cursor, limits=limits, count_totals=count_totals, calendar=calendar,
        )


def fetch_stats(filters: Filters, *, searcher, memory_database, selection, policy_snapshot,
                group_by: tuple[str, ...] | None = (), include: frozenset[str] = frozenset(),
                cursor: str | None = None,
                limits: StatsLimits = DEFAULT_STATS_LIMITS,
                clock: Callable[[], float] = time.monotonic) -> CompleteStatsRead | IncompleteStatsRead:
    """Exact counts over the eligible population, plus optional breakdowns."""
    with read_budget(clock=clock) as budget:
        return _exact_statistics.fetch_stats(
            filters, sources=_exact_snapshot.Sources(searcher, memory_database, selection, policy_snapshot),
            group_by=group_by, include=include, cursor=cursor, limits=limits, clock=budget.clock,
        )


__all__ = [
    'ExactRequest', 'PageLimits', 'Position', 'Omission', 'ScanWork', 'Creator', 'RecordFacts',
    'ExactMatch', 'ExactPrefix', 'ExactPage', 'StatsLimits', 'CompleteStatsRead', 'IncompleteStatsRead',
    'compile_group_by', 'continuation_for', 'DEFAULT_PAGE_LIMITS', 'GROUP_DIMENSIONS',
    'GROUP_DIMENSIONS_MAX', 'ORDERS', 'DEFAULT_STATS_LIMITS', 'read_exact_page', 'fetch_stats',
]
