"""Exact eligible populations, bounded chronological pages and complete statistics."""
from __future__ import annotations

import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager

from daecore.request_deadline import read_budget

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
    LinkPage,
    Omission,
    PageLimits,
    Position,
    RecordFacts,
    ScanWork,
    StatsLimits,
    continuation_for,
)
from .pagination import PageError


@contextmanager
def _stale_only_if_sent(cursor: str | None) -> Iterator[None]:
    """Call a cursor stale only when one was sent. A change under any other read is a conflict its caller can retry."""
    try:
        yield
    except PageError as exc:
        if cursor is not None or exc.code != 'cursor_stale':
            raise
        raise PageError('retrieval_changed', 'data or access changed during the read; retry') from exc


def read_exact_page(request: Request, *, searcher, memory_database, selection, policy_snapshot, on_projects=None,
                    cursor: str | None = None, limits: PageLimits = DEFAULT_PAGE_LIMITS) -> ExactPage | LinkPage:
    """One detached page at the common confirmed frontier of all active lanes; of links when asked."""
    with read_budget(), _stale_only_if_sent(cursor):
        return _exact_paging.read_exact_page(
            request, sources=_exact_snapshot.Sources(searcher, memory_database, selection, policy_snapshot, on_projects),
            cursor=cursor, limits=limits,
        )


def fetch_stats(request: Request, *, searcher, memory_database, selection, policy_snapshot, on_projects=None,
                cursor: str | None = None,
                limits: StatsLimits = DEFAULT_STATS_LIMITS,
                clock: Callable[[], float] = time.monotonic) -> CompleteStatsRead | IncompleteStatsRead:
    """Exact counts over the eligible population, plus its groups and reports."""
    with read_budget(clock=clock) as budget, _stale_only_if_sent(cursor):
        return _exact_statistics.fetch_stats(
            request, sources=_exact_snapshot.Sources(searcher, memory_database, selection, policy_snapshot, on_projects),
            cursor=cursor, limits=limits, clock=budget.clock,
        )


__all__ = [
    'Request', 'PageLimits', 'Position', 'Omission', 'ScanWork', 'Creator', 'RecordFacts',
    'ExactMatch', 'ExactPrefix', 'ExactPage', 'LinkPage', 'StatsLimits', 'CompleteStatsRead', 'IncompleteStatsRead',
    'compile_request', 'continuation_for', 'DEFAULT_PAGE_LIMITS', 'GROUP_DIMENSIONS',
    'DEFAULT_STATS_LIMITS', 'read_exact_page', 'fetch_stats',
]
