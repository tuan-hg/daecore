"""The review queues ``health`` can add: citations to recheck and code references gone missing."""
from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass

from daecore import exception_text, read_posture
from daecore.server.health_report.report import Report, nonzero
from daecore.server.lifecycle import get_context
from daecore.server.notices import tool_notice
from daecore.server.reads.pagination import PageError, encode_cursor

logger = logging.getLogger(__name__)
# Memories each review queue shows; the reply's `next` lists the whole queue.
QUEUE_SHOWN = 5
_UNREAD = {'citations': 'citation_queue_unavailable', 'code_references': 'code_reference_queue_unavailable'}


@dataclass(frozen=True, slots=True)
class QueuePage:
    """Which queue rows to read: the first page of each requested block, or one page of a whole listing."""

    listing: bool = False
    token: dict | None = None

    @property
    def offset(self) -> int:
        return self.token['after'] if self.token else 0


def read_queues(report: Report, blocks: frozenset[str], page: QueuePage, *, unreadable: str | None) -> None:
    """The requested review queues and the operator's names figures; one that cannot be read is named,
    with ``unreadable`` as the reason when none can be."""
    for block in _UNREAD:
        if block in blocks:
            _attempt(report, block, unreadable, lambda block=block: _read_queue(report, block, page))
    # With its queue, the code reference block already holds the operator's figures.
    if 'telemetry' in blocks and 'code_references' not in blocks:
        _attempt(report, 'code_references', unreadable, lambda: _read_names(report))


def _attempt(report: Report, block: str, unreadable: str | None, read: Callable[[], None]) -> None:
    """Read one block, or name once why it could not be read; a page error is the request's and reaches it."""
    from daecore.request_deadline import ReadBudgetExceeded

    reason = unreadable
    if reason is None:
        try:
            read()
            return
        except PageError:
            raise
        except (ReadBudgetExceeded, Exception) as exc:  # noqa: BLE001 - one queue never hides the rest of health
            if not read_posture.active():
                logger.warning('the %s queue could not be read', block, exc_info=True)
            reason = exception_text.reason(exc)
    if not any(notice['code'] == _UNREAD[block] for notice in report.notices):
        report.notices.append(tool_notice(_UNREAD[block], reason=reason))


def _read_queue(report: Report, block: str, asked: QueuePage) -> None:
    context = get_context()
    with context.inspection_store() as store:
        options = {'config': context.config(), 'offset': asked.offset, 'limit': QUEUE_SHOWN}
        page, shown = (_citations(store, report.index_path, options) if block == 'citations'
                       else _code_references(store, options))
    report.packet[block] = shown
    if asked.token and asked.token['state'] != page.state:
        raise PageError('cursor_stale', 'the review queue changed; restart without a cursor')
    after = asked.offset + len(page.rows) if asked.listing else 0
    if after < page.total:
        cursor = encode_cursor(block, page.state, after, kind='health_queue')
        if asked.listing:
            report.packet['cursor'] = cursor
        report.packet.setdefault('next', []).append({
            'tool': 'health', 'arguments': {'queue': block, 'cursor': cursor},
            'reason': 'Continue this review queue.' if asked.listing else 'List this whole review queue.'})


def _citations(store, index_path, options: dict):
    from daecore.memory.review_queues import citation_queue

    page = citation_queue(store, index_path, **options)
    block = {'needs_rechecking': page.counts['needs_rechecking'],
             **nonzero(page.counts, ('gone', 'changed', 'moved', 'unresolved', 'pending'))}
    if page.rows:
        block['recheck'] = [{**row['repair'], **{key: value for key, value in row.items()
                                                if key not in ('id', 'repair', 'content')}} for row in page.rows]
    if more := page.total - options['offset'] - len(page.rows):
        block['recheck_more'] = more
    return page, block


def _code_references(store, options: dict):
    from daecore.memory.review_queues import code_reference_queue

    page = code_reference_queue(store, **options)
    counts = page.counts
    if counts['flagged_memories'] is None:
        raise ValueError('the project registry could not be read')
    block = {'flagged_memories': counts['flagged_memories'],
             **nonzero(counts, ('recently_missing', 'awaiting_check', 'inconclusive')),
             **({} if counts['complete'] else {'complete': False}),
             **({'published_at': counts['published_at']} if 'published_at' in counts else {})}
    if page.rows:
        block['review'] = page.rows
    return page, block


def _read_names(report: Report) -> None:
    """References awaiting a check, and references the last check of some project was inconclusive for,
    from a pass over every memory; the block is left out when there are none."""
    from daecore.memory.code_references.support import read_names_upkeep
    from daecore.time_utils import calendar, shown_epoch

    context = get_context()
    with context.inspection_store() as store:
        if store is None:
            return
        totals = read_names_upkeep(store, config=context.config())
    shown = nonzero(totals, ('awaiting_check', 'inconclusive'))
    if not shown:
        return
    if totals['published_at'] is not None:
        shown['published_at'] = shown_epoch(totals['published_at'], calendar())
    report.packet['code_references'] = shown


__all__ = ['QUEUE_SHOWN', 'QueuePage', 'read_queues']
