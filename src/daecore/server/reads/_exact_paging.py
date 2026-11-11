"""Bounded exact-read lane scans and common-frontier page assembly."""
from __future__ import annotations

from dataclasses import fields

from daecore.memory.filtering import plain_filter, requires_labels
from daecore.request_deadline import ReadBudgetExceeded, check_read_budget, current_read_budget
from daecore.server.reads.attribution import read_creators
from daecore.server.reads.pagination import PageError, decode_cursor, digest
from daecore.storage.database import sql_read_budget
from daecore.storage.index.text_match import TextMatcher

from . import _exact_statistics as statistics
from ._exact_documents import document_match, document_rows
from ._exact_population import corpus_match, corpus_rows, memory_match, memory_rows
from ._exact_request import Request
from ._exact_snapshot import Needs, Sources, read_instant, read_snapshot
from ._exact_types import (
    DEFAULT_PAGE_LIMITS,
    Continuation,
    ExactMatch,
    ExactPage,
    Omission,
    PageLimits,
    Position,
    ScanWork,
    within,
)


class _MemorySource:
    name = 'memory'

    def __init__(self, snapshot, request, selection, *, now_text, matcher, positions):
        from daecore.memory.policy import record_is_consented
        from daecore.memory.read_facts import MemoryRead
        from daecore.retrieval.name_history import current_name_support
        from daecore.server.reads.links import support_view

        self.snapshot, self.request = snapshot, request
        self.now_text, self.matcher = now_text, matcher
        self.positions = positions
        self.memory_read = MemoryRead(snapshot.reader, citations=support_view(
            snapshot.searcher.conn if snapshot.searcher is not None else None,
            selection.workspace_ids, snapshot.policy),
            names=current_name_support(snapshot.reader, snapshot.searcher.conn if snapshot.searcher is not None else None),
            admit=lambda record: record_is_consented(record, snapshot.policy['consent']))
        self.link_read = snapshot.link_read(request.where, selection)
        self.name_read = snapshot.name_read(request.where)

    def fetch(self, after, size):
        snapshot = self.snapshot
        return memory_rows(
            snapshot.reader, self.request.where, consent=snapshot.policy['consent'],
            now_text=self.now_text, order=self.request.order,
            after=(after.sort_at, after.id) if after else None, limit=size,
            link_read=self.link_read, name_read=self.name_read, contract=snapshot.label_contract,
        ).fetchall()

    def project(self, rows):
        snapshot = self.snapshot
        creators = read_creators(snapshot.reader, [str(row['id']) for row in rows])
        for start in range(0, len(rows), self.positions):
            batch = rows[start:start + self.positions]
            if self.link_read is not None:
                self.link_read.prefetch([str(row['id']) for row in batch])
            for row in batch:
                check_read_budget()
                yield row, memory_match(
                    row, reader=snapshot.reader, creators=creators, contract=snapshot.contract,
                    labels_readable=snapshot.labels_readable, now_text=self.now_text,
                    matcher=self.matcher, query=self.request.where.query, memory_read=self.memory_read,
                    link_read=self.link_read, name_read=self.name_read,
                    lineage=self.request.where.lineage_members,
                )


class _CorpusSource:
    name = 'corpus'

    def __init__(self, snapshot, request, selection, *, matcher, calendar, positions):
        self.snapshot, self.request, self.selection = snapshot, request, selection
        self.matcher, self.calendar, self.positions = matcher, calendar, positions
        query = request.where.query
        self.membership = snapshot.searcher.exact_membership(query) if query else None

    def fetch(self, after, size):
        return corpus_rows(
            self.snapshot.searcher, self.selection, self.request.where, order=self.request.order,
            after=(after.sort_at, after.id) if after else None, limit=size,
            membership=self.membership, calendar=self.calendar, contract=self.snapshot.label_contract,
        )

    def project(self, rows):
        from daecore.storage.index.payloads import hydrate_text_rows

        snapshot = self.snapshot
        # Text is read as rows are consumed, so a scan that stops early reads
        # little past its last position.
        for start in range(0, len(rows), self.positions):
            for row in hydrate_text_rows(snapshot.searcher.conn, rows[start:start + self.positions]):
                check_read_budget()
                yield row, corpus_match(
                    row, contract=snapshot.contract, labels_readable=snapshot.labels_readable,
                    matcher=self.matcher, query=self.request.where.query,
                )


class _DocumentSource:
    name = 'documents'

    def __init__(self, snapshot, request, selection, *, matcher, calendar):
        self.snapshot, self.request, self.selection = snapshot, request, selection
        self.matcher, self.calendar = matcher, calendar

    def fetch(self, after, size):
        return document_rows(
            self.snapshot, self.selection, self.request.where, order=self.request.order,
            after=(after.sort_at, after.id) if after else None, limit=size, calendar=self.calendar,
        )

    def project(self, rows):
        # A file's text is read as its row is consumed, so a scan that stops early reads no further file.
        for row in rows:
            check_read_budget()
            yield row, document_match(self.snapshot.searcher.conn, row, matcher=self.matcher,
                                      query=self.request.where.query, size=self.request.where.size)


class _Lane:
    # The first read asks for the open positions alone. Each read orders the
    # lane's whole candidate set, so a lane whose matches are sparse then reads
    # in growing batches instead of one result slot at a time.
    LARGEST_BATCH = 400

    def __init__(self, source, after, *, positions, confirming):
        self.source = source
        self.after = after
        self.position_limit, self.confirming = positions, confirming
        self.entries: list[ExactMatch | Omission] = []
        self.exhausted = False
        self.confirmations = 0
        self.batch = positions

    def _consume(self, rows):
        consumed = 0
        for row, entry in self.source.project(rows):
            consumed += 1
            if self.confirming:
                self.confirmations += 1
            self.after = Position(str(row['recorded_key']), str(row['id']))
            if entry is not None:
                self.entries.append(entry)
                if len(self.entries) >= self.position_limit:
                    # Rows past the last needed position stay unread for the next page.
                    break
        return consumed

    def scan(self, allowance):
        examined = 0
        while not self.exhausted and len(self.entries) < self.position_limit and examined < allowance:
            check_read_budget()
            size = min(self.batch, allowance - examined)
            rows = self.source.fetch(self.after, size)
            consumed = self._consume(rows)
            examined += consumed
            # Only a batch read to its end can show that the lane holds no more rows.
            self.exhausted = consumed == len(rows) and len(rows) < size
            self.batch = min(self.batch * 2, self.LARGEST_BATCH)


def _request_binding(request, selection):
    filters = request.where
    predicates = {item.name: plain_filter(getattr(filters, item.name)) for item in fields(filters)
                  if item.name not in ('public', 'query', 'recorded', 'contributed')}
    predicates['query'] = [filters.query.text, filters.query.mode] if filters.query else None
    # A date selection binds by its dates and spans: around a skipped day or a
    # clamped range, different dates can share the same outer bounds.
    for name in ('recorded', 'contributed'):
        dates = getattr(filters, name)
        predicates[name] = None if dates is None else [
            [None if day is None else day.isoformat() for day in dates.days], plain_filter(dates.spans)]
    return digest([predicates, request.order, selection.workspace_ids])


class _PageRead:
    """One bound request, its shared confirmation budget and resumable frontier."""

    def __init__(self, request, selection, cursor, limits):
        self.request, self.selection = request, selection
        self.limits, self.calendar = limits, request.calendar
        # The request as this read's instant answers it; a cursor binds the request as written.
        self.asked = request
        self.binding = _request_binding(request, selection)
        self.decoded = decode_cursor(cursor, kind='browse', frozen_time=True, undated=True)
        if self.decoded and self.decoded['request'] != self.binding:
            raise PageError('invalid_cursor',
                            'the cursor belongs to a different where, order or workspace; restart without it')
        self.after = Position(*self.decoded['after']) if self.decoded else None
        self.query = request.where.query
        self.confirming = request.where.needs_confirmation
        self.deadline_exhausted = False
        self.remaining = limits.identifier_confirmations if self.query and self.query.has_identifiers else limits.ordinary_confirmations
        # One position past the page shows whether another page follows.
        self.positions = limits.max_positions + 1
        self.lanes: list[_Lane] = []
        self.confirmations = {'memory': 0, 'corpus': 0, 'documents': 0}

    def _scan_lane(self, lane, allowance):
        before = lane.confirmations
        try:
            lane.scan(allowance)
        finally:
            # Invalidated attempts consumed real confirmation work too.
            used = lane.confirmations - before
            self.remaining -= used
            self.confirmations[lane.source.name] += used

    def may_retry(self):
        return current_read_budget().remaining() > 0 and (
            not self.confirming or self.remaining >= max(1, len(self.lanes))
        )

    def scan(self, snapshot, stack):
        if self.decoded and self.decoded['state'] != snapshot.state:
            raise PageError('cursor_stale', 'data or access changed; restart without a cursor')
        self.now_text = self.decoded['now'] if self.decoded else read_instant()
        self.asked = self.request.at(self.now_text)
        matcher = stack.enter_context(TextMatcher()) if self.query else None
        connections = (snapshot.reader._connection() if snapshot.reader else None,
                       snapshot.searcher.conn if snapshot.searcher else None)
        with sql_read_budget(connections):
            self._open_lanes(snapshot, matcher)
        try:
            with sql_read_budget(connections):
                for index, lane in enumerate(self.lanes):
                    allowance = self.remaining // (len(self.lanes) - index) if self.confirming else self.positions
                    self._scan_lane(lane, allowance)
                if self.confirming:
                    for lane in self.lanes:
                        self._scan_lane(lane, self.remaining)
        except ReadBudgetExceeded:
            self.deadline_exhausted = True

    def _open_lanes(self, snapshot, matcher):
        filters = self.asked.where
        sources = []
        if snapshot.reader is not None and filters.wants_memory:
            sources.append(_MemorySource(
                snapshot, self.asked, self.selection, now_text=self.now_text, matcher=matcher,
                positions=self.positions,
            ))
        if snapshot.searcher is not None and filters.wants_corpus:
            sources.append(_CorpusSource(
                snapshot, self.asked, self.selection, matcher=matcher, calendar=self.calendar,
                positions=self.positions,
            ))
        if snapshot.searcher is not None and filters.wants_documents:
            sources.append(_DocumentSource(
                snapshot, self.asked, self.selection, matcher=matcher, calendar=self.calendar,
            ))
        self.lanes = [_Lane(source, self.after, positions=self.positions, confirming=self.confirming)
                      for source in sources]

    def finish(self, snapshot, totals):
        order = self.request.order
        # If a deadline stops a lane before its first row, no other lane can
        # establish the shared frontier yet. A bound cursor resumes from the
        # beginning without dropping rows or pretending the scan finished.
        beginning = Position('\uffff', '\uffff') if order == 'newest_first' else Position('', '')
        unfinished = [lane.after or self.after or beginning for lane in self.lanes if not lane.exhausted]
        frontier = ((max(unfinished) if order == 'newest_first' else min(unfinished))
                    if unfinished else None)
        entries = sorted((entry for lane in self.lanes for entry in lane.entries
                          if frontier is None or within(entry.position, frontier, order)),
                         key=lambda entry: entry.position, reverse=order == 'newest_first')
        shown = entries[:self.limits.max_positions]
        resume = shown[-1].position if len(entries) > self.limits.max_positions else frontier
        work = ScanWork(self.confirmations['memory'], self.confirmations['corpus'] + self.confirmations['documents'],
                        bool(unfinished and (self.deadline_exhausted or self.confirming and self.remaining == 0)))
        return ExactPage(
            self.request, tuple(self.selection.workspace_ids),
            tuple(entry for entry in shown if isinstance(entry, ExactMatch)),
            tuple(entry.position for entry in shown),
            tuple(entry for entry in shown if isinstance(entry, Omission)),
            tuple(snapshot.degradations), work,
            Continuation(self.binding, snapshot.state, 'browse', self.now_text, resume), totals, snapshot.name_metadata(),
        )


def read_exact_page(request: Request, *, sources: Sources,
                    cursor: str | None = None, limits: PageLimits = DEFAULT_PAGE_LIMITS) -> ExactPage:
    """One detached page at the common confirmed frontier of all active lanes.

    A request that includes totals also counts the whole population in the
    same snapshot and clock, with fetch_stats' engine: exact counts, or why
    there are none. A passage dated only by its day sorts at its midnight in
    the request's calendar.
    """
    from daecore.memory.canonical.errors import MemoryQueryChanged
    from daecore.retrieval.searcher import RetrievalStateChanged
    from daecore.storage.database import ReadPoolRetired

    read = _PageRead(request, sources.selection, cursor, limits)
    filters = request.where
    needs = Needs(memory=filters.wants_memory, corpus=filters.wants_sources, links=filters.links is not None,
                  labels=requires_labels(filters), support=True, names=filters.named_file is not None)
    def scan(snapshot, stack):
        read.scan(snapshot, stack)
        totals = None
        if 'totals' in request.include:
            counted = statistics.count_population(
                snapshot, read.asked, sources.selection, now_text=read.now_text,
                deadline=current_read_budget().stop, clock=current_read_budget().clock,
            )
            totals = counted.totals if counted.complete else {'complete': False, 'reason': counted.reason}
        return snapshot, totals

    try:
        snapshot, totals = read_snapshot(sources, needs, scan, retry=cursor is None, may_retry=read.may_retry)
        return read.finish(snapshot, totals)
    except (MemoryQueryChanged, RetrievalStateChanged) as exc:
        raise PageError('cursor_stale', 'data changed during the read; restart without a cursor') from exc
    except ReadPoolRetired as exc:
        raise PageError('retrieval_changed', str(exc)) from exc
    except ReadBudgetExceeded as exc:
        raise PageError('read_incomplete', 'the read deadline was reached before a page could start; retry') from exc
