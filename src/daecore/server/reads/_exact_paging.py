"""Bounded exact-read lane scans and common-frontier page assembly."""
from __future__ import annotations

from dataclasses import fields

from daecore.memory.filtering import plain_filter
from daecore.request_deadline import ReadBudgetExceeded, check_read_budget, current_read_budget
from daecore.server.reads.pagination import PageError, decode_cursor, digest
from daecore.storage.database import sql_read_budget
from daecore.storage.index.text_match import TextMatcher

from . import _exact_statistics as statistics
from ._exact_lanes import ByNumber, DocumentLane, MemoryLane, PassageLane
from ._exact_request import Request
from ._exact_snapshot import Needs, Sources, read_instant, read_snapshot
from ._exact_types import (
    DEFAULT_PAGE_LIMITS,
    Continuation,
    ExactMatch,
    ExactPage,
    LinkPage,
    LinkResume,
    ListedLink,
    Omission,
    PageLimits,
    Position,
    ScanWork,
    within,
)


class _Scan:
    """One lane read toward the page: the entries found so far and where the next read resumes."""

    # The first read asks for the open positions alone. Each read orders the
    # lane's whole candidate set, so a lane whose matches are sparse then reads
    # in growing batches instead of one result slot at a time.
    LARGEST_BATCH = 400

    def __init__(self, lane, after, *, positions, confirming):
        self.lane = lane
        self.after = after
        self.position_limit, self.confirming = positions, confirming
        self.entries: list[ExactMatch | Omission] = []
        self.exhausted = False
        self.confirmations = 0
        self.batch = positions

    def _consume(self, rows):
        consumed = 0
        for row, entry in self.lane.project(rows):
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
            rows = self.lane.fetch(self.after, size)
            consumed = self._consume(rows)
            examined += consumed
            # Only a batch read to its end can show that the lane holds no more rows.
            self.exhausted = consumed == len(rows) and len(rows) < size
            self.batch = min(self.batch * 2, self.LARGEST_BATCH)


def _request_binding(request, selection):
    filters = request.where
    dates = filters.date_binding()
    predicates = {item.name: plain_filter(getattr(filters, item.name)) for item in fields(filters)
                  if item.name not in ('public', 'query') and item.name not in dates}
    predicates['query'] = [filters.query.text, filters.query.mode] if filters.query else None
    predicates.update(dates)
    return digest([predicates, [request.order, request.by, request.descending], selection.workspace_ids,
                   request.rows])


class _PageRead:
    """One bound request, its shared confirmation budget and resumable frontier."""

    def __init__(self, request, selection, cursor, limits):
        self.request, self.selection = request, selection
        self.limits, self.calendar = limits, request.calendar
        # The request as this read's instant answers it; a cursor binds the request as written.
        self.asked = request
        self.binding = _request_binding(request, selection)
        self.kind = 'browse_links' if request.of_links else 'browse'
        self.decoded = decode_cursor(cursor, kind=self.kind, frozen_time=True, undated=True,
                                     opaque_position=request.of_links)
        if self.decoded and self.decoded['request'] != self.binding:
            raise PageError('invalid_cursor',
                            'the cursor belongs to a different where, order or workspace; restart without it')
        # A listing of links can stop inside a record; it resumes after the last record it finished.
        self.link_resume = LinkResume(None)
        if self.decoded and request.of_links:
            try:
                self.link_resume = LinkResume.decoded(self.decoded['after'])
            except ValueError as exc:
                raise PageError('invalid_cursor', 'invalid continuation; restart without a cursor') from exc
            self.after = self.link_resume.after
        else:
            self.after = Position(*self.decoded['after']) if self.decoded else None
        self.links: list[ListedLink] = []
        self.links_resume: LinkResume | None = None
        self.query = request.where.query
        self.confirming = request.where.needs_confirmation
        self.deadline_exhausted = False
        self.remaining = limits.identifier_confirmations if self.query and self.query.has_identifiers else limits.ordinary_confirmations
        # One position past the page shows whether another page follows.
        self.positions = limits.max_positions + 1
        self.scans: list[_Scan] = []
        self.confirmations = {'memory': 0, 'corpus': 0, 'documents': 0}

    def _advance(self, scan, allowance):
        before = scan.confirmations
        try:
            scan.scan(allowance)
        finally:
            # Invalidated attempts consumed real confirmation work too.
            used = scan.confirmations - before
            self.remaining -= used
            self.confirmations[scan.lane.name] += used

    def may_retry(self):
        return current_read_budget().remaining() > 0 and (
            not self.confirming or self.remaining >= max(1, len(self.scans))
        )

    def scan(self, snapshot, stack):
        if self.decoded and self.decoded['state'] != snapshot.list_state(self.bound_returns):
            raise PageError('cursor_stale', 'data or access changed; restart without a cursor')
        self.now_text = self.decoded['now'] if self.decoded else read_instant()
        self.asked = snapshot.resolve_origins(self.request.at(self.now_text))
        matcher = stack.enter_context(TextMatcher()) if self.query else None
        connections = (snapshot.reader._connection() if snapshot.reader else None,
                       snapshot.searcher.conn if snapshot.searcher else None)
        with sql_read_budget(connections):
            self._open_lanes(snapshot, matcher)
        try:
            with sql_read_budget(connections):
                for index, scan in enumerate(self.scans):
                    allowance = self.remaining // (len(self.scans) - index) if self.confirming else self.positions
                    self._advance(scan, allowance)
                if self.confirming:
                    for scan in self.scans:
                        self._advance(scan, self.remaining)
        except ReadBudgetExceeded:
            self.deadline_exhausted = True

    def _open_lanes(self, snapshot, matcher):
        filters = self.asked.where
        lanes = []
        if snapshot.reader is not None and filters.wants_memory:
            lanes.append(MemoryLane(
                snapshot, self.asked, self.selection, matcher=matcher,
                positions=self.positions,
            ))
        if snapshot.searcher is not None and filters.wants_corpus:
            lanes.append(PassageLane(
                snapshot, self.asked, self.selection, matcher=matcher, calendar=self.calendar,
                positions=self.positions,
            ))
        if snapshot.searcher is not None and filters.wants_documents:
            lanes.append(DocumentLane(
                snapshot, self.asked, self.selection, matcher=matcher, calendar=self.calendar,
            ))
        if self.asked.by is not None and self.asked.return_order is None:
            lanes = [ByNumber(lane, descending=self.asked.descending) for lane in lanes]
        self.scans = [_Scan(lane, self.after, positions=self.positions, confirming=self.confirming)
                      for lane in lanes]

    def _ordered(self):
        """The page's records in order, the position after which the next page's records start, and the
        lanes not read to their end."""
        if self.asked.by is not None and self.asked.return_order is None and not all(scan.lane.ordered for scan in self.scans):
            # A list by a number resumes only from a kind it finished ordering: a cursor from before
            # that would repeat the same work and stop at the same place.
            raise PageError('read_incomplete', f'the read deadline was reached before the records could be '
                            f'ordered by {self.asked.by}; narrow where, or list them by date')
        order = self.request.direction
        beginning = Position('\uffff', '\uffff') if order == 'newest_first' else Position('', '')
        start = self.after or beginning
        unfinished = [scan.after or start for scan in self.scans if not scan.exhausted]
        frontier = ((max(unfinished) if order == 'newest_first' else min(unfinished))
                    if unfinished else None)
        entries = sorted((entry for scan in self.scans for entry in scan.entries
                          if frontier is None or within(entry.position, frontier, order)),
                         key=lambda entry: entry.position, reverse=order == 'newest_first')
        shown = entries[:self.limits.max_positions]
        # A lane stopped before its first row keeps the shared frontier where the page began, so a
        # cursor would only repeat the same work.
        if self.deadline_exhausted and frontier == start and not shown:
            raise PageError('read_incomplete', 'the read deadline was reached before the first record of this page; '
                            'narrow where, or name fewer kinds of record')
        resume = shown[-1].position if len(entries) > self.limits.max_positions else frontier
        return shown, resume, unfinished

    def list_links(self, snapshot):
        """The links of the page's records that meet the one condition, in record order, up to the page's
        limit, each with where the listing continues after it. Read inside the page's snapshot."""
        from daecore.read_vocabulary import DOCUMENT
        from daecore.server.reads.link_rows import LinkedDocument

        shown, resume, _unfinished = self._ordered()
        condition = self.asked.where.links[0]
        reader = snapshot.link_read(self.asked.where, self.selection)
        finished = self.after
        self.links = []
        with sql_read_budget((snapshot.reader._connection() if snapshot.reader else None,
                              snapshot.searcher.conn if snapshot.searcher else None)):
            for entry in shown:
                if isinstance(entry, ExactMatch):
                    holder = (LinkedDocument(entry.id, entry.facts.workspace_id, entry.facts.source_path)
                              if entry.id.startswith(DOCUMENT) else reader.get(entry.id))
                    found = reader.links_of(holder, condition) if holder is not None else []
                    start = self.link_resume.listed if entry.id == self.link_resume.within else 0
                    for index in range(start, len(found)):
                        last = index + 1 == len(found)
                        self.links.append(ListedLink(found[index], entry.id, LinkResume(entry.position) if last
                                                     else LinkResume(finished, entry.id, index + 1)))
                        if len(self.links) > self.limits.max_links:
                            return
                finished = entry.position
        self.links_resume = LinkResume(resume) if resume is not None else None

    @property
    def bound_returns(self):
        # Include may change. Check the dependencies of the page that issued the cursor.
        return self.decoded is not None and 'deliveries' in self.decoded['state']

    def finish(self, snapshot, totals):
        state = snapshot.list_state(self.request.reads_returns)
        shown, resume, unfinished = self._ordered()
        work = ScanWork(self.confirmations['memory'], self.confirmations['corpus'] + self.confirmations['documents'],
                        bool(unfinished and (self.deadline_exhausted or self.confirming and self.remaining == 0)))
        if self.request.of_links:
            listed = tuple(self.links[:self.limits.max_links])
            # Past the limit, the listing continues after the last link listed.
            after = listed[-1].resume if len(self.links) > self.limits.max_links else self.links_resume
            codes = tuple(dict.fromkeys((*snapshot.degradations,
                                         *(entry.code for entry in shown if isinstance(entry, Omission)))))
            return LinkPage(self.request, tuple(self.selection.workspace_ids), listed, codes,
                            Continuation(self.binding, state, self.kind, self.now_text, after),
                            totals, snapshot.name_metadata())
        return ExactPage(
            self.request, tuple(self.selection.workspace_ids),
            tuple(entry for entry in shown if isinstance(entry, ExactMatch)),
            tuple(entry.position for entry in shown),
            tuple(entry for entry in shown if isinstance(entry, Omission)),
            tuple(snapshot.degradations), work,
            Continuation(self.binding, state, 'browse', self.now_text, resume), totals, snapshot.name_metadata(),
        )


def read_exact_page(request: Request, *, sources: Sources,
                    cursor: str | None = None, limits: PageLimits = DEFAULT_PAGE_LIMITS) -> ExactPage | LinkPage:
    """One detached page at the common confirmed frontier of all active lanes.

    A request that includes totals also counts the whole population in the
    same snapshot and clock, with fetch_stats' engine: exact counts, or why
    there are none. A passage dated only by its day sorts at its midnight in
    the request's calendar. A listing of links lists the links of the page's
    records, read in the same snapshot.
    """
    from daecore.memory.canonical.errors import MemoryQueryChanged
    from daecore.retrieval.searcher import RetrievalStateChanged
    from daecore.storage.database import ReadPoolRetired

    read = _PageRead(request, sources.selection, cursor, limits)
    filters = request.where
    needs = Needs(memory=filters.wants_memory, corpus=filters.wants_sources, links=filters.links is not None,
                  # A memory page shows each memory's code reference count, so it binds the published check.
                  support=True, names=filters.reads_names or filters.wants_memory,
                  project_origins=request.origin_selector is not None,
                  flagged=filters.code_references is not None, returns=request.reads_returns or read.bound_returns)
    def scan(snapshot, stack):
        read.scan(snapshot, stack)
        if request.of_links:
            if read.deadline_exhausted:
                # Listing a record's links reads more; past the deadline no record can be listed whole.
                raise PageError('read_incomplete', 'the read deadline was reached before the links could be listed; '
                                'narrow where, or name fewer kinds of record')
            read.list_links(snapshot)
        totals = None
        if 'totals' in request.include:
            # A cursor's counts came from this same unchanged population; its state check proves that.
            totals = read.decoded.get('totals') if read.decoded else None
            if totals is None:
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
