"""Complete counts and requested reports over the exact eligible population."""
from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from daecore.memory.filtering import plain_filter, requires_labels
from daecore.read_vocabulary import DOCUMENT, RETURN_MONTH
from daecore.request_deadline import ReadBudgetExceeded, current_read_budget
from daecore.server.reads.dating import DATE_DIMENSIONS, DateBuckets
from daecore.server.reads.pagination import (
    PageError,
    decode_cursor,
    digest,
    group_cursor,
)
from daecore.storage.database import sql_read_budget
from daecore.storage.index.text_match import TextMatcher

from . import _exact_reports as reports
from ._exact_documents import count_documents
from ._exact_memory_facts import MemoryFacts, contributions
from ._exact_passage_counts import PassageCounts, confirmed_passages
from ._exact_population import MemoryPopulation
from ._exact_request import Request
from ._exact_snapshot import (
    Needs,
    Sources,
    read_instant,
    read_snapshot,
)
from ._exact_types import (
    _CONTRIBUTOR_DIMENSIONS,
    CompleteStatsRead,
    IncompleteCount,
    IncompleteStatsRead,
    StatsLimits,
    check_deadline,
)

DEFAULT_STATS_LIMITS = StatsLimits()


@dataclass
class _Count:
    facts: list[dict[str, Any]]
    contributions: dict[str, list[dict[str, Any]]]
    corpus: dict[str, Any] | None
    confirmed_ids: list[str] | None
    complete: bool
    reason: str | None
    # Whole documents are counted only when the request names them.
    documents: dict[str, Any] | None = None
    # What one counted row is: a record, or one link a selected record has.
    unit: str = 'records'
    # The kinds of record the question covers. A kind a condition rules out is
    # not counted, so the totals leave it out instead of showing a false zero.
    lanes: tuple[str, ...] = ()

    @property
    def totals(self) -> dict[str, int]:
        documents = self.documents['total'] if self.documents is not None else 0
        if self.unit == 'links':
            # A passage writes no link, so link conditions never read passages.
            counted = {'mem_': sum(len(fact['link_rows']) for fact in self.facts if fact['type'] == 'owned'),
                       'imp_': sum(len(fact['link_rows']) for fact in self.facts if fact['type'] == 'imported'),
                       DOCUMENT: documents}
        else:
            counted = {'mem_': sum(1 for fact in self.facts if fact['type'] == 'owned'),
                       'imp_': sum(1 for fact in self.facts if fact['type'] == 'imported'),
                       'corp_': self.corpus['total'] if self.corpus else 0, DOCUMENT: documents}
        kinds = {kind: value for kind, value in counted.items() if kind in self.lanes}
        return {self.unit: sum(kinds.values()), **kinds}

    @property
    def source_groups(self) -> list[dict[str, Any]]:
        """The grouped counts of the records read from the source index."""
        return [group for lane in (self.corpus, self.documents) if lane is not None for group in lane['groups']]

    @property
    def source_total(self) -> int:
        return sum(lane['total'] for lane in (self.corpus, self.documents) if lane is not None)


class _PopulationCounter:
    """Own completeness and the shared SQL deadline across all requested counts."""

    def __init__(self, snapshot, request, selection, *, now_text, deadline, clock):
        self.snapshot, self.filters, self.selection = snapshot, request.where, selection
        self.now_text, self.deadline = now_text, deadline
        self.group_by, self.include = request.group, request.reports
        self.split = (request.link_groups, request.link_split) if request.link_split is not None else None
        # A count of links reads each selected record's links of the one condition, with their split values.
        self.link_rows = (request.where.links[0], request.link_groups) if request.of_links else None
        self.measured = request.measure[1] if request.measure is not None else None
        self.clock = clock
        self.dates = (DateBuckets(request.calendar, request.today(now_text))
                      if DATE_DIMENSIONS & set(request.group) or RETURN_MONTH in request.group else None)
        self.count = _Count([], {}, None, None, True, None, unit=request.rows, lanes=request.where.lanes)

    def _availability(self):
        # Priority is part of the result when more than one lane is unavailable.
        reasons = {
            'memory_store_unavailable': 'the memory store could not be opened',
            'source_index_building': 'some files are still being indexed, so the count would be incomplete',
            'corpus_index_unavailable': (
                'the source index could not be opened; count memory alone with id_prefix mem_ and imp_'),
            'corpus_workspace_unresolved': (
                'this directory resolves to no workspace, so no source passages were counted; '
                'name a workspace, or count memory alone with id_prefix mem_ and imp_'),
        }
        for code, reason in reasons.items():
            if code in self.snapshot.degradations:
                raise IncompleteCount(reason)

    def _memory(self):
        snapshot = self.snapshot
        if snapshot.reader is None or not self.filters.wants_memory:
            return
        population = MemoryPopulation(
            snapshot, self.filters,
            link_read=snapshot.link_read(self.filters, self.selection, split=self.split),
            name_read=snapshot.name_read(self.filters, grouped='named_file' in self.group_by))
        self.count.facts = MemoryFacts(
            population, include=self.include, dimensions=self.group_by, dates=self.dates, measured=self.measured,
            link_rows=self.link_rows,
        ).read(deadline=self.deadline, clock=self.clock)

    def _attribution(self):
        count = self.count
        needs_contributions = 'attribution' in self.include or any(
            dimension.startswith(('creator_', 'contributor_')) for dimension in self.group_by
        )
        if self.snapshot.reader is None or not count.facts or not needs_contributions:
            return
        count.contributions = contributions(
            self.snapshot.reader, {fact['id'] for fact in count.facts}, deadline=self.deadline,
            include_contributors=bool(set(self.group_by) & _CONTRIBUTOR_DIMENSIONS), filters=self.filters,
            clock=self.clock,
        )

    def _corpus(self):
        snapshot, count = self.snapshot, self.count
        if snapshot.searcher is None or not self.filters.wants_corpus:
            return
        if self.filters.query:
            count.confirmed_ids = confirmed_passages(
                snapshot.searcher, self.selection, self.filters, deadline=self.deadline,
                clock=self.clock, contract=snapshot.label_contract,
            )
        # A passage is no named file's holder, so that grouping lists none of them.
        count.corpus = PassageCounts(
            snapshot.searcher, self.selection, self.filters, contract=snapshot.label_contract, dates=self.dates,
            measured=self.measured is not None, confirmed_ids=count.confirmed_ids,
        ).counted(() if 'named_file' in self.group_by else self.group_by, self.include)

    def _documents(self):
        snapshot, count = self.snapshot, self.count
        if snapshot.searcher is None or not self.filters.wants_documents:
            return
        with TextMatcher() as matcher:
            # A file is no named file's holder, so that grouping lists none of them.
            count.documents = count_documents(
                snapshot, self.selection, self.filters,
                () if 'named_file' in self.group_by else self.group_by, matcher=matcher, dates=self.dates,
                measured=self.measured, link_read=snapshot.link_read(self.filters, self.selection, split=self.split),
                link_condition=self.link_rows[0] if self.link_rows is not None else None,
            )

    def read(self):
        """The count, complete or with the reason it is not. An incomplete count holds nothing to report:
        a partial one would be an estimate in disguise."""
        snapshot, count = self.snapshot, self.count
        try:
            with sql_read_budget((snapshot.reader._connection() if snapshot.reader else None,
                                  snapshot.searcher.conn if snapshot.searcher else None)):
                # An incomplete count is settled inside the budget scope, which then closes as after a
                # finished count: the deadline takes over the reason only when the budget is spent.
                try:
                    self._availability()
                    self._memory()
                    self._attribution()
                    self._corpus()
                    self._documents()
                except IncompleteCount as incomplete:
                    count.complete, count.reason = False, str(incomplete)
            if count.complete:
                # SQL handlers stop statements only; work after them can still exceed the deadline.
                check_deadline(self.clock, self.deadline)
        except ReadBudgetExceeded:
            count.complete, count.reason = False, 'the aggregate exceeded its time budget'
        return count


def count_population(snapshot, request: Request, selection, *, now_text: str, deadline: float,
                     clock: Callable[[], float] = time.monotonic) -> _Count:
    """Gather the facts ``request`` selects, groups and reports on, before the deadline.

    ``request`` is the one this read's instant answers (:meth:`Request.at`).
    An unavailable lane is never counted as empty.
    """
    return _PopulationCounter(snapshot, request, selection, now_text=now_text, deadline=deadline, clock=clock).read()


class _CountRead:
    """One bound count: the request, the page of groups a cursor resumes, and the instant and deadline it
    is read at."""

    def __init__(self, request: Request, sources: Sources, cursor: str | None, limits: StatsLimits,
                 clock: Callable[[], float]):
        self.request, self.sources, self.selection = request, sources, sources.selection
        self.limits, self.clock = limits, clock
        self.decoded = decode_cursor(cursor, kind='stats_groups', frozen_time=True)
        self.binding = digest([
            plain_filter(request.where.public), request.where.date_binding(), list(request.group), sorted(request.reports),
            list(self.selection.workspace_ids), list(request.measure or ()), request.rows])
        self.offset = self._group_offset()
        self.now_text = self.decoded['now'] if self.decoded else read_instant()
        self.deadline = current_read_budget().stop

    def _group_offset(self) -> int:
        """Where the page of groups a cursor names starts; the first page starts at 0."""
        decoded = self.decoded
        if decoded is None:
            return 0
        if not self.request.group or decoded['request'] != self.binding:
            raise PageError('invalid_cursor', 'the cursor belongs to a different query or workspace; restart without it')
        position = decoded['after']
        if position[1] != 'groups' or not position[0].isascii() or not position[0].isdecimal():
            raise PageError('invalid_cursor', 'invalid group continuation')
        offset = int(position[0])
        if offset < 1 or offset.bit_length() > 63:
            raise PageError('invalid_cursor', 'invalid group continuation')
        return offset

    @property
    def needs(self) -> Needs:
        """What the count reads of a snapshot."""
        request, filters = self.request, self.request.where
        include, group_by = request.reports, request.group
        return Needs(
            corpus=filters.wants_sources, memory=filters.wants_memory,
            links=filters.links is not None or request.link_split is not None,
            labels=requires_labels(filters) or bool(set(include) & {'classification', 'labels'})
                   or bool(set(group_by) & {'label', 'strict_label'}),
            support='links' in include, withdrawals_only=True, project_origins=request.origin_selector is not None,
            names=filters.wants_memory and (filters.reads_names or 'named_file' in group_by),
            flagged=filters.wants_memory and filters.code_references is not None, returns=request.reads_returns)

    def count(self, snapshot, _stack) -> dict[str, Any]:
        """The reply's counts, groups and reports, read inside ``snapshot``."""
        if self.decoded is not None and self.decoded['state'] != snapshot.list_state(self.request.reads_returns):
            raise PageError('cursor_stale', 'data or access changed; restart the groups without a cursor')
        asked = snapshot.resolve_origins(self.request.at(self.now_text))
        count = count_population(snapshot, asked, self.selection, now_text=self.now_text, deadline=self.deadline,
                                 clock=self.clock)
        result = self._result(snapshot, count)
        # Links can read the declared index even for a memory-only population.
        # Exhausting the remaining time omits only this optional report.
        if result['complete'] and 'links' in self.request.reports:
            self._add_links(snapshot, count, result)
        if result['complete'] and 'groups' in result:
            self._page_groups(snapshot, result)
        return result

    def _result(self, snapshot, count: _Count) -> dict[str, Any]:
        request = self.request
        result: dict[str, Any] = {
            'unit': count.unit,
            'snapshot': {'memory_store_revision': snapshot.memory_store_revision, 'index_revision': snapshot.index_revision},
            'complete': count.complete,
            'degradations': snapshot.degradations,
        }
        if metadata := snapshot.name_metadata():
            result.update(metadata)
        if not count.complete:
            # A partial count would be an estimate in disguise: report why the
            # aggregate stopped, and nothing it did not finish.
            result['reason'] = count.reason
            return result
        try:
            measures = reports.measurements(count, include=request.reports, group_by=request.group,
                                            measure=request.measure)
            check_deadline(self.clock, self.deadline)
        except ReadBudgetExceeded:
            result.update(complete=False, reason='the aggregate exceeded its time budget')
        else:
            result.update(measures)
        return result

    def _add_links(self, snapshot, count: _Count, result: dict[str, Any]) -> None:
        """Add the links report, or the notice naming why it is missing: the index could not be read, or
        counting ran out of time. The report is optional, so either way every other count stays exact."""
        import logging

        from daecore.memory.canonical.errors import MemoryQueryChanged
        from daecore.retrieval.searcher import RetrievalStateChanged
        from daecore.server.reads.link_report import LinkCountDeadline
        from daecore.storage.database import DB_ERRORS, ReadPoolRetired

        searcher = self.sources.searcher
        if searcher is None:
            snapshot.degradations.append('links_unavailable')
            return
        try:
            # Nested inside a corpus read, this is that read's own snapshot.
            with searcher.read_snapshot(workspace_ids=self.selection.workspace_ids or None, include_memory=False,
                                        include_vectors=False):
                conn = searcher.conn
                store = snapshot.reader._connection() if snapshot.reader is not None else None
                if snapshot.reader is not None and not any(
                    row[1] == 'canonical_memory' for row in conn.execute('PRAGMA database_list')
                ):
                    snapshot.reader.attach_query_snapshot(conn, include_metadata=True)
                with sql_read_budget((store, conn)):
                    report = self._link_report(snapshot, conn, count)
        except (LinkCountDeadline, ReadBudgetExceeded):
            snapshot.degradations.append('links_incomplete')
        except (MemoryQueryChanged, ReadPoolRetired, RetrievalStateChanged, OSError, *DB_ERRORS):
            logging.getLogger(__name__).warning('link counts could not be read', exc_info=True)
            snapshot.degradations.append('links_unavailable')
        else:
            result['links'] = report

    def _link_report(self, snapshot, conn, count: _Count) -> dict[str, Any]:
        """Citations by status and written links by what they resolve to, over
        the population's memories, current and retired alike, and its whole
        documents, reading the index through ``conn``; raises LinkCountDeadline
        past the deadline. A passage writes no link: its file's links count only
        when the file is selected as a whole document."""
        from daecore.memory.policy import consented_source_ids
        from daecore.server.reads.link_report import citation_counts, written_link_counts

        selection, deadline, clock = self.selection, self.deadline, self.clock
        memories = [fact['id'] for fact in count.facts]
        retired = frozenset(fact['id'] for fact in count.facts if not fact['current'])
        consent = snapshot.policy['consent']
        files: list[tuple[str, str]] = count.documents['files'] if count.documents is not None else []
        return {
            'citations': citation_counts(
                snapshot.reader._connection() if snapshot.reader is not None else None, conn,
                memories if snapshot.reader is not None else [], scopes=snapshot.link_scopes(selection),
                consent=consent, deadline=deadline, clock=clock, roots=snapshot.link_roots(), retired=retired,
            ),
            'written': written_link_counts(
                conn, memory_ids=memories,
                files=files, selected=selection.workspace_ids, imports=consented_source_ids(consent),
                roots=snapshot.link_roots(),
                consent=consent, degradations=snapshot.degradations,
                deadline=deadline, clock=clock,
            ),
            'population': len(memories) + len(files),
            'unit': ('citations the memories of the population make in their bodies, by status: '
                     'for a current memory as the index last judged it for this reader (pending: not judged yet; '
                     'moved: judged where the cited file probably moved), for a retired one as judged when read; '
                     'written links in the bodies and notes of those memories, current or retired, and in the '
                     'whole documents selected, by what each resolves to here; population: the memories and '
                     'documents read'),
        }

    def _page_groups(self, snapshot, result: dict[str, Any]) -> None:
        """Keep the page of groups the request reads, with the cursor of the page after it."""
        groups = result['groups']
        total = len(groups['buckets'])
        if self.offset > total:
            raise PageError('cursor_stale', 'the group population changed; restart without a cursor')
        result['_group_page'] = {'request': self.binding, 'state': snapshot.list_state(self.request.reads_returns), 'now': self.now_text,
                                 'offset': self.offset, 'total': total}
        groups['buckets'] = groups['buckets'][self.offset:self.offset + self.limits.groups]
        if continuation := group_cursor(result['_group_page'], len(groups['buckets'])):
            result['cursor'] = continuation


def fetch_stats(request: Request, *, sources: Sources,
                cursor: str | None = None,
                limits: StatsLimits = DEFAULT_STATS_LIMITS,
                clock: Callable[[], float] = time.monotonic) -> CompleteStatsRead | IncompleteStatsRead:
    """Exact counts over the eligible population, plus its groups and reports."""
    from daecore.memory.canonical.errors import MemoryQueryChanged
    from daecore.retrieval.searcher import RetrievalStateChanged
    from daecore.storage.database import ReadPoolRetired

    read = _CountRead(request, sources, cursor, limits, clock)
    try:
        return read_snapshot(sources, read.needs, read.count, may_retry=lambda: clock() < read.deadline)
    except ReadBudgetExceeded:
        return {
            'unit': request.rows, 'snapshot': {'memory_store_revision': None, 'index_revision': None},
            'complete': False, 'reason': 'the aggregate exceeded its time budget', 'degradations': [],
        }
    except (MemoryQueryChanged, RetrievalStateChanged) as exc:
        raise PageError('retrieval_changed', 'metadata changed during the aggregate; retry') from exc
    except ReadPoolRetired as exc:
        raise PageError('retrieval_changed', str(exc)) from exc
