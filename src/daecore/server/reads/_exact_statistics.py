"""Complete counts and requested reports over the exact eligible population."""
from __future__ import annotations

import json
import time
from collections import Counter
from collections.abc import Callable, Mapping
from contextlib import closing, nullcontext
from dataclasses import dataclass
from datetime import date
from itertools import product
from typing import Any

from daecore.classifier.facets import CLASSIFIER_LABELS
from daecore.classifier.labels import (
    label_expressions,
    scored_sql,
    strict_labels,
    strong_facet_sql,
    strong_facets,
)
from daecore.memory.filtering import (
    EVENT_TYPE_ACTION,
    NOTE_ACTION,
    Filters,
    contribution_sql,
    note_field,
    note_rows,
    plain_filter,
    requires_labels,
    within,
)
from daecore.memory.records.schema import workspace_origins
from daecore.read_vocabulary import DOCUMENT, INAPPLICABLE, bucket
from daecore.request_deadline import ReadBudgetExceeded, check_read_budget, current_read_budget
from daecore.server.reads.dating import DATE_DIMENSIONS, DateBuckets
from daecore.server.reads.pagination import (
    PageError,
    decode_cursor,
    digest,
    group_cursor,
)
from daecore.storage.database import sql_read_budget
from daecore.storage.index.text_match import (
    TextMatcher,
)

from . import _exact_reports as reports
from ._exact_documents import count_documents
from ._exact_population import (
    PASSAGE_PATH_SQL,
    PASSAGE_SIZE_SQL,
    corpus_predicate,
    corpus_relation,
    corpus_rows,
    lifecycle_and_tier,
    memory_rows,
    passage_body,
    stored_body,
)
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
    IncompleteStatsRead,
    StatsLimits,
)

DEFAULT_STATS_LIMITS = StatsLimits()

class _MemoryFactProjection:
    """Decode only the fields the requested memory reports will use."""

    def __init__(self, include, dimensions, now_text, dates=None, measured=None, sized=False):
        self.dates = dates
        self.measured = measured
        self.size = 'size' in dimensions
        # A size a condition, a split or a measure reads. One that cannot be read leaves the count incomplete.
        self.reads_size = self.size or sized or measured == 'size'
        self.date_dimensions = tuple(dimension for dimension in dimensions if dimension in DATE_DIMENSIONS)
        self.loose = 'labels' in include or 'classification' in include or 'label' in dimensions
        self.strict = 'labels' in include or 'strict_label' in dimensions
        self.classification = 'classification' in include
        self.citations = 'citations' in include
        self.counts_citations = self.citations or measured == 'citations'
        self.retirement = 'retired_how' in dimensions
        self.now_text = now_text

    def project(self, row):
        from daecore.memory.records.schema import revision_is_current

        owned = str(row['origin']) == 'authored'
        current = revision_is_current(invalid_at=row['invalid_at'], superseded_by=row['superseded_by'],
                                      pending_winner_for=row['pending_winner_for'])
        try:
            lifecycle, tier = lifecycle_and_tier(row, owned=owned, now_text=self.now_text)
        except ValueError:
            # A stored tier mode this version cannot read; a full read quarantines the record.
            return None
        if self.reads_size and row['size'] is None:
            # A mirrored frame the record's reader refuses: a page omits the record as unreadable.
            return None
        # A memory is always dated, by an instant.
        day = self.dates.day(str(row['recorded_key']), 'instant') if self.date_dimensions else None
        facets = json.loads(row['content_types']) if self.loose and row['content_types'] else []
        posteriors = (json.loads(row['facet_posteriors'])
                      if (self.strict or self.classification) and row['facet_posteriors'] else None)
        return {
            'id': str(row['id']), 'type': 'owned' if owned else 'imported', 'current': current,
            'facets': facets,
            # None means the current classifier did not score the record.
            'strict_facets': strong_facets({
                'facet_posteriors': posteriors, 'classifier_version': row['classifier_version'],
                'tau_version': row['tau_version'],
            }) if self.strict else None,
            'lifecycle': lifecycle, 'tier': tier, 'source_provider': row['source_provider'],
            'retired_how': row['retired_how'] if self.retirement else None,
            'workspace_ids': workspace_origins(row['workspace_id'], json.loads(row['corroboration_origins'] or '[]')),
            # The same predicate browse items and inspect derive from.
            'labeled': row['label_input_digest'] is not None if self.classification else None,
            'cited': int(row['citation_count'] or 0) > 0 if self.citations else None,
            **{dimension: self.dates.keys(dimension, day) for dimension in self.date_dimensions},
            **({'size': bucket('size', int(row['size']))} if self.size else {}),
            **({'measured': int(row['size'])} if self.measured == 'size' else {}),
            **({'measured': int(row['citation_count'] or 0)} if self.measured == 'citations' else {}),
        }


def _record_facts(reader, filters: Filters, *, consent: dict, now_text: str, budget_deadline: float,
                  include: frozenset[str], dimensions: tuple[str, ...], link_read=None, name_read=None, clock=time.monotonic,
                  contract: str | None = None, dates: DateBuckets | None = None, measured: str | None = None,
                  link_rows: tuple[Mapping[str, Any], tuple[str, ...]] | None = None):
    """Confirm the memory population and gather facts, or explain why it is incomplete.

    ``measured`` names the number each fact carries for a measure, and
    ``link_rows`` the condition and link splits whose links a count of links
    reads: each fact then carries its links' split values.
    """
    facts: list[dict[str, Any]] = []
    projection = _MemoryFactProjection(include, dimensions, now_text, dates, measured, sized=filters.size is not None)
    # A memory's lineage is read from its correction history, one component at a time.
    lineage = None
    if filters.lineage_members is not None or 'lineage_members' in (*dimensions, measured):
        from daecore.memory.read_facts import MemoryRead

        lineage = MemoryRead(reader)
    if name_read is not None:
        name_read.prepare()
    with closing(memory_rows(reader, filters, consent=consent, now_text=now_text, order='oldest_first',
                              after=None, limit=None,
                              include_body=filters.query is not None, include_citations=projection.counts_citations,
                              include_payload=link_read is not None, include_retirement=projection.retirement,
                              include_size=projection.reads_size,
                              link_read=link_read, name_read=name_read, contract=contract)) as cursor, (
            TextMatcher() if filters.query else nullcontext()
    ) as matcher:
        for batch in iter(lambda: cursor.fetchmany(500), []):
            if link_read is not None:
                link_read.prefetch([str(row['id']) for row in batch])
            for row in batch:
                if clock() >= budget_deadline:
                    return facts, False, 'the aggregate exceeded its time budget'
                # Metadata eligibility is shared with paging. A text predicate
                # confirms the framing-free body before it contributes a count.
                if filters.query:
                    body = stored_body(row)
                    if body is None:
                        return facts, False, 'a candidate memory body could not be read'
                    if not matcher.matches(filters.query, body):
                        continue
                if link_read is not None:
                    from daecore.memory.records.schema import MemoryRecord

                    try:
                        record = MemoryRecord.from_dict(json.loads(row['payload']))
                    except (KeyError, TypeError, ValueError):
                        return facts, False, 'a candidate memory could not be read for its links'
                    if not link_read.matches(record):
                        continue
                members = lineage.lineage_members(str(row['id'])) if lineage is not None else None
                if filters.lineage_members is not None and not within(members, filters.lineage_members):
                    continue
                fact = projection.project(row)
                if fact is None:
                    return facts, False, 'a memory record could not be read'
                if 'lineage_members' in dimensions:
                    fact['lineage_members'] = bucket('lineage_members', members)
                if measured == 'lineage_members':
                    fact['measured'] = members
                if name_read is not None:
                    fact['named_files'] = name_read.files(fact['id'])
                if link_read is not None and link_read.split is not None:
                    fact['link_keys'] = link_read.split_keys(record)
                if link_rows is not None:
                    fact['link_rows'] = link_read.row_values(record, *link_rows)
                facts.append(fact)
            if clock() >= budget_deadline:
                return facts, False, 'the aggregate exceeded its time budget'
    return facts, True, None


def _contributions(reader, record_ids: set[str], *, budget_deadline: float, include_contributors: bool,
                   filters: Filters, clock=time.monotonic):
    """Every retained contribution event of the population, correlated per
    event, and with contributors each current note by its last writer.

    Each one says whether it is a contribution the ``contributed_by``
    condition asks for, by the same SQL that selected the records. Events and
    notes are read by record id in chunks, so the work is bounded by the
    population rather than the whole store, and the time budget is checked
    between chunks. Returns ``(contributions, complete, reason)``.
    """
    conn = reader._connection()
    event_types = tuple(EVENT_TYPE_ACTION) if include_contributors else ('created',)
    type_marks = ','.join('?' for _ in event_types)
    matched = {source: (contribution_sql(filters, source) or ('0', []))
               if filters.contributed_by is not None else ('1', []) for source in ('event', 'note')}
    ordered = sorted(record_ids)
    out: dict[str, list[dict[str, Any]]] = {}
    for start in range(0, len(ordered), 500):
        if clock() >= budget_deadline:
            return out, False, 'the aggregate exceeded its time budget'
        chunk = ordered[start:start + 500]
        marks = ','.join('?' for _ in chunk)
        queries = [(
            "SELECT record_id, event_type AS kind, json_extract(payload, '$.metadata.client') AS client, "
            f"json_extract(payload, '$.metadata.model') AS model, ({matched['event'][0]}) AS matched FROM events e "
            f'WHERE record_id IN ({marks}) AND event_type IN ({type_marks}) '
            'GROUP BY record_id, event_type, client, model, matched ORDER BY MIN(rowid)',
            (*matched['event'][1], *chunk, *event_types),
        )]
        if include_contributors:
            queries.append((
                f"SELECT rec.id AS record_id, NULL AS kind, {note_field('client')} AS client, "
                f"{note_field('model')} AS model, ({matched['note'][0]}) AS matched "
                f"FROM records rec CROSS JOIN {note_rows('rec.payload')} "
                f'WHERE rec.id IN ({marks}) GROUP BY rec.id, client, model, matched ORDER BY rec.id',
                (*matched['note'][1], *chunk),
            ))
        for sql, params in queries:
            with closing(conn.execute(sql, params)) as rows:
                for row in rows:
                    if clock() >= budget_deadline:
                        return out, False, 'the aggregate exceeded its time budget'
                    kind = row['kind']
                    out.setdefault(str(row['record_id']), []).append({
                        'action': NOTE_ACTION if kind is None else EVENT_TYPE_ACTION[str(kind)],
                        'client': row['client'], 'model': row['model'],
                        'creator': kind == 'created', 'matched': bool(row['matched']),
                    })
    return out, True, None


def _corpus_facts(searcher, selection, filters: Filters, dimensions: tuple[str, ...], *,
                  include: frozenset[str], confirmed_ids=None, contract: str | None = None,
                  dates: DateBuckets | None = None, measured: bool = False) -> dict[str, Any]:
    conn = searcher.conn
    clauses, params = corpus_predicate(filters, selection, contract=contract)
    if confirmed_ids is not None:
        clauses.append('c.id IN (SELECT value FROM json_each(?))')
        params.append(json.dumps(confirmed_ids))
    where = ' AND '.join(clauses)
    relation, relation_params = corpus_relation(contract)
    total = int(conn.execute(f'SELECT COUNT(*) FROM {relation} WHERE {where}', (*relation_params, *params)).fetchone()[0])
    groups = (_corpus_group_counts(conn, where, params, dimensions, contract=contract, dates=dates,
                                   measured=measured) if dimensions else [])
    counted = {'total': total, 'groups': groups}
    if measured:
        # Every passage once, whatever the groups: a record in two overlapping buckets is still one record.
        (whole,) = _corpus_group_counts(conn, where, params, (), contract=contract, measured=True) or [
            {'tally': reports.Tally()}]
        counted['tally'] = whole['tally']
    if 'labels' not in include:
        return counted
    by_facet = {
        str(row[0]): int(row[1]) for row in conn.execute(
            f'SELECT ct.value, COUNT(DISTINCT c.id) FROM {relation}, json_each(label.content_types) ct '
            f'WHERE {where} GROUP BY ct.value', (*relation_params, *params),
        )
    }
    # The strict cut of the same occurrences in one pass: one count per
    # label, and the occurrences the current classifier never scored
    # under a null label.
    labels = strict_labels()
    counters: list[str] = []
    counter_params: list[Any] = []
    for facet in labels:
        strong, strong_params = strong_facet_sql(facet, **label_expressions())
        counters.append(f'SUM(CASE WHEN {strong} THEN 1 ELSE 0 END)')
        counter_params.extend(strong_params)
    scored, scored_params = scored_sql(**label_expressions())
    counters.append(f'SUM(CASE WHEN {scored} THEN 1 ELSE 0 END)')
    counter_params.extend(scored_params)
    counts = conn.execute(
        f'SELECT {", ".join(counters)} FROM {relation} WHERE {where}', (*counter_params, *relation_params, *params),
    ).fetchone()
    by_strict_facet: dict[str | None, int] = {
        facet: int(counts[index] or 0) for index, facet in enumerate(labels) if int(counts[index] or 0)
    }
    unscored = total - int(counts[len(labels)] or 0)
    if unscored:
        by_strict_facet[None] = unscored
    return {**counted, 'by_facet': by_facet, 'by_strict_facet': by_strict_facet}


def _link_report(snapshot, conn, selection, facts: list[dict[str, Any]], *,
                 deadline: float, documents=None, clock=time.monotonic) -> dict[str, Any]:
    """Citations by status and written links by what they resolve to, over
    the population's memories, current and retired alike, and its whole
    documents, reading the index through ``conn``; raises LinkCountDeadline
    past ``deadline``. A passage writes no link: its file's links count only
    when the file is selected as a whole document."""
    from daecore.memory.policy import consented_source_ids
    from daecore.server.reads.browse_links import citation_counts, written_link_counts

    memories = [fact['id'] for fact in facts]
    retired = frozenset(fact['id'] for fact in facts if not fact['current'])
    consent = snapshot.policy['consent']
    files: list[tuple[str, str]] = documents['files'] if documents is not None else []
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


def _link_counts(searcher, snapshot, selection, facts: list[dict[str, Any]], *,
                 deadline: float, documents=None,
                 clock=time.monotonic) -> tuple[dict[str, Any] | None, str | None]:
    """The links block and None, or None and the notice naming why it is
    missing: the index could not be read, or counting ran out of time. The
    block is optional, so either way every other count stays exact."""
    import logging

    from daecore.memory.canonical.errors import MemoryQueryChanged
    from daecore.retrieval.searcher import RetrievalStateChanged
    from daecore.server.reads.browse_links import LinkCountDeadline
    from daecore.storage.database import DB_ERRORS, ReadPoolRetired

    if searcher is None:
        return None, 'links_unavailable'
    try:
        # Nested inside a corpus read, this is that read's own snapshot.
        with searcher.read_snapshot(workspace_ids=selection.workspace_ids or None, include_memory=False,
                                    include_vectors=False):
            conn = searcher.conn
            store = snapshot.reader._connection() if snapshot.reader is not None else None
            if snapshot.reader is not None and not any(
                row[1] == 'canonical_memory' for row in conn.execute('PRAGMA database_list')
            ):
                snapshot.reader.attach_query_snapshot(conn, include_metadata=True)
            with sql_read_budget((store, conn)):
                report = _link_report(snapshot, conn, selection, facts, deadline=deadline,
                                      documents=documents, clock=clock)
    except (LinkCountDeadline, ReadBudgetExceeded):
        return None, 'links_incomplete'
    except (MemoryQueryChanged, ReadPoolRetired, RetrievalStateChanged, OSError, *DB_ERRORS):
        logging.getLogger(__name__).warning('link counts could not be read', exc_info=True)
        return None, 'links_unavailable'
    return report, None


def _corpus_group_counts(conn, where: str, params: list, dimensions: tuple[str, ...], *, contract: str | None = None,
                         dates: DateBuckets | None = None, measured: bool = False) -> list[dict[str, Any]]:
    """Count requested joint values on occurrences, under the existing SQL budget.

    Multi-label dimensions expand per occurrence before aggregation. Distinct
    identities prevent repeated stored labels from inflating a bucket; no
    product of marginal counts can reconstruct this correlation. A grouping
    by date is counted per local day and each day then folded into its
    buckets: a passage has one day, so the sums stay exact. ``measured``
    counts per stored size the same way and gives each bucket the tally of
    its passages' sizes.
    """
    # A passage is always current; a fact it cannot carry counts as inapplicable.
    expressions = {'id_prefix': "'corp_'", 'state': "'current'", 'origin_workspace': 'c.workspace_id',
                   'document': PASSAGE_PATH_SQL}
    relation, relation_params = corpus_relation(contract)
    joins, join_params = [], []
    if 'label' in dimensions:
        joins.append('LEFT JOIN json_each(label.content_types) loose ON 1')
        expressions['label'] = 'loose.value'
    if 'strict_label' in dimensions:
        labels = []
        for facet in CLASSIFIER_LABELS:
            strong, strong_params = strong_facet_sql(facet, **label_expressions())
            labels.append(f"CASE WHEN {strong} THEN '{facet}' END")
            join_params.extend(strong_params)
        joins.append(f"LEFT JOIN json_each(json_array({', '.join(labels)})) strong ON strong.value IS NOT NULL")
        expressions['strict_label'] = 'strong.value'
    # A value SQL groups by as stored and Python then places in its buckets: a day, or a size.
    folds = {'size': lambda value: [bucket('size', int(value))]}
    expressions['size'] = PASSAGE_SIZE_SQL
    by_date = any(dimension in DATE_DIMENSIONS for dimension in dimensions)
    if by_date:
        expressions.update(dict.fromkeys(DATE_DIMENSIONS, dates.sql('c')))
        folds.update({dimension: (lambda value, dimension=dimension: dates.keys(
            dimension, None if value is None else date.fromisoformat(value))) for dimension in DATE_DIMENSIONS})
    selected = [expressions.get(dimension, f"'{INAPPLICABLE}'") for dimension in dimensions]
    selected += [PASSAGE_SIZE_SQL] if measured else []
    columns = ', '.join(str(index + 1) for index in range(len(selected)))
    with dates.reading(conn) if by_date else nullcontext():
        rows = conn.execute(
            f"SELECT {', '.join([*selected, 'COUNT(DISTINCT c.id)'])} FROM {relation} "
            f"{' '.join(joins)} WHERE {where}" + (f' GROUP BY {columns}' if selected else ''),
            (*relation_params, *join_params, *params),
        ).fetchall()
    counted: Counter[tuple] = Counter()
    tallies: dict[tuple, reports.Tally] = {}
    for row in rows:
        check_read_budget()
        *grouped, records = tuple(row)
        size = grouped.pop() if measured else None
        values = [folds[dimension](value) if dimension in folds else [value]
                  for dimension, value in zip(dimensions, grouped, strict=True)]
        for key in product(*values):
            counted[key] += int(records)
            if measured and records:
                tallies.setdefault(key, reports.Tally()).add(int(size), int(records))
    return [{'key': dict(zip(dimensions, key, strict=True)), 'records': records,
             **({'tally': tallies.get(key, reports.Tally())} if measured else {})}
            for key, records in counted.items()]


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

    @property
    def totals(self) -> dict[str, int]:
        if self.unit == 'links':
            # A passage writes no link, so link conditions never read passages.
            owned = sum(len(fact['link_rows']) for fact in self.facts if fact['type'] == 'owned')
            imported = sum(len(fact['link_rows']) for fact in self.facts if fact['type'] == 'imported')
            totals = {'links': owned + imported, 'mem_': owned, 'imp_': imported}
            if self.documents is not None:
                totals[DOCUMENT] = self.documents['total']
                totals['links'] += self.documents['total']
            return totals
        corpus = self.corpus['total'] if self.corpus else 0
        owned = sum(1 for fact in self.facts if fact['type'] == 'owned')
        imported = sum(1 for fact in self.facts if fact['type'] == 'imported')
        totals = {'records': len(self.facts) + corpus, 'mem_': owned, 'imp_': imported, 'corp_': corpus}
        if self.documents is not None:
            totals[DOCUMENT] = self.documents['total']
            totals['records'] += self.documents['total']
        return totals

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
                      if DATE_DIMENSIONS & set(request.group) else None)
        self.count = _Count([], {}, None, None, True, None, unit=request.rows)

    def _availability(self):
        # Priority is part of the result when more than one lane is unavailable.
        reasons = {
            'memory_store_unavailable': 'the memory store could not be opened',
            'corpus_index_unavailable': (
                'the source index could not be opened; count memory alone with id_prefix mem_ and imp_'),
            'corpus_workspace_unresolved': (
                'this directory resolves to no workspace, so no source passages were counted; '
                'name a workspace, or count memory alone with id_prefix mem_ and imp_'),
        }
        for code, reason in reasons.items():
            if code in self.snapshot.degradations:
                self.count.complete, self.count.reason = False, reason
                return

    def _memory(self):
        snapshot, count = self.snapshot, self.count
        if not count.complete or snapshot.reader is None or not self.filters.wants_memory:
            return
        count.facts, count.complete, count.reason = _record_facts(
            snapshot.reader, self.filters, consent=snapshot.policy['consent'], now_text=self.now_text,
            budget_deadline=self.deadline, include=self.include, dimensions=self.group_by,
            link_read=snapshot.link_read(self.filters, self.selection, split=self.split), clock=self.clock,
            name_read=snapshot.name_read(self.filters, grouped='named_file' in self.group_by),
            contract=snapshot.label_contract, dates=self.dates, measured=self.measured, link_rows=self.link_rows,
        )

    def _attribution(self):
        count = self.count
        needs_contributions = 'attribution' in self.include or any(
            dimension.startswith(('creator_', 'contributor_')) for dimension in self.group_by
        )
        if self.snapshot.reader is None or not count.facts or not count.complete or not needs_contributions:
            return
        count.contributions, count.complete, count.reason = _contributions(
            self.snapshot.reader, {fact['id'] for fact in count.facts}, budget_deadline=self.deadline,
            include_contributors=bool(set(self.group_by) & _CONTRIBUTOR_DIMENSIONS), filters=self.filters,
            clock=self.clock,
        )

    def _corpus(self):
        snapshot, count = self.snapshot, self.count
        if not count.complete or snapshot.searcher is None or not self.filters.wants_corpus:
            return
        if self.filters.query:
            count.confirmed_ids = _confirmed_corpus(
                snapshot.searcher, self.selection, self.filters, deadline=self.deadline,
                clock=self.clock, contract=snapshot.label_contract,
            )
        count.corpus = _corpus_facts(
            snapshot.searcher, self.selection, self.filters,
            () if 'named_file' in self.group_by else self.group_by, include=self.include,
            confirmed_ids=count.confirmed_ids, contract=snapshot.label_contract, dates=self.dates,
            measured=self.measured is not None,
        )
        if 'named_file' in self.group_by and count.corpus is not None:
            count.corpus['groups'] = []

    def _documents(self):
        snapshot, count = self.snapshot, self.count
        if not count.complete or snapshot.searcher is None or not self.filters.wants_documents:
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
        snapshot, count = self.snapshot, self.count
        self._availability()
        try:
            with sql_read_budget((snapshot.reader._connection() if snapshot.reader else None,
                                  snapshot.searcher.conn if snapshot.searcher else None)):
                self._memory()
                self._attribution()
                self._corpus()
                self._documents()
        except ReadBudgetExceeded:
            count.complete, count.reason = False, 'the aggregate exceeded its time budget'
        else:
            # SQL handlers stop statements only; work after them can still exceed the deadline.
            if count.complete and self.clock() >= self.deadline:
                count.complete, count.reason = False, 'the aggregate exceeded its time budget'
        return count


def count_population(snapshot, request: Request, selection, *, now_text: str, deadline: float,
                     clock: Callable[[], float] = time.monotonic) -> _Count:
    """Gather the facts ``request`` selects, groups and reports on, before the deadline.

    ``request`` is the one this read's instant answers (:meth:`Request.at`).
    An unavailable lane is never counted as empty.
    """
    return _PopulationCounter(snapshot, request, selection, now_text=now_text, deadline=deadline, clock=clock).read()


def _confirmed_corpus(searcher, selection, filters, *, deadline, clock, contract: str | None = None):
    """Confirm once; every aggregate and the link-file population use these ids."""
    from daecore.storage.index.payloads import hydrate_text_rows

    membership = searcher.exact_membership(filters.query)
    confirmed = []
    after = None
    with TextMatcher() as matcher:
        while True:
            if clock() >= deadline:
                raise ReadBudgetExceeded
            rows = corpus_rows(searcher, selection, filters, order='oldest_first', after=after,
                                limit=100, membership=membership, contract=contract)
            for row in hydrate_text_rows(searcher.conn, rows):
                if clock() >= deadline:
                    raise ReadBudgetExceeded
                if matcher.matches(filters.query, passage_body(row)):
                    confirmed.append(str(row['id']))
                after = str(row['recorded_key']), str(row['id'])
            if len(rows) < 100:
                return confirmed


def _stats_result(snapshot, filters, selection, count, *, group_by, include, deadline, clock, measure=None):
    result: dict[str, Any] = {
        'population': {'state': filters.state, 'id_prefix': list(filters.lanes),
                       'workspaces': list(selection.workspace_ids), 'where': plain_filter(filters.public)},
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
        measures = reports.measurements(count, include=include, group_by=group_by, links=None, measure=measure)
    except ReadBudgetExceeded:
        result.update(complete=False, reason='the aggregate exceeded its time budget')
    else:
        if clock() >= deadline:
            result.update(complete=False, reason='the aggregate exceeded its time budget')
        else:
            result.update(measures)
    return result


def fetch_stats(request: Request, *, sources: Sources,
                cursor: str | None = None,
                limits: StatsLimits = DEFAULT_STATS_LIMITS,
                clock: Callable[[], float] = time.monotonic) -> CompleteStatsRead | IncompleteStatsRead:
    """Exact counts over the eligible population, plus its groups and reports."""
    from daecore.memory.canonical.errors import MemoryQueryChanged
    from daecore.retrieval.searcher import RetrievalStateChanged
    from daecore.storage.database import ReadPoolRetired

    selection = sources.selection
    filters, group_by, include = request.where, request.group, request.reports
    decoded = decode_cursor(cursor, kind='stats_groups', frozen_time=True)
    binding = digest([plain_filter(filters.public), list(group_by), sorted(include), list(selection.workspace_ids),
                      list(request.measure or ()), request.rows])
    offset = 0
    if decoded is not None:
        if not group_by or decoded['request'] != binding:
            raise PageError('invalid_cursor', 'the cursor belongs to a different query or workspace; restart without it')
        position = decoded['after']
        if position[1] != 'groups' or not position[0].isascii() or not position[0].isdecimal():
            raise PageError('invalid_cursor', 'invalid group continuation')
        offset = int(position[0])
        if offset < 1 or offset.bit_length() > 63:
            raise PageError('invalid_cursor', 'invalid group continuation')
    now_text = decoded['now'] if decoded else read_instant()
    needs = Needs(corpus=filters.wants_sources, memory=filters.wants_memory,
                  links=filters.links is not None or request.link_split is not None,
                  labels=requires_labels(filters) or bool(set(include) & {'classification', 'labels'})
                         or bool(set(group_by) & {'label', 'strict_label'}),
                  support='links' in include, withdrawals_only=True,
                  names=filters.wants_memory and (filters.named_file is not None or 'named_file' in group_by))
    budget = current_read_budget()
    deadline = budget.stop

    def count_snapshot(snapshot, _stack):
        if decoded is not None and decoded['state'] != snapshot.state:
            raise PageError('cursor_stale', 'data or access changed; restart the groups without a cursor')
        asked = request.at(now_text)
        count = count_population(snapshot, asked, selection, now_text=now_text, deadline=deadline, clock=clock)
        result = _stats_result(snapshot, asked.where, selection, count, group_by=group_by, include=include,
                               deadline=deadline, clock=clock, measure=request.measure)
        # Links can read the declared index even for a memory-only population.
        # Exhausting the remaining time omits only this optional report.
        if result['complete'] and 'links' in include:
            links, missing = _link_counts(
                sources.searcher, snapshot, selection, count.facts, deadline=deadline,
                documents=count.documents, clock=clock,
            )
            if missing is not None:
                snapshot.degradations.append(missing)
            else:
                result['links'] = links
        if result['complete'] and 'groups' in result:
            groups = result['groups']
            total = len(groups['buckets'])
            if offset > total:
                raise PageError('cursor_stale', 'the group population changed; restart without a cursor')
            result['_group_page'] = {'request': binding, 'state': snapshot.state, 'now': now_text,
                                     'offset': offset, 'total': total}
            groups['buckets'] = groups['buckets'][offset:offset + limits.groups]
            if continuation := group_cursor(result['_group_page'], len(groups['buckets'])):
                result['cursor'] = continuation
        return result

    try:
        return read_snapshot(sources, needs, count_snapshot, may_retry=lambda: clock() < deadline)
    except ReadBudgetExceeded:
        return {
            'population': {'state': filters.state, 'id_prefix': list(filters.lanes),
                           'workspaces': list(selection.workspace_ids), 'where': plain_filter(filters.public)},
            'unit': request.rows, 'snapshot': {'memory_store_revision': None, 'index_revision': None},
            'complete': False, 'reason': 'the aggregate exceeded its time budget', 'degradations': [],
        }
    except (MemoryQueryChanged, RetrievalStateChanged) as exc:
        raise PageError('snapshot_changed', 'metadata changed during the aggregate; retry') from exc
    except ReadPoolRetired as exc:
        raise PageError('retrieval_changed', str(exc)) from exc
