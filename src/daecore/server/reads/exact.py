"""Exact eligible populations, bounded chronological pages and complete statistics."""
from __future__ import annotations

import json
import time
from collections import Counter
from collections.abc import Callable
from contextlib import ExitStack, closing, contextmanager, nullcontext
from dataclasses import dataclass, field, fields, replace
from typing import Any, Literal, NotRequired, TypedDict

from daecore import file_probe, read_posture
from daecore.documents.excerpts import unframed_text
from daecore.memory.canonical.query_projection import (
    padded_time_sql,
    records_phrase_query,
    records_word_query,
)
from daecore.memory.filtering import (
    EVENT_TYPE_ACTION,
    FACETS,
    Filters,
    label_expressions,
    label_filter_sql,
    plain_filter,
    requires_labels,
    scored_sql,
    strong_facet_sql,
)
from daecore.memory.records.authoring import model_key
from daecore.memory.records.origin_rights import HEADER_LENGTH_KEY, recorded_time
from daecore.memory.records.schema import workspace_origins
from daecore.retrieval.presentation import evidence_roles
from daecore.server.reads.attribution import read_creators
from daecore.server.reads.dating import (
    STORED_BASIS_SQL,
    dated_sql,
    day_placement,
    passage_basis,
    sort_key_sql,
)
from daecore.server.reads.pagination import (
    PageError,
    access_binding,
    decode_cursor,
    digest,
    encode_cursor,
)
from daecore.storage.index.search_atoms import day_position
from daecore.storage.index.text_match import (
    CompiledQuery,
    MatchSpan,
    TextMatcher,
)
from daecore.time_utils import UTC_CALENDAR, Calendar, sortable_time

STATS_PROGRESS_OPS = 1_000
ORDERS = ('newest_first', 'oldest_first')
# Contribution actions name the retained event types they stand for.
GROUP_DIMENSIONS = (
    'id_prefix', 'creator_client', 'creator_model', 'contributor_client',
    'contributor_model', 'contributor_action', 'source_provider', 'facet',
    'strict_facet', 'lifecycle', 'tier', 'origin_workspace',
)
GROUP_DIMENSIONS_MAX = 2
# A memory fact's kind, as the id prefix agents see.
_FACT_PREFIXES = {'owned': 'mem_', 'imported': 'imp_'}
_CONTRIBUTOR_DIMENSIONS = frozenset({'contributor_client', 'contributor_model', 'contributor_action'})
_INAPPLICABLE = 'inapplicable'


def compile_group_by(raw: Any) -> tuple[str, ...]:
    if raw is None:
        return ()
    if isinstance(raw, str):
        raw = [raw]
    if (
        not isinstance(raw, list) or not raw
        or any(dimension not in GROUP_DIMENSIONS for dimension in raw)
        or len(set(raw)) != len(raw)
    ):
        raise PageError('invalid_group', 'group_by must name distinct dimensions from ' + ', '.join(GROUP_DIMENSIONS))
    if len(raw) > GROUP_DIMENSIONS_MAX:
        raise PageError('group_cardinality', f'group_by accepts at most {GROUP_DIMENSIONS_MAX} dimensions')
    return tuple(raw)


@dataclass(frozen=True)
class ExactRequest:
    population: Filters
    order: Literal['newest_first', 'oldest_first']

    def __post_init__(self):
        if self.order not in ORDERS:
            raise PageError('invalid_request', 'order must be newest_first or oldest_first')


@dataclass(frozen=True)
class PageLimits:
    max_positions: int = 20
    ordinary_confirmations: int = 200
    identifier_confirmations: int = 1_000

    def __post_init__(self):
        if type(self.max_positions) is not int or not 1 <= self.max_positions <= 20:
            raise ValueError('max_positions must be between 1 and 20')
        if any(type(value) is not int or value < 2
               for value in (self.ordinary_confirmations, self.identifier_confirmations)):
            raise ValueError('confirmation limits must reserve at least one attempt per lane')


DEFAULT_PAGE_LIMITS = PageLimits()


@dataclass(frozen=True, order=True)
class Position:
    sort_at: str
    id: str


@dataclass(frozen=True)
class Omission:
    position: Position
    code: str


@dataclass(frozen=True)
class ScanWork:
    memory_confirmations: int
    corpus_confirmations: int
    budget_exhausted: bool


@dataclass(frozen=True)
class Creator:
    client: str | None
    model: str | None


@dataclass(frozen=True)
class RecordFacts:
    """Detached facts shared by the two projections, never mutable SQL rows."""
    kind: Literal['owned_memory', 'source_projection']
    recorded_at: str | None
    time_basis: str
    time_precision: str
    current: bool
    roles: tuple[str, ...] | None
    content_types: tuple[str, ...] | None
    workspace_id: str | None = None
    source_path: str | None = None
    section_path: str | None = None
    source_provider: str | None = None
    created_by: Creator | None = None
    classification: str | None = None
    citations: int | None = None
    lifecycle: str | None = None
    tier: str | None = None
    archived: bool = False
    invalid_at: str | None = None
    memory_revision: str | None = None
    memory_facts: dict | None = None


@dataclass(frozen=True)
class ExactMatch:
    id: str
    position: Position
    body: str
    first_span: MatchSpan | None
    facts: RecordFacts


@dataclass(frozen=True)
class _Continuation:
    request: str
    state: str
    kind: str
    now: str | None
    resume: Position | None


@dataclass(frozen=True)
class ExactPrefix:
    request: ExactRequest
    workspace_ids: tuple[str, ...]
    matches: tuple[ExactMatch, ...]
    positions: tuple[Position, ...]
    omissions: tuple[Omission, ...]
    degradations: tuple[str, ...]
    _continuation: _Continuation = field(repr=False)
    totals: dict | None = None

    def population(self) -> dict:
        filters = self.request.population
        return {'state': filters.state, 'id_prefix': list(filters.lanes),
                'workspaces': list(self.workspace_ids), 'filters': plain_filter(filters.public)}


@dataclass(frozen=True)
class ExactPage:
    request: ExactRequest
    workspace_ids: tuple[str, ...]
    matches: tuple[ExactMatch, ...]
    positions: tuple[Position, ...]
    omissions: tuple[Omission, ...]
    degradations: tuple[str, ...]
    work: ScanWork
    _continuation: _Continuation = field(repr=False)
    # The whole population's exact counts from this page's snapshot, when asked.
    totals: dict | None = None

    def prefix(self, count: int | None = None) -> ExactPrefix:
        count = len(self.matches) if count is None else count
        if type(count) is not int or not 0 <= count <= len(self.matches):
            raise ValueError('prefix count must select available matches')
        if count == 0 and self.matches:
            raise ValueError('a nonempty page cannot deliver zero matches')
        full = count == len(self.matches)
        resume = self._continuation.resume if full else self.matches[count - 1].position
        positions = self.positions if full else tuple(
            position for position in self.positions if _within(position, resume, self.request.order))
        omissions = tuple(item for item in self.omissions if item.position in positions)
        codes = tuple(dict.fromkeys((*self.degradations, *(item.code for item in omissions))))
        return ExactPrefix(self.request, self.workspace_ids, self.matches[:count], positions, omissions,
                           codes, replace(self._continuation, resume=resume), self.totals)


def continuation_for(prefix: ExactPrefix) -> str | None:
    binding = prefix._continuation
    if binding.resume is None:
        return None
    return encode_cursor(binding.request, binding.state, [binding.resume.sort_at, binding.resume.id],
                         kind=binding.kind, now=binding.now)


def _within(position: Position, frontier: Position, order: str) -> bool:
    return position >= frontier if order == 'newest_first' else position <= frontier


def _fts_query(query: CompiledQuery) -> str:
    if query.mode == 'phrase' and not query.has_identifiers:
        return records_phrase_query(' '.join(word for part in query.parts for word in part.words))
    return ' OR '.join('(' + records_word_query(group, every=True) + ')' for group in query.candidate_groups)


def _memory_match(row, *, reader, creators, contract, labels_readable, now_text, matcher, query, memory_read):
    from daecore.memory.canonical.errors import MemoryStoreIntegrityError
    from daecore.memory.evidence_inspection import classification_state
    from daecore.memory.records.origin_rights import mirrored_header_length
    from daecore.memory.records.schema import revision_is_current
    from daecore.time_utils import format_time

    position = Position(str(row['recorded_key']), str(row['id']))
    try:
        observation = reader.observe_record(position.id)
    except MemoryStoreIntegrityError:
        observation = None
    if observation is None:
        return Omission(position, 'memory_record_unreadable')
    record = observation.record
    body = unframed_text(record.content, mirrored_header_length(record))
    span = matcher.first_span(query, body) if query else None
    if query is not None and span is None:
        return None
    owned = str(row['origin']) == 'authored'
    roles = evidence_roles({'facet_posteriors': json.loads(row['facet_posteriors']) if row['facet_posteriors'] else None,
                            'classifier_version': row['classifier_version'], 'tau_version': row['tau_version']})
    creator = creators.get(position.id)
    lifecycle, tier = _lifecycle_and_tier(row, owned=owned, now_text=now_text)
    recorded_at, time_basis = recorded_time(record.origin, record.created_at, record.metadata)
    facts = RecordFacts(
        kind='owned_memory' if owned else 'source_projection', recorded_at=recorded_at,
        time_basis=time_basis, time_precision='instant',
        current=revision_is_current(invalid_at=row['invalid_at'], superseded_by=row['superseded_by'],
                                    pending_winner_for=row['pending_winner_for']),
        roles=tuple(roles) if roles is not None else None,
        content_types=tuple(json.loads(row['content_types'])) if row['content_types'] else None,
        workspace_id=row['workspace_id'], source_provider=row['source_provider'] if not owned else None,
        created_by=Creator(creator.get('client'), creator.get('model')) if creator else None,
        classification=(classification_state(contract=contract, labeled=row['label_input_digest'] is not None).value
                        if labels_readable else None),
        citations=int(row['citation_count'] or 0) if owned else None,
        lifecycle=lifecycle if owned else None, tier=tier if owned else None,
        invalid_at=format_time(record.invalid_at) if record.invalid_at else None,
        memory_revision=observation.memory_revision,
        memory_facts=memory_read.facts(observation),
    )
    return ExactMatch(position.id, position, body, span, facts)


def _passage_body(row) -> str:
    """A passage's own words: its parser frame is never searched."""
    from daecore.retrieval.context_composer import passage_body

    return passage_body({'text': row['content'], 'header_length': row['header_length']})


def _corpus_match(row, *, contract, labels_readable, matcher, query):
    from daecore.memory.evidence_inspection import classification_state

    body = _passage_body(row)
    span = matcher.first_span(query, body) if query else None
    if query is not None and span is None:
        return None
    position = Position(str(row['recorded_key']), str(row['id']))
    roles = evidence_roles({**row, 'facet_posteriors': json.loads(row['facet_posteriors']) if row['facet_posteriors'] else None})
    types = row.get('content_types')
    facts = RecordFacts(
        kind='source_projection', recorded_at=row['timeline_at'],
        time_basis=passage_basis(row['timeline_basis'], row['stored_basis']),
        time_precision=row['timeline_precision'], current=True,
        roles=tuple(roles) if roles is not None else None,
        content_types=tuple(json.loads(types)) if types else None,
        classification=(classification_state(contract=contract, labeled=row['label_input_digest'] is not None).value
                        if labels_readable else None),
        workspace_id=row['workspace_id'], source_path=row['source_path'], section_path=row['section_path'],
        source_provider=row['source'], archived=row['corpus_state'] == 'sealed',
    )
    return ExactMatch(position.id, position, body, span, facts)


class _Lane:
    # The first read asks for the open positions alone. Each read orders the
    # lane's whole candidate set, so a lane whose matches are sparse then reads
    # in growing batches instead of one result slot at a time.
    LARGEST_BATCH = 400

    def __init__(self, name, fetch, project, after, *, positions, confirming):
        self.name, self.fetch, self.project = name, fetch, project
        self.after = after
        self.position_limit, self.confirming = positions, confirming
        self.entries: list[ExactMatch | Omission] = []
        self.exhausted = False
        self.confirmations = 0
        self.batch = positions

    def scan(self, allowance):
        examined = 0
        while not self.exhausted and len(self.entries) < self.position_limit and examined < allowance:
            size = min(self.batch, allowance - examined)
            rows = self.fetch(self.after, size)
            consumed = 0
            for row, entry in self.project(rows):
                consumed += 1
                self.after = Position(str(row['recorded_key']), str(row['id']))
                if entry is not None:
                    self.entries.append(entry)
                    if len(self.entries) >= self.position_limit:
                        # Rows past the last needed position stay unread for the next page.
                        break
            examined += consumed
            # Only a batch read to its end can show that the lane holds no more rows.
            self.exhausted = consumed == len(rows) and len(rows) < size
            self.batch = min(self.batch * 2, self.LARGEST_BATCH)
        if self.confirming:
            self.confirmations += examined
        return examined


def read_exact_page(request: ExactRequest, *, searcher, memory_backend, selection, policy_snapshot,
                    cursor: str | None = None, limits: PageLimits = DEFAULT_PAGE_LIMITS,
                    count_totals: bool = False, calendar: Calendar = UTC_CALENDAR) -> ExactPage:
    """One detached page at the common confirmed frontier of all active lanes.

    ``count_totals`` also counts the whole population in the same snapshot and
    clock, with fetch_stats' engine: exact counts, or why there are none. A
    passage dated only by its day sorts at its midnight in ``calendar``.
    """
    from daecore.memory.canonical.errors import MemoryQueryChanged
    from daecore.retrieval.searcher import RetrievalStateChanged
    from daecore.storage.database import ReadPoolUnavailable
    from daecore.storage.index.payloads import hydrate_text_rows

    filters = request.population
    predicates = {item.name: plain_filter(getattr(filters, item.name)) for item in fields(filters)
                  if item.name not in ('public', 'query', 'recorded', 'contributed')}
    predicates['query'] = [filters.query.text, filters.query.mode] if filters.query else None
    # A date selection binds by its dates and spans: around a skipped day or a
    # clamped range, different dates can share the same outer bounds.
    for name in ('recorded', 'contributed'):
        dates = getattr(filters, name)
        predicates[name] = None if dates is None else [
            [None if day is None else day.isoformat() for day in dates.days], plain_filter(dates.spans)]
    binding = digest([predicates, request.order, selection.workspace_ids])
    decoded = decode_cursor(cursor, kind='browse', frozen_time=True, undated=True)
    if decoded and decoded['request'] != binding:
        raise PageError('invalid_cursor',
                        'the cursor belongs to a different query, filters, order or workspace; restart without it')
    after = Position(*decoded['after']) if decoded else None
    query = filters.query
    capacity = limits.identifier_confirmations if query and query.has_identifiers else limits.ordinary_confirmations
    # One position past the page shows whether another page follows.
    positions = limits.max_positions + 1
    try:
        with ExitStack() as stack:
            snapshot = _Snapshot(searcher=searcher, memory_backend=memory_backend, selection=selection,
                                 policy_snapshot=policy_snapshot, stack=stack, wants_memory=filters.wants_memory,
                                 wants_corpus=filters.wants_corpus, wants_links=filters.links is not None,
                                 needs_labels=requires_labels(filters), wants_support=True)
            if decoded and decoded['state'] != snapshot.state:
                raise PageError('cursor_stale', 'data or access changed; restart without a cursor')
            now_text = decoded['now'] if decoded else _now_text()
            matcher = stack.enter_context(TextMatcher()) if query else None
            lanes = []
            if snapshot.reader is not None and filters.wants_memory:
                from daecore.memory.policy import record_is_consented
                from daecore.memory.read_facts import MemoryRead
                from daecore.server.reads.links import support_view

                memory_read = MemoryRead(snapshot.reader, citations=support_view(
                    snapshot.searcher.conn if snapshot.searcher is not None else None,
                    selection.workspace_ids, snapshot.policy),
                    admit=lambda record: record_is_consented(record, snapshot.policy['consent']))
                link_read = snapshot.link_read(filters, selection)

                def memory_fetch(position, size):
                    return _memory_rows(snapshot.reader, filters, consent=snapshot.policy['consent'],
                                        now_text=now_text, order=request.order,
                                        after=(position.sort_at, position.id) if position else None, limit=size,
                                        link_read=link_read, contract=snapshot.label_contract).fetchall()

                def memory_project(rows):
                    ids = [str(row['id']) for row in rows]
                    creators = read_creators(snapshot.reader, ids)
                    for row in rows:
                        yield row, _memory_match(row, reader=snapshot.reader, creators=creators, contract=snapshot.contract,
                                                  labels_readable=snapshot.labels_readable, now_text=now_text,
                                                  matcher=matcher, query=query, memory_read=memory_read)

                lanes.append(_Lane('memory', memory_fetch, memory_project, after,
                                   positions=positions, confirming=query is not None))
            if snapshot.searcher is not None and filters.wants_corpus:
                membership = snapshot.searcher.exact_membership(query) if query else None

                def corpus_fetch(position, size):
                    return _corpus_rows(snapshot.searcher, selection, filters, order=request.order,
                                        after=(position.sort_at, position.id) if position else None,
                                        limit=size, membership=membership, calendar=calendar,
                                        contract=snapshot.label_contract)

                def corpus_project(rows):
                    # Text is read as rows are consumed, so a scan that stops
                    # early reads little past its last position.
                    for start in range(0, len(rows), positions):
                        for row in hydrate_text_rows(snapshot.searcher.conn, rows[start:start + positions]):
                            yield row, _corpus_match(row, contract=snapshot.contract,
                                                     labels_readable=snapshot.labels_readable, matcher=matcher, query=query)

                lanes.append(_Lane('corpus', corpus_fetch, corpus_project, after,
                                   positions=positions, confirming=query is not None))
            remaining = capacity
            for index, lane in enumerate(lanes):
                allowance = remaining // (len(lanes) - index) if query else positions
                examined = lane.scan(allowance)
                if query:
                    remaining -= examined
            if query:
                for lane in lanes:
                    remaining -= lane.scan(remaining)
            totals = None
            if count_totals:
                counted = _count(snapshot, filters, selection, now_text=now_text,
                                 deadline=time.monotonic() + DEFAULT_STATS_LIMITS.seconds)
                totals = counted.totals if counted.complete else {'complete': False, 'reason': counted.reason}
            snapshot.recheck()
        unfinished = [lane.after for lane in lanes if not lane.exhausted]
        frontier = ((max(unfinished) if request.order == 'newest_first' else min(unfinished))
                    if unfinished else None)
        entries = sorted((entry for lane in lanes for entry in lane.entries
                          if frontier is None or _within(entry.position, frontier, request.order)),
                         key=lambda entry: entry.position, reverse=request.order == 'newest_first')
        shown = entries[:limits.max_positions]
        resume = shown[-1].position if len(entries) > limits.max_positions else frontier
        work = ScanWork(*(next((lane.confirmations for lane in lanes if lane.name == name), 0)
                          for name in ('memory', 'corpus')), bool(query and remaining == 0 and unfinished))
        return ExactPage(request, tuple(selection.workspace_ids),
                         tuple(entry for entry in shown if isinstance(entry, ExactMatch)),
                         tuple(entry.position for entry in shown),
                         tuple(entry for entry in shown if isinstance(entry, Omission)),
                         tuple(snapshot.degradations), work,
                         _Continuation(binding, snapshot.state, 'browse', now_text, resume), totals)
    except (MemoryQueryChanged, RetrievalStateChanged) as exc:
        raise PageError('cursor_stale', 'data changed during the read; restart without a cursor') from exc
    except ReadPoolUnavailable as exc:
        raise PageError('retrieval_busy', str(exc)) from exc


# --------------------------------------------------------------------------
# Memory lane: records joined to their eligibility projection
# --------------------------------------------------------------------------


def _label_columns(contract: str | None, *, alias: str = 'label') -> str:
    fields = {'input_digest': 'label_input_digest', 'content_types': 'content_types',
              'posteriors': 'facet_posteriors', 'classifier_version': 'classifier_version',
              'tau_version': 'tau_version'}
    return ', '.join(f"{alias + '.' + column if contract is not None else 'NULL'} AS {name}"
                     for column, name in fields.items())


def _label_join(input_expr: str, contract: str | None, *, database: str) -> tuple[str, list[Any]]:
    if contract is None:
        return '', []
    return (f' LEFT JOIN {database}.facet_labels label '
            f'ON label.input_digest = {input_expr} AND label.contract = ?', [contract])


def _corpus_relation(contract: str | None, *, membership: bytes | None = None) -> tuple[str, list[Any]]:
    relation = ('search_occurrences c' if membership is None else
                'daecore_matches(?) m CROSS JOIN search_occurrences c ON c.atom_id=m.atom_id')
    params = [] if membership is None else [membership]
    if contract is not None:
        relation += ' JOIN chunks ch ON ch.id = c.id'
        join, values = _label_join('ch.classifier_input_digest', contract, database='canonical_memory')
        relation += join
        params.extend(values)
    return relation, params


def _memory_predicate(filters: Filters, *, consent: dict, now_text: str,
                      database: str = 'main', link_scopes=(), link_roots=None, contract: str | None = None) -> tuple[str, list[Any]]:
    from daecore.memory.filtering import memory_filter_sql
    from daecore.memory.policy import canonical_selection_sql

    eligibility, eligible_params = canonical_selection_sql(consent, database=database)
    selected, params = memory_filter_sql(filters, now_text=now_text, database=database, contract=contract)
    clauses = [f'({eligibility})', selected]
    params = [*eligible_params, *params]
    if filters.links is not None:
        from daecore.server.reads.browse_links import links_sql

        linked, linked_params = links_sql(filters.links, consent=consent, scopes=link_scopes, roots=link_roots or {})
        clauses.append(linked)
        params.extend(linked_params)
    return ' AND '.join(clauses), params


_RECORDED_KEY = 'r.timeline_at'
# A record's stored words, their revision binding and its mirrored frame, read
# without decoding the whole payload. A payload naming another record or other
# words is unreadable, as the page reader finds it; the frame's JSON type keeps
# a non-integer value malformed.
_STORED_BODY = (
    "rec.content AS stored_content, "
    "coalesce(json_extract(rec.payload, '$.id') = rec.id "
    "AND json_extract(rec.payload, '$.content') = rec.content, 0) AS stored_readable, "
    "json_extract(rec.payload, '$.correction_revision_identity') AS stored_revision, "
    f"json_type(rec.payload, '$.metadata.{HEADER_LENGTH_KEY}') AS frame_type, "
    f"json_extract(rec.payload, '$.metadata.{HEADER_LENGTH_KEY}') AS frame_value, "
)
_JSON_CONSTANTS = {'true': True, 'false': False, 'null': None}
_MEMORY_COLUMNS = (
    f"rec.id, rec.origin, rec.origin_subtype, rec.created_at, {_RECORDED_KEY} AS recorded_key, "
    "rec.invalid_at, rec.superseded_by, rec.pending_winner_for, "
    f"{padded_time_sql('rec.dormant_at')} AS dormant_at, rec.tier_mode, "
    f"{padded_time_sql('rec.auto_long_until')} AS auto_long_until, "
    "json_extract(rec.payload, '$.workspace_id') AS workspace_id, "
    "json_extract(rec.payload, '$.metadata.corroboration_origins') AS corroboration_origins, "
    "json_extract(rec.payload, '$.metadata._daecore_source_kind') AS source_provider"
)


def _memory_rows(reader, filters: Filters, *, consent: dict, now_text: str, order: str,
                 after: tuple[str, str] | None, limit: int | None, include_payload: bool = False,
                 include_body: bool = False, include_citations: bool = True, link_read=None, contract: str | None = None):
    if filters.links is not None and link_read is None:
        raise ValueError('a links filter requires the paired index and canonical snapshot')
    conn, scopes, roots = link_read if link_read is not None else (reader._connection(), (), {})
    database = 'canonical_memory' if link_read is not None else 'main'
    predicate, params = _memory_predicate(filters, consent=consent, now_text=now_text,
                                          database=database, link_scopes=scopes, link_roots=roots, contract=contract)
    direction = 'DESC' if order == 'newest_first' else 'ASC'
    if after is not None:
        comparison = '<' if direction == 'DESC' else '>'
        predicate += f' AND ({_RECORDED_KEY}, r.id) {comparison} (?, ?)'
        params.extend(after)
    # Chronology pages seek the time index. A phrase supplies its own small
    # candidate set, so make rowid lookups drive that query instead of scanning
    # the chronology and probing the text index once per unrelated record.
    if filters.query is not None and all(filters.query.candidate_groups):
        # Match the same normalized word sequence that the body was indexed
        # with. CROSS JOIN keeps selective text hits as the outer loop even
        # before SQLite has collected statistics for a newly built store.
        relation = (f'{database}.records_fts CROSS JOIN {database}.record_queries r ON r.rowid = records_fts.rowid '
                    f'CROSS JOIN {database}.records rec ON rec.id = r.id')
        predicate = 'records_fts MATCH ? AND ' + predicate
        params.insert(0, _fts_query(filters.query))
    else:
        relation = (f'{database}.record_queries r INDEXED BY idx_records_timeline '
                    f'CROSS JOIN {database}.records rec ON r.id = rec.id')
    bound = ''
    if limit is not None:
        bound = ' LIMIT ?'
        params.append(limit)
    # Text hits arrive unordered, so the page is chosen by its keys alone and
    # only its rows read their JSON columns. Bounding both orderings keeps each
    # sort to the page's rows.
    citations = ", (SELECT COUNT(*) FROM json_each(rec.payload, '$.citations')) AS citation_count" if include_citations else ''
    label_join, label_params = _label_join('rec.classifier_input_digest', contract, database=database)
    params.extend(label_params)
    if limit is not None:
        params.append(limit)
    sql = (
        f'WITH page AS MATERIALIZED (SELECT r.id, {_RECORDED_KEY} AS recorded_key FROM {relation} '
        f'WHERE {predicate} ORDER BY recorded_key {direction}, r.id {direction}{bound}) '
        f'SELECT {"rec.payload, " if include_payload else ""}{_STORED_BODY if include_body else ""}'
        f'{_MEMORY_COLUMNS}, {_label_columns(contract)}{citations} '
        f'FROM page CROSS JOIN {database}.record_queries r ON r.id = page.id '
        f'CROSS JOIN {database}.records rec ON rec.id = page.id {label_join} '
        f'ORDER BY page.recorded_key {direction}, page.id {direction}{bound}'
    )
    return conn.execute(sql, tuple(params))


def _stored_body(row) -> str | None:
    """A memory's own words from its stored content, or None when they cannot be trusted.

    Counting reads only what decides membership: the stored words, bound to the
    record as record validation binds them, and the mirrored frame. An owned
    identity derives from its words; an imported one names its source, so its
    stored revision binds the words instead. A whole decoded record is the page
    reader's concern, since a page also shows the record's facts; another
    malformed field omits the record from a page without changing the count.
    """
    from daecore.memory.records.contracts import correction_revision_identity, memory_id
    from daecore.memory.records.origin_rights import frame_length

    if not row['stored_readable']:
        return None
    record_id, content, origin = str(row['id']), row['stored_content'], str(row['origin'])
    kind = row['frame_type']
    stored = 0 if kind is None else _JSON_CONSTANTS.get(kind, row['frame_value'])
    try:
        if origin == 'authored':
            if memory_id(content) != record_id:
                return None
        # An absent revision is derived when the record is read, so only a
        # stored one can disagree.
        elif row['stored_revision'] not in (None, correction_revision_identity(record_id, content)):
            return None
        return unframed_text(content, frame_length(origin, content, stored))
    except ValueError:
        return None


def _lifecycle_and_tier(row, *, owned: bool, now_text: str) -> tuple[str, str]:
    """The derived attention and tier labels of one row at the read instant.

    Both are derived from stored deadlines by the lifecycle engine's own
    rule; mirrored records carry neither and are inapplicable.
    """
    from daecore.memory.records.lifecycle import tier_for_mode

    if not owned or row['dormant_at'] is None or row['tier_mode'] is None:
        return _INAPPLICABLE, _INAPPLICABLE
    lifecycle = 'active' if str(row['dormant_at']) > now_text else 'dormant'
    auto_long = row['auto_long_until'] is not None and str(row['auto_long_until']) > now_text
    return lifecycle, tier_for_mode(str(row['tier_mode']), auto_long=auto_long).value


def _corpus_predicate(filters: Filters, selection, *, contract: str | None = None) -> tuple[list[str], list[Any]]:
    """The WHERE clauses a corpus page and its statistics share, over alias ``c``."""
    from daecore.retrieval.selection import ChunkSelection

    allowed = (ChunkSelection.corpus(state=None if filters.archived else 'live')
               & ChunkSelection.workspaces(selection.workspace_ids))
    clauses = [f'({allowed.sql})']
    params: list[Any] = list(allowed.parameters)
    recorded = filters.recorded
    if recorded is not None:
        # A passage known only by when it was first indexed has no date to bound.
        # A date known only to the day matches by that day, at its stored
        # position; any other time by the selection's spans. One range covering
        # both keeps a single seek on the timeline index, which an OR of the
        # two would split in two.
        clauses.append(dated_sql('c'))
        first_day, last_day = (None if day is None else day_position(day.isoformat()) for day in recorded.days)
        covered = [(first_day, last_day), *([recorded.hull] if recorded.hull else [])]

        def within(low, high, *parts):
            for operator, bound in (('>=', low), ('<=', high)):
                if bound is not None:
                    parts += (f'c.timeline_at {operator} ?',)
                    params.append(bound)
            # A range open at both ends restricts nothing.
            return ' AND '.join(parts) or '1'

        lows, highs = [low for low, _ in covered], [high for _, high in covered]
        clauses.append(within(None if None in lows else min(lows), None if None in highs else max(highs)))
        day_arm = within(first_day, last_day, "c.timeline_precision = 'day'")
        instants, instant_params = recorded.sql('c.timeline_at')
        params.extend(instant_params)
        clauses.append(f"(({day_arm}) OR (c.timeline_precision <> 'day' AND {instants}))")
    label_clauses, label_params = label_filter_sql(
        filters, input_expr='(SELECT classifier_input_digest FROM chunks WHERE id = c.id)',
        contract=contract, database='canonical_memory',
    )
    clauses.extend(label_clauses)
    params.extend(label_params)
    if filters.source_provider is not None:
        clauses.append('c.source = ?')
        params.append(filters.source_provider)
    if filters.origin_workspace is not None:
        clauses.append('c.workspace_id = ?')
        params.append(filters.origin_workspace)
    return clauses, params


def _corpus_rows(searcher, selection, filters: Filters, *, order: str, after: tuple[str, str] | None, limit: int | None, membership: bytes | None = None,
                 calendar: Calendar = UTC_CALENDAR, contract: str | None = None):
    """Ordered passage rows whose text the caller reads with ``hydrate_text_rows``."""
    conn = searcher.conn
    direction = 'DESC' if order == 'newest_first' else 'ASC'
    # A passage orders by its own date, else its document's date; one known
    # only by when its revision was first indexed comes after every date.
    key = sort_key_sql('c', descending=direction == 'DESC', calendar=calendar)
    clauses, predicate_params = _corpus_predicate(filters, selection, contract=contract)
    params: list[Any] = [*predicate_params]
    if after is not None:
        comparison = '<' if direction == 'DESC' else '>'
        clauses.append(f'({key}, c.id) {comparison} (?, ?)')
        params.extend(after)
    relation, relation_params = _corpus_relation(contract, membership=membership)
    params = [*relation_params, *params]
    page_sql = (
        f'SELECT c.id, {key} AS recorded_key, c.timeline_at, c.timeline_basis, c.timeline_precision, '
        f'{_label_columns(contract)} FROM {relation} '
        f'WHERE {" AND ".join(clauses)} ORDER BY recorded_key {direction}, c.id {direction}'
    )
    if limit is not None:
        page_sql += ' LIMIT ?'
        params.append(limit)
    with day_placement(conn, calendar):
        return conn.execute(
            f'WITH page AS MATERIALIZED ({page_sql}) '
            'SELECT c.id, c.content_ref, c.header_length, c.source, c.source_path, c.section_path, c.workspace_id, '
            'page.label_input_digest, page.content_types, page.facet_posteriors, '
            'page.classifier_version, page.tau_version, c.corpus_state, '
            'page.timeline_at, page.timeline_basis, page.timeline_precision, page.recorded_key, '
            f"{STORED_BASIS_SQL.format(alias='c')} AS stored_basis FROM page JOIN chunks c ON c.id = page.id "
            f'ORDER BY page.recorded_key {direction}, page.id {direction}',
            tuple(params),
        ).fetchall()


class _Snapshot:
    """Both lanes' read transactions plus the state digest a cursor binds to."""

    def __init__(self, *, searcher, memory_backend, selection, policy_snapshot, stack: ExitStack,
                 wants_corpus: bool = True, wants_memory: bool = True, wants_links: bool = False,
                 needs_labels: bool = False, wants_support: bool = False) -> None:
        from daecore.inference.roles.classifier import current_contract
        from daecore.memory.canonical.errors import MemoryQueryChanged
        from daecore.storage.index import metadata

        self.contract = current_contract()
        self.label_contract = None
        self.label_revision = None
        self.labels_readable = self.contract is None
        if needs_labels and self.contract is None:
            raise PageError('labels_unavailable', 'classifier labels are unavailable; no classifier is staged')

        self.policy = policy_snapshot()
        self._access = access_binding(self.policy)
        self.degradations: list[str] = []
        # Link reads need the index whatever lanes the population reads: the
        # status cache and memory's written links live there.
        reads_index = (wants_corpus and selection.workspace_ids) or wants_links or (wants_support and wants_memory)
        self.searcher = searcher if (reads_index and searcher is not None) else None
        self.links_readable = self.searcher is not None
        # An unreadable corpus lane only degrades a population that reads it.
        # A request whose workspace does not resolve has no corpus lane at all,
        # which is a lane left unread rather than a lane holding nothing.
        if wants_corpus and selection.state == 'unresolved':
            self.degradations.append('corpus_workspace_unresolved')
        elif searcher is None and selection.workspace_ids and wants_corpus:
            self.degradations.append('corpus_index_unavailable')
        index_state = None
        if self.searcher is not None:
            try:
                index_revision = stack.enter_context(self.searcher.read_snapshot(
                    workspace_ids=selection.workspace_ids or None, include_memory=False, include_vectors=False,
                ))
                index_state = [self.searcher.resolved_db_path, metadata.get_meta(self.searcher.conn, 'rebuild_nonce'),
                               index_revision]
            except Exception:  # noqa: BLE001 -- optional support cannot make memory-only listing depend on the index
                if wants_corpus or wants_links:
                    raise
                self.searcher = None
                self.links_readable = False
        reads_store = wants_memory or self.contract is not None
        present = reads_store and memory_backend is not None and file_probe.path_exists(memory_backend.store_path)
        self.reader = None
        try:
            if present:
                self.reader = stack.enter_context(memory_backend.query_snapshot())
            if self.contract is not None:
                if self.reader is None:
                    raise ValueError('the canonical label store is unavailable')
                self.label_revision = self.reader.label_revision()
                if self.searcher is not None:
                    self.reader.attach_query_snapshot(self.searcher.conn, include_metadata=True, include_labels=True)
                self.label_contract = self.contract
                self.labels_readable = True
        except MemoryQueryChanged:
            raise
        except Exception as exc:  # noqa: BLE001 -- failed enrichment is unknown, never a negative match
            if needs_labels:
                raise PageError('labels_unavailable', 'classifier labels could not be read; retry when the store is ready') from exc
            self.degradations.append('labels_unavailable')
        if self.reader is None and wants_memory:
            self.degradations.append('memory_store_unavailable')
        # Annotation and attribution changes bind the record revision; labels
        # have their own revision and contract, including for corpus-only pages.
        self.memory_store_revision = self.reader.record_revision() if self.reader and wants_memory else None
        self.state = digest([index_state, self.memory_store_revision, self.contract, self.label_revision, self._access])
        self.index_revision = index_state[2] if index_state else None
        self._memory_backend = memory_backend if reads_store else None
        self._policy_snapshot = policy_snapshot
        self._present = present

    def link_scopes(self, selection) -> tuple[str, ...]:
        """The scopes whose documents this reader may see: its workspaces and
        the import sources its consent admits."""
        from daecore.memory.policy import consented_source_ids

        return (*selection.workspace_ids, *consented_source_ids(self.policy['consent']))

    def link_read(self, filters: Filters, selection):
        """The paired connection and visible scopes for a links predicate."""
        if filters.links is None:
            return None
        if not self.links_readable:
            raise PageError(
                'links_unavailable', 'the source index could not be opened, and the links filter reads it; '
                'retry when it is ready',
            )
        self.reader.attach_query_snapshot(self.searcher.conn, include_metadata=True,
                                          include_labels=self.label_contract is not None)
        return self.searcher.conn, self.link_scopes(selection), self.link_roots()

    def link_roots(self) -> dict[str, str]:
        return {entry['workspace_id']: entry['root_path'] for entry in self.policy['registry']['workspaces']
                if entry.get('root_path')}

    def recheck(self) -> None:
        from daecore.inference.roles.classifier import current_contract

        if current_contract() != self.contract or access_binding(self._policy_snapshot()) != self._access or (
            (self._memory_backend is not None and file_probe.path_exists(self._memory_backend.store_path)) != self._present
        ):
            raise PageError('cursor_stale', 'metadata or access changed; restart without a cursor')


def _now_text() -> str:
    """The read instant as the same fixed-precision key stored times compare through."""
    from daecore.memory.records.schema import format_time, utc_now

    return sortable_time(format_time(read_posture.content_time(utc_now)))


# --------------------------------------------------------------------------
# Statistics: exact counts over the population a page reads
# --------------------------------------------------------------------------


def _record_facts(reader, filters: Filters, *, consent: dict, now_text: str, budget_deadline: float,
                  include: frozenset[str], dimensions: tuple[str, ...], link_read=None, limits=None, clock=time.monotonic,
                  contract: str | None = None):
    """Compact per-record facts for the memory population, or an incomplete marker.

    ``facets`` holds the stored labels; ``strict_facets`` the contract cut
    over the stored posteriors, None for a record the current classifier
    did not score.
    """
    from daecore.memory.records.schema import revision_is_current
    from daecore.retrieval.presentation import strong_facets

    facts: list[dict[str, Any]] = []
    needs_loose = 'facets' in include or 'classification' in include or 'facet' in dimensions
    needs_strict = 'facets' in include or 'strict_facet' in dimensions
    # One row past the cap is what proves the population exceeds it, so the
    # query stops there instead of materializing a whole further batch.
    complete = True
    reason = None
    with closing(_memory_rows(reader, filters, consent=consent, now_text=now_text, order='oldest_first',
                              after=None, limit=None if filters.query else limits.memory_records + 1,
                              include_body=filters.query is not None, include_citations='citations' in include,
                              link_read=link_read, contract=contract)) as cursor, (
            TextMatcher() if filters.query else nullcontext()
    ) as matcher:
        # Metadata eligibility is shared with paging. A text predicate also
        # confirms the framing-free body before this row contributes a count.
        while True:
            batch = cursor.fetchmany(500)
            if not batch:
                break
            for row in batch:
                if clock() >= budget_deadline:
                    return facts, False, 'the aggregate exceeded its time budget'
                if filters.query:
                    body = _stored_body(row)
                    if body is None:
                        return facts, False, 'a candidate memory body could not be read'
                    if not matcher.matches(filters.query, body):
                        continue
                record_id = str(row['id'])
                owned = str(row['origin']) == 'authored'
                current = revision_is_current(invalid_at=row['invalid_at'], superseded_by=row['superseded_by'],
                                              pending_winner_for=row['pending_winner_for'])
                try:
                    lifecycle, tier = _lifecycle_and_tier(row, owned=owned, now_text=now_text)
                except ValueError:
                    # A stored tier mode this version cannot read; a full read quarantines the record.
                    return facts, False, 'a memory record could not be read'
                facets = json.loads(row['content_types']) if needs_loose and row['content_types'] else []
                posteriors = (json.loads(row['facet_posteriors'])
                              if (needs_strict or 'classification' in include) and row['facet_posteriors'] else None)
                facts.append({
                    'id': record_id, 'type': 'owned' if owned else 'imported', 'current': current,
                    'facets': facets,
                    'strict_facets': strong_facets({
                        'facet_posteriors': posteriors, 'classifier_version': row['classifier_version'],
                        'tau_version': row['tau_version'],
                    }) if needs_strict else None,
                    'lifecycle': lifecycle, 'tier': tier, 'source_provider': row['source_provider'],
                    'workspace_ids': workspace_origins(row['workspace_id'],
                                                      json.loads(row['corroboration_origins'] or '[]')),
                    # The same predicate browse items and inspect derive from.
                    'labeled': row['label_input_digest'] is not None if 'classification' in include else None,
                    'cited': int(row['citation_count'] or 0) > 0 if 'citations' in include else None,
                })
                if len(facts) > limits.memory_records:
                    return facts, False, f'the population exceeds {limits.memory_records} records'
            if clock() >= budget_deadline:
                complete, reason = False, 'the aggregate exceeded its time budget'
                break
    return facts, complete, reason


def _contributions(reader, record_ids: set[str], *, budget_deadline: float, include_contributors: bool,
                   clock=time.monotonic):
    """Every retained contribution event of the population, correlated per event.

    Events are read by record id in chunks, so the work is bounded by the
    population rather than the whole store, and the time budget is checked
    between chunks. Returns ``(contributions, complete, reason)``.
    """
    conn = reader._connection()
    event_types = tuple(EVENT_TYPE_ACTION) if include_contributors else ('created',)
    type_marks = ','.join('?' for _ in event_types)
    ordered = sorted(record_ids)
    out: dict[str, list[dict[str, Any]]] = {}
    for start in range(0, len(ordered), 500):
        if clock() >= budget_deadline:
            return out, False, 'the aggregate exceeded its time budget'
        chunk = ordered[start:start + 500]
        with closing(conn.execute(
            "SELECT record_id, event_type, json_extract(payload, '$.metadata.client') AS client, "
            "json_extract(payload, '$.metadata.model') AS model FROM events "
            'WHERE record_id IN (' + ','.join('?' for _ in chunk) + ') '
            'AND event_type IN (' + type_marks + ') '
            'GROUP BY record_id, event_type, client, model ORDER BY MIN(rowid)',
            (*chunk, *event_types),
        )) as rows:
            for row in rows:
                if clock() >= budget_deadline:
                    return out, False, 'the aggregate exceeded its time budget'
                out.setdefault(str(row['record_id']), []).append({
                    'action': EVENT_TYPE_ACTION[str(row['event_type'])],
                    'client': row['client'], 'model': row['model'],
                    'creator': str(row['event_type']) == 'created',
                })
    return out, True, None


def _corpus_facts(searcher, selection, filters: Filters, dimensions: tuple[str, ...], *,
                  include: frozenset[str], confirmed_ids=None, max_groups=100, contract: str | None = None) -> dict[str, Any]:
    conn = searcher.conn
    clauses, params = _corpus_predicate(filters, selection, contract=contract)
    if confirmed_ids is not None:
        clauses.append('c.id IN (SELECT value FROM json_each(?))')
        params.append(json.dumps(confirmed_ids))
    where = ' AND '.join(clauses)
    relation, relation_params = _corpus_relation(contract)
    total = int(conn.execute(f'SELECT COUNT(*) FROM {relation} WHERE {where}', (*relation_params, *params)).fetchone()[0])
    groups = _corpus_group_counts(conn, where, params, dimensions, max_groups=max_groups, contract=contract) if dimensions else []
    if 'facets' not in include:
        return {'total': total, 'groups': groups}
    by_facet = {
        str(row[0]): int(row[1]) for row in conn.execute(
            f'SELECT ct.value, COUNT(DISTINCT c.id) FROM {relation}, json_each(label.content_types) ct '
            f'WHERE {where} GROUP BY ct.value', (*relation_params, *params),
        )
    }
    # The strict cut of the same occurrences in one pass: one count per
    # label, and the occurrences the current classifier never scored
    # under a null label.
    from daecore.inference.roles.classifier_artifacts import CLASSIFIER_BUNDLE

    labels = (*CLASSIFIER_BUNDLE.contract_tau, 'observation')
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
    return {'total': total, 'by_facet': by_facet, 'by_strict_facet': by_strict_facet,
            'groups': groups}


def _link_report(snapshot, conn, filters: Filters, selection, facts: list[dict[str, Any]], *,
                 deadline: float, confirmed_ids=None, clock=time.monotonic) -> dict[str, Any]:
    """Citations by status and written links by what they resolve to, over
    the population, reading the index through ``conn``; raises
    LinkCountDeadline past ``deadline``."""
    from daecore.memory.policy import consented_source_ids
    from daecore.server.reads.browse_links import citation_counts, written_link_counts

    current = [fact['id'] for fact in facts if fact['current']]
    consent = snapshot.policy['consent']
    files: list[tuple[str, str]] = []
    if snapshot.searcher is not None and filters.wants_corpus and selection.workspace_ids:
        clauses, params = _corpus_predicate(filters, selection, contract=snapshot.label_contract)
        if confirmed_ids is not None:
            clauses.append('c.id IN (SELECT value FROM json_each(?))')
            params.append(json.dumps(confirmed_ids))
        files = [(str(row[0]), str(row[1])) for row in conn.execute(
            'SELECT DISTINCT ch.workspace_id, ch.source_path FROM search_occurrences c '
            f'JOIN chunks ch ON ch.id = c.id WHERE {" AND ".join(clauses)}',
            tuple(params),
        )]
    return {
        'citations': citation_counts(
            snapshot.reader._connection() if snapshot.reader is not None else None, conn,
            current if snapshot.reader is not None else [], scopes=snapshot.link_scopes(selection),
            consent=consent, deadline=deadline, clock=clock,
            roots=snapshot.link_roots(),
        ),
        'written': written_link_counts(
            conn, memory_ids=current,
            files=files, selected=selection.workspace_ids, imports=consented_source_ids(consent),
            roots=snapshot.link_roots(), history=filters.archived,
            consent=consent,
            deadline=deadline, clock=clock,
        ),
        'unit': ('citations the current memories of the population make in their bodies and notes, by status '
                 'as the index last judged them for this reader (pending: not judged yet; moved: judged where '
                 'the cited file probably moved); written links in owned bodies, active local notes and the files holding '
                 'its source passages, by what each resolves to here'),
    }


def _link_counts(searcher, snapshot, filters: Filters, selection, facts: list[dict[str, Any]], *,
                 deadline: float, confirmed_ids=None, clock=time.monotonic) -> tuple[dict[str, Any] | None, str | None]:
    """The links block and None, or None and the notice naming why it is
    missing: the index could not be read, or counting ran out of time. The
    block is optional, so either way every other count stays exact."""
    import logging

    from daecore.memory.canonical.errors import MemoryQueryChanged
    from daecore.retrieval.searcher import RetrievalStateChanged
    from daecore.server.reads.browse_links import LinkCountDeadline
    from daecore.storage.database import DB_ERRORS, ReadPoolUnavailable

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
            with _sql_budget((store, conn), deadline, clock=clock):
                report = _link_report(snapshot, conn, filters, selection, facts, deadline=deadline,
                                      confirmed_ids=confirmed_ids, clock=clock)
    except (LinkCountDeadline, _StatsBudgetExceeded):
        return None, 'links_incomplete'
    except (MemoryQueryChanged, ReadPoolUnavailable, RetrievalStateChanged, OSError, *DB_ERRORS):
        logging.getLogger(__name__).warning('link counts could not be read', exc_info=True)
        return None, 'links_unavailable'
    return report, None


def _facet_report(facts: list[dict[str, Any]], corpus: dict[str, Any] | None) -> dict[str, Any]:
    """Both facet cuts of the whole population, side by side.

    ``loose`` counts the stored recall-leaning labels; ``strict`` counts the
    contract cut over the stored posteriors, with records lacking usable scores
    from the current classifier reported as ``unscored`` rather than guessed.
    """
    loose: dict[str, int] = {}
    strict: dict[str, int] = {}
    unscored = 0
    for fact in facts:
        for label in dict.fromkeys(fact['facets']):
            loose[label] = loose.get(label, 0) + 1
        if fact['strict_facets'] is None:
            unscored += 1
        else:
            for label in fact['strict_facets']:
                strict[label] = strict.get(label, 0) + 1
    if corpus:
        for label, count in corpus['by_facet'].items():
            loose[label] = loose.get(label, 0) + count
        for label, count in corpus['by_strict_facet'].items():
            if label is None:
                unscored += count
            else:
                strict[label] = strict.get(label, 0) + count
    return {
        'loose': dict(sorted(loose.items())), 'strict': dict(sorted(strict.items())), 'unscored': unscored,
        'unit': 'records carrying the label under each cut; a record can carry several',
    }


def _bucket_keys(dimension: str, fact: dict[str, Any], contributions: list[dict[str, Any]]) -> list[Any]:
    """The values one record contributes to a dimension; several for overlapping ones."""
    if dimension == 'id_prefix':
        return [_FACT_PREFIXES[fact['type']]]
    if dimension == 'source_provider':
        return [fact['source_provider'] if fact['type'] != 'owned' else _INAPPLICABLE]
    if dimension == 'facet':
        # A record not labeled yet is an explicit null bucket, as a passage is.
        return list(dict.fromkeys(fact['facets'])) or [None]
    if dimension == 'strict_facet':
        # A record the current classifier never scored is an explicit null
        # bucket, like unknown attribution.
        return [None] if fact['strict_facets'] is None else list(fact['strict_facets'])
    if dimension == 'lifecycle':
        return [fact['lifecycle']]
    if dimension == 'tier':
        return [fact['tier']]
    if dimension == 'origin_workspace':
        return list(fact['workspace_ids'])
    if dimension in ('creator_client', 'creator_model'):
        creators = [item for item in contributions if item['creator']]
        if not creators:
            return [None]
        return [creators[0]['client' if dimension == 'creator_client' else 'model']]
    raise ValueError(dimension)


def _spelled_models(contributions: dict[str, list[dict[str, Any]]]) -> dict[str, list[dict[str, Any]]]:
    """Contributions with each model shown in its key's most frequent spelling.

    Spellings that differ only in case or separators group as one model; the
    group shows the spelling the population used most (the first in sorted
    order on a tie). Stored values are untouched.
    """
    spellings: dict[str, Counter] = {}
    for items in contributions.values():
        for item in items:
            if isinstance(item.get('model'), str):
                spellings.setdefault(model_key(item['model']), Counter())[item['model']] += 1
    shown = {key: min(counts.items(), key=lambda pair: (-pair[1], pair[0]))[0] for key, counts in spellings.items()}
    return {record_id: [{**item, 'model': shown[model_key(item['model'])]} if isinstance(item.get('model'), str)
                        else item for item in items]
            for record_id, items in contributions.items()}


def _group(facts: list[dict[str, Any]], contributions: dict[str, list[dict[str, Any]]],
           dimensions: tuple[str, ...], corpus: dict[str, Any] | None, *, max_groups=100) -> dict[str, Any]:
    if {'creator_model', 'contributor_model'} & set(dimensions):
        contributions = _spelled_models(contributions)
    contributor_dims = [dimension for dimension in dimensions if dimension in _CONTRIBUTOR_DIMENSIONS]
    plain_dims = [dimension for dimension in dimensions if dimension not in _CONTRIBUTOR_DIMENSIONS]
    buckets: dict[tuple, set[str]] = {}
    for fact in facts:
        items = contributions.get(fact['id'], [])
        plain_values = [_bucket_keys(dimension, fact, items) for dimension in plain_dims]
        if contributor_dims:
            contributor_values = {
                tuple(item[dimension[len('contributor_'):]] for dimension in contributor_dims) for item in items
            } or {tuple(None for _ in contributor_dims)}
        else:
            contributor_values = {()}
        for contributor_value in sorted(contributor_values, key=str):
            _combine(buckets, plain_values, contributor_value, plain_dims, contributor_dims, dimensions, fact['id'],
                     max_groups=max_groups)
    overlapping = bool(contributor_dims) or bool({'facet', 'strict_facet', 'origin_workspace'} & set(dimensions))
    merged: dict[str, dict[str, Any]] = {}
    for bucket in [
        {'key': dict(zip(dimensions, key, strict=True)), 'records': len(ids)}
        for key, ids in buckets.items()
    ] + (corpus['groups'] if corpus is not None else []):
        # Both lanes can carry one key; one bucket per key counts them together.
        slot = merged.setdefault(json.dumps(bucket['key'], sort_keys=True, default=str), {**bucket, 'records': 0})
        slot['records'] += bucket['records']
        _check_group_count(merged, max_groups)
    rendered = list(merged.values())
    rendered.sort(key=lambda bucket: (-bucket['records'], json.dumps(bucket['key'], sort_keys=True, default=str)))
    return {'dimensions': list(dimensions), 'buckets': rendered, 'overlapping': overlapping}


def _check_group_count(buckets, max_groups) -> None:
    if len(buckets) > max_groups:
        raise PageError('group_cardinality', f'the population exceeds {max_groups} groups; narrow the filters')


def _combine(buckets, plain_values, contributor_value, plain_dims, contributor_dims, dimensions, record_id, *,
             max_groups):
    """Cross the plain dimension values (each possibly several) with one contributor tuple."""
    def expand(index: int, chosen: dict[str, Any]) -> None:
        if index == len(plain_dims):
            key = tuple(
                chosen[dimension] if dimension in chosen
                else contributor_value[contributor_dims.index(dimension)]
                for dimension in dimensions
            )
            buckets.setdefault(key, set()).add(record_id)
            _check_group_count(buckets, max_groups)
            return
        for value in plain_values[index]:
            expand(index + 1, {**chosen, plain_dims[index]: value})

    expand(0, {})


def _corpus_group_counts(conn, where: str, params: list, dimensions: tuple[str, ...], *, max_groups, contract: str | None = None) -> list[dict[str, Any]]:
    """Count requested joint values on occurrences, under the existing SQL budget.

    Multi-label dimensions expand per occurrence before aggregation. Distinct
    identities prevent repeated stored labels from inflating a bucket; no
    product of marginal counts can reconstruct this correlation.
    """
    expressions = {'id_prefix': "'corp_'", 'source_provider': 'c.source',
                   'origin_workspace': 'c.workspace_id'}
    relation, relation_params = _corpus_relation(contract)
    joins, join_params = [], []
    if 'facet' in dimensions:
        joins.append('LEFT JOIN json_each(label.content_types) loose ON 1')
        expressions['facet'] = 'loose.value'
    if 'strict_facet' in dimensions:
        labels = []
        for facet in FACETS:
            strong, strong_params = strong_facet_sql(facet, **label_expressions())
            labels.append(f"CASE WHEN {strong} THEN '{facet}' END")
            join_params.extend(strong_params)
        joins.append(f"LEFT JOIN json_each(json_array({', '.join(labels)})) strong ON strong.value IS NOT NULL")
        expressions['strict_facet'] = 'strong.value'
    selected = [expressions.get(dimension, "'inapplicable'") for dimension in dimensions]
    columns = ', '.join(str(index + 1) for index in range(len(dimensions)))
    rows = conn.execute(
        f"SELECT {', '.join(selected)}, COUNT(DISTINCT c.id) FROM {relation} "
        f"{' '.join(joins)} WHERE {where} GROUP BY {columns} LIMIT ?",
        (*relation_params, *join_params, *params, max_groups + 1),
    ).fetchall()
    _check_group_count(rows, max_groups)
    return [{'key': dict(zip(dimensions, tuple(row)[:-1], strict=True)), 'records': int(row[-1])}
            for row in rows]


class _StatsBudgetExceeded(Exception):
    """SQLite stopped this aggregate at its deadline."""


@dataclass(frozen=True)
class StatsLimits:
    seconds: float = 5.0
    memory_records: int = 50_000
    groups: int = 100

    def __post_init__(self):
        if self.seconds < 0 or self.memory_records < 1 or self.groups < 1:
            raise ValueError('statistics limits must be nonnegative time and positive counts')


DEFAULT_STATS_LIMITS = StatsLimits()


@dataclass
class _Count:
    facts: list[dict[str, Any]]
    contributions: dict[str, list[dict[str, Any]]]
    corpus: dict[str, Any] | None
    confirmed_ids: list[str] | None
    complete: bool
    reason: str | None

    @property
    def totals(self) -> dict[str, int]:
        corpus = self.corpus['total'] if self.corpus else 0
        owned = sum(1 for fact in self.facts if fact['type'] == 'owned')
        imported = sum(1 for fact in self.facts if fact['type'] == 'imported')
        return {'records': len(self.facts) + corpus, 'mem_': owned, 'imp_': imported, 'corp_': corpus}


def _count(snapshot, filters: Filters, selection, *, now_text: str, deadline: float,
           group_by: tuple[str, ...] = (), include: frozenset[str] = frozenset(),
           limits: StatsLimits = DEFAULT_STATS_LIMITS, clock: Callable[[], float] = time.monotonic) -> _Count:
    """The eligible population's facts, gathered before ``deadline``.

    A lane the population needs that cannot be opened is not a lane with zero
    records: the count is incomplete and says why.
    """
    count = _Count([], {}, None, None, True, None)
    if 'memory_store_unavailable' in snapshot.degradations:
        count.complete, count.reason = False, 'the memory store could not be opened'
    elif 'corpus_index_unavailable' in snapshot.degradations:
        count.complete, count.reason = False, (
            'the source index could not be opened; count memory alone with id_prefix mem_ and imp_'
        )
    elif 'corpus_workspace_unresolved' in snapshot.degradations:
        count.complete, count.reason = False, (
            'this directory resolves to no workspace, so no source passages were counted; '
            'name a workspace, or count memory alone with id_prefix mem_ and imp_'
        )
    try:
        with _sql_budget((snapshot.reader._connection() if snapshot.reader else None,
                          snapshot.searcher.conn if snapshot.searcher else None), deadline, clock=clock):
            if count.complete and snapshot.reader is not None and filters.wants_memory:
                count.facts, count.complete, count.reason = _record_facts(
                    snapshot.reader, filters, consent=snapshot.policy['consent'], now_text=now_text,
                    budget_deadline=deadline, include=include, dimensions=group_by,
                    link_read=snapshot.link_read(filters, selection), limits=limits, clock=clock,
                    contract=snapshot.label_contract,
                )
            needs_contributions = 'attribution' in include or any(
                dimension.startswith(('creator_', 'contributor_')) for dimension in group_by
            )
            if snapshot.reader is not None and count.facts and count.complete and needs_contributions:
                count.contributions, count.complete, count.reason = _contributions(
                    snapshot.reader, {fact['id'] for fact in count.facts}, budget_deadline=deadline,
                    include_contributors=bool(set(group_by) & _CONTRIBUTOR_DIMENSIONS), clock=clock,
                )
            if count.complete and snapshot.searcher is not None and filters.wants_corpus:
                if filters.query:
                    count.confirmed_ids = _confirmed_corpus(snapshot.searcher, selection, filters,
                                                            deadline=deadline, clock=clock, contract=snapshot.label_contract)
                count.corpus = _corpus_facts(snapshot.searcher, selection, filters, group_by, include=include,
                                             confirmed_ids=count.confirmed_ids, max_groups=limits.groups,
                                             contract=snapshot.label_contract)
    except _StatsBudgetExceeded:
        count.complete, count.reason = False, 'the aggregate exceeded its time budget'
    else:
        # The SQL budget stops statements only: work between and after them can still run past the deadline.
        if count.complete and clock() >= deadline:
            count.complete, count.reason = False, 'the aggregate exceeded its time budget'
    return count


class _StatsRead(TypedDict):
    population: dict
    unit: str
    snapshot: dict
    degradations: list[str]


class CompleteStatsRead(_StatsRead):
    complete: Literal[True]
    totals: dict
    attribution: NotRequired[dict]
    classification: NotRequired[dict]
    citations: NotRequired[dict]
    facets: NotRequired[dict]
    links: NotRequired[dict]
    groups: NotRequired[dict]


class IncompleteStatsRead(_StatsRead):
    complete: Literal[False]
    reason: str


def _confirmed_corpus(searcher, selection, filters, *, deadline, clock, contract: str | None = None):
    """Confirm once; every aggregate and the link-file population use these ids."""
    from daecore.storage.index.payloads import hydrate_text_rows

    membership = searcher.exact_membership(filters.query)
    confirmed = []
    after = None
    with TextMatcher() as matcher:
        while True:
            if clock() >= deadline:
                raise _StatsBudgetExceeded
            rows = _corpus_rows(searcher, selection, filters, order='oldest_first', after=after,
                                limit=100, membership=membership, contract=contract)
            for row in hydrate_text_rows(searcher.conn, rows):
                if clock() >= deadline:
                    raise _StatsBudgetExceeded
                if matcher.matches(filters.query, _passage_body(row)):
                    confirmed.append(str(row['id']))
                after = str(row['recorded_key']), str(row['id'])
            if len(rows) < 100:
                return confirmed


@contextmanager
def _sql_budget(leased, deadline: float, *, clock=time.monotonic):
    """Bound SQL work on the ``leased`` connections (None skipped) until
    ``deadline``; never retain a handler."""
    from daecore.storage.database import DB_OPERATIONAL_ERRORS

    expired = False
    connections = []

    def stop() -> bool:
        nonlocal expired
        expired = clock() >= deadline
        return expired

    try:
        for conn in leased:
            if conn is not None:
                conn.set_progress_handler(stop, STATS_PROGRESS_OPS)
                connections.append(conn)
        yield
    except DB_OPERATIONAL_ERRORS as exc:
        if expired:
            raise _StatsBudgetExceeded from exc
        raise
    finally:
        for conn in connections:
            conn.set_progress_handler(None, 0)


def fetch_stats(filters: Filters, *, searcher, memory_backend, selection, policy_snapshot,
                group_by: tuple[str, ...] | None = (), include: frozenset[str] = frozenset(),
                limits: StatsLimits = DEFAULT_STATS_LIMITS,
                clock: Callable[[], float] = time.monotonic) -> CompleteStatsRead | IncompleteStatsRead:
    """Exact counts over the eligible population, plus optional breakdowns."""
    from daecore.memory.canonical.errors import MemoryQueryChanged
    from daecore.retrieval.searcher import RetrievalStateChanged
    from daecore.storage.database import ReadPoolUnavailable

    group_by = group_by or ()
    started = clock()
    try:
        with ExitStack() as stack:
            snapshot = _Snapshot(searcher=searcher, memory_backend=memory_backend, selection=selection,
                                 policy_snapshot=policy_snapshot, stack=stack, wants_corpus=filters.wants_corpus,
                                 wants_memory=filters.wants_memory, wants_links=filters.links is not None,
                                 needs_labels=(requires_labels(filters) or bool(set(include) & {'classification', 'facets'})
                                               or bool(set(group_by) & {'facet', 'strict_facet'})))
            deadline = started + limits.seconds
            count = _count(snapshot, filters, selection, now_text=_now_text(), deadline=deadline,
                           group_by=group_by, include=include, limits=limits, clock=clock)
            facts, contributions, corpus = count.facts, count.contributions, count.corpus
            confirmed_ids, complete, reason = count.confirmed_ids, count.complete, count.reason
            spent = clock() - started
            # Link counts read the index whatever lanes the population reads,
            # in the time the counts above left. Running out of it omits only
            # the optional links report; every other count stays exact.
            links = None
            if complete and 'links' in include:
                links, missing = _link_counts(searcher, snapshot, filters, selection, facts, deadline=deadline,
                                              confirmed_ids=confirmed_ids, clock=clock)
                if missing is not None:
                    snapshot.degradations.append(missing)
            snapshot.recheck()
        result: dict[str, Any] = {
            'population': {'state': filters.state, 'id_prefix': list(filters.lanes),
                           'workspaces': list(selection.workspace_ids), 'filters': plain_filter(filters.public)},
            'unit': 'records',
            'snapshot': {'memory_store_revision': snapshot.memory_store_revision, 'index_revision': snapshot.index_revision},
            'complete': complete,
            'degradations': snapshot.degradations,
        }
        if not complete:
            # A partial count would be an estimate in disguise: an aggregate
            # that stopped early reports why, and nothing it did not finish.
            result['reason'] = reason
            return result
        aggregated = clock()
        owned = [fact for fact in facts if fact['type'] == 'owned']
        corpus_total = corpus['total'] if corpus else 0
        measures = {'totals': count.totals}
        if 'attribution' in include:
            creators = {fact['id']: next((item for item in contributions.get(fact['id'], []) if item['creator']), None)
                        for fact in facts}
            known_model = sum(1 for fact in facts if creators[fact['id']] and creators[fact['id']]['model'] is not None)
            known_client = sum(1 for fact in facts if creators[fact['id']] and creators[fact['id']]['client'] is not None)
            measures['attribution'] = {
                'creator_model': {'known': known_model, 'unknown': len(facts) - known_model, 'inapplicable': corpus_total},
                'creator_client': {'known': known_client, 'unknown': len(facts) - known_client, 'inapplicable': corpus_total},
                'note': ('the generic host-agent producer fallback counts as unknown client unless a retained '
                         'event names the actual client'),
            }
        if 'classification' in include:
            current = [fact for fact in facts if fact['current']]
            measures['classification'] = {
                'complete': sum(1 for fact in current if fact['labeled']),
                'incomplete': sum(1 for fact in current if not fact['labeled']),
                'population': len(current),
                'unit': 'current records whose text is labeled under the current classifier',
            }
        if 'citations' in include:
            owned_current = [fact for fact in owned if fact['current']]
            measures['citations'] = {
                'cited': sum(1 for fact in owned_current if fact['cited']), 'population': len(owned_current),
                'unit': 'owned current records with at least one citation',
            }
        if 'facets' in include:
            measures['facets'] = _facet_report(facts, corpus)
        if links is not None:
            measures['links'] = links
        if group_by:
            measures['groups'] = _group(facts, contributions, group_by, corpus, max_groups=limits.groups)
        # The counts above answer to the budget; the link counts spent only what it left.
        if spent + (clock() - aggregated) >= limits.seconds:
            result.update(complete=False, reason='the aggregate exceeded its time budget')
        else:
            result.update(measures)
        return result
    except (MemoryQueryChanged, RetrievalStateChanged) as exc:
        raise PageError('snapshot_changed', 'metadata changed during the aggregate; retry') from exc
    except ReadPoolUnavailable as exc:
        raise PageError('retrieval_busy', str(exc)) from exc
