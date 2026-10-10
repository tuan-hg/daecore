"""Exact eligible populations, bounded chronological pages and complete statistics."""
from __future__ import annotations

import json
import time
from collections import Counter
from collections.abc import Callable, Mapping
from contextlib import ExitStack, closing, contextmanager, nullcontext
from dataclasses import dataclass, field, fields, replace
from types import MappingProxyType
from typing import Any, Literal, NotRequired, TypedDict

from daecore import read_posture
from daecore.memory.canonical.query_projection import (
    padded_time_sql,
    records_phrase_query,
    records_word_query,
)
from daecore.memory.records.authoring import model_key, model_key_sql
from daecore.memory.records.origin_rights import HEADER_LENGTH_KEY
from daecore.retrieval.presentation import evidence_roles
from daecore.retrieval.text_match import (
    CompiledQuery,
    MatchSpan,
    QueryError,
    QueryLimits,
    TextMatcher,
    compile_query,
)
from daecore.server.reads.attribution import read_creators
from daecore.server.reads.dating import (
    RECORDED,
    STORED_BASIS_SQL,
    dated_sql,
    passage_basis,
    sort_key_sql,
)
from daecore.server.reads.pagination import (
    PageError,
    access_binding,
    date_bound,
    decode_cursor,
    digest,
    encode_cursor,
)
from daecore.time_utils import sortable_time

CONTAINS_MAX_CHARS = 200
STATS_PROGRESS_OPS = 1_000
ID_PREFIXES = ('mem_', 'imp_', 'corp_')
STATES = ('current', 'retired', 'all')
ORDERS = ('recorded_desc', 'recorded_asc')
FACETS = ('trap', 'decision', 'constraint', 'mechanism', 'procedure', 'observation')
LIFECYCLES = ('active', 'dormant')
TIERS = ('short', 'long')
# Contribution actions name the retained event types they stand for.
ACTIONS: dict[str, tuple[str, ...]] = {
    'created': ('created',),
    'reaffirmed': ('reaffirmed',),
    'reinforced': ('reinforced',),
    'annotated': ('annotated', 'annotation_edited', 'annotation_withdrawn'),
    'superseded': ('superseded',),
    'reverted': ('correction_reverted',),
    'cited': ('citations_changed',),
}
GROUP_DIMENSIONS = (
    'record_type', 'creator_client', 'creator_model', 'contributor_client',
    'contributor_model', 'contributor_action', 'source_provider', 'facet',
    'strict_facet', 'lifecycle', 'tier', 'origin_workspace',
)
GROUP_DIMENSIONS_MAX = 2
_CONTRIBUTOR_DIMENSIONS = frozenset({'contributor_client', 'contributor_model', 'contributor_action'})
_FILTER_KEYS = frozenset({
    'id_prefix', 'state', 'created_by', 'contributed_by', 'source_provider',
    'recorded_from', 'recorded_to', 'facet', 'strict', 'scored', 'lifecycle', 'tier', 'origin_workspace',
    'contains', 'match', 'links', 'archived',
})
_ATTRIBUTION_KEYS = frozenset({'client', 'model'})
_CONTRIBUTION_KEYS = _ATTRIBUTION_KEYS | {'action', 'from', 'to'}
_EVENT_TYPE_ACTION = {
    event_type: action for action, event_types in ACTIONS.items() for event_type in event_types
}
_INAPPLICABLE = 'inapplicable'


@dataclass(frozen=True)
class Filters:
    """One compiled, closed filter set. Absent predicates are unrestricted."""

    id_prefixes: tuple[str, ...] = ID_PREFIXES
    state: str = 'current'
    # Attribution predicates keep only the keys the caller supplied; a
    # supplied null matches unknown attribution explicitly.
    created_by: dict[str, Any] | None = None
    contributed_by: dict[str, Any] | None = None
    source_provider: str | None = None
    recorded_from: str | None = None
    recorded_to: str | None = None
    facet: str | None = None
    # The cut a facet filter selects with: the pinned classifier's contract
    # thresholds over each record's stored posteriors (strict), or the
    # stored recall-leaning labels every record carries (loose).
    strict: bool = True
    # Whether the classifier this installation currently runs scored the
    # record: it stamped the row with both artifact identities and every
    # facet posterior, the precondition of the strict cut. Absent is
    # unrestricted; false lists what ``fetch_stats`` counts as unscored.
    scored: bool | None = None
    lifecycle: str | None = None
    tier: str | None = None
    origin_workspace: str | None = None
    query: CompiledQuery | None = None
    # The compiled links filter (see browse_links.compile_links): memory whose
    # citations, written links or corrections match, or with ``absent`` none.
    links: dict[str, Any] | None = None
    # Passages of archived (sealed) documents join the source lane, and the
    # statistics' written links resolve against archived documents too.
    # Ordinary reads leave them out.
    archived: bool = False
    public: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        for name in ('created_by', 'contributed_by', 'links', 'public'):
            value = getattr(self, name)
            if value is not None:
                object.__setattr__(self, name, _freeze(value))

    @property
    def wants_memory(self) -> bool:
        return any(prefix in self.id_prefixes for prefix in ('mem_', 'imp_'))

    @property
    def wants_corpus(self) -> bool:
        return 'corp_' in self.id_prefixes and self.memory_only_filter is None

    @property
    def lanes(self) -> tuple[str, ...]:
        """The id prefixes this population selects.

        A filter no corpus occurrence could carry leaves that lane out of the
        question entirely, so naming it would claim source passages were
        considered. A lane that was asked for but could not be opened stays
        named here and is explained by its own notice instead.
        """
        if self.wants_corpus or 'corp_' not in self.id_prefixes:
            return self.id_prefixes
        return tuple(prefix for prefix in self.id_prefixes if prefix != 'corp_')

    @property
    def memory_only_filter(self) -> str | None:
        """The first supplied filter no corpus occurrence could ever match.

        Occurrences are always current and carry no creator, contributor,
        lifecycle or tier, so a predicate on those leaves that lane out.
        """
        for name, excludes in (
            ('state: retired', self.state == 'retired'),
            ('created_by', self.created_by is not None),
            ('contributed_by', self.contributed_by is not None),
            ('lifecycle', self.lifecycle is not None),
            ('tier', self.tier is not None),
            ('links', self.links is not None),
        ):
            if excludes:
                return name
        return None



def _text(value: Any, name: str, *, limit: int = 200) -> str:
    if not isinstance(value, str) or not value.strip() or len(value) > limit:
        raise PageError('invalid_filter', f'{name} must be non-empty text of at most {limit} characters')
    return value.strip()


def _attribution(raw: Any, name: str, allowed: frozenset[str]) -> dict[str, Any]:
    if not isinstance(raw, dict) or not raw:
        raise PageError('invalid_filter', f'{name} must be an object with at least one predicate field')
    unknown = set(raw) - allowed
    if unknown:
        raise PageError('invalid_filter', f'{name} carries unknown field(s): ' + ', '.join(sorted(map(str, unknown))))
    out: dict[str, Any] = {}
    for key in ('client', 'model'):
        if key in raw:
            out[key] = None if raw[key] is None else _text(raw[key], f'{name}.{key}')
    if 'action' in raw:
        action = raw['action']
        if not isinstance(action, str) or action not in ACTIONS:
            raise PageError('invalid_filter', f'{name}.action must be one of ' + ', '.join(ACTIONS))
        out['action'] = action
    for key, upper in (('from', False), ('to', True)):
        if key in raw:
            try:
                bound = date_bound(raw[key], upper=upper)
            except ValueError as exc:
                raise PageError('invalid_filter', f'{name}.{key}: {exc}') from exc
            if bound is None:
                raise PageError('invalid_filter', f'{name}.{key} must be a date')
            out[key] = bound
    if out.get('from') and out.get('to') and out['from'] > out['to']:
        raise PageError('invalid_filter', f'{name}.from must not be after {name}.to')
    return out


def compile_filters(raw: Any, *, resolve_workspace) -> Filters:
    """Validate the closed public filter shape; ``resolve_workspace`` maps a public name."""
    if raw is None:
        return Filters()
    if not isinstance(raw, dict):
        raise PageError('invalid_filter', 'filters must be an object')
    unknown = set(raw) - _FILTER_KEYS
    if unknown:
        raise PageError('invalid_filter', 'filters carry unknown field(s): ' + ', '.join(sorted(map(str, unknown))))
    values: dict[str, Any] = {}
    public: dict[str, Any] = {}
    if 'id_prefix' in raw:
        prefixes = raw['id_prefix']
        if (
            not isinstance(prefixes, list) or not prefixes
            or any(prefix not in ID_PREFIXES for prefix in prefixes)
            or len(set(prefixes)) != len(prefixes)
        ):
            raise PageError('invalid_filter', 'id_prefix must be a nonempty subset of mem_, imp_, corp_')
        values['id_prefixes'] = tuple(prefix for prefix in ID_PREFIXES if prefix in prefixes)
        public['id_prefix'] = list(values['id_prefixes'])
    if 'state' in raw:
        if raw['state'] not in STATES:
            raise PageError('invalid_filter', 'state must be current, retired, or all')
        values['state'] = raw['state']
        public['state'] = raw['state']
    if 'created_by' in raw:
        values['created_by'] = _attribution(raw['created_by'], 'created_by', _ATTRIBUTION_KEYS)
        public['created_by'] = dict(values['created_by'])
    if 'contributed_by' in raw:
        values['contributed_by'] = _attribution(raw['contributed_by'], 'contributed_by', _CONTRIBUTION_KEYS)
        public['contributed_by'] = dict(values['contributed_by'])
    if 'source_provider' in raw:
        values['source_provider'] = _text(raw['source_provider'], 'source_provider')
        public['source_provider'] = values['source_provider']
    for key, upper in (('recorded_from', False), ('recorded_to', True)):
        if key in raw:
            try:
                bound = date_bound(raw[key], upper=upper)
            except ValueError as exc:
                raise PageError('invalid_filter', f'{key}: {exc}') from exc
            if bound is None:
                raise PageError('invalid_filter', f'{key} must be a date')
            values[key] = bound
            public[key] = raw[key]
    if values.get('recorded_from') and values.get('recorded_to') and values['recorded_from'] > values['recorded_to']:
        raise PageError('invalid_filter', 'recorded_from must not be after recorded_to')
    if 'facet' in raw:
        if raw['facet'] not in FACETS:
            raise PageError('invalid_filter', 'facet must be one of ' + ', '.join(FACETS))
        values['facet'] = raw['facet']
        public['facet'] = raw['facet']
    if 'strict' in raw:
        if not isinstance(raw['strict'], bool):
            raise PageError('invalid_filter', 'strict must be true or false')
        values['strict'] = raw['strict']
        public['strict'] = raw['strict']
    if 'scored' in raw:
        if not isinstance(raw['scored'], bool):
            raise PageError('invalid_filter', 'scored must be true or false')
        values['scored'] = raw['scored']
        public['scored'] = raw['scored']
    if values.get('scored') is False and 'facet' in values and values.get('strict', True):
        raise PageError(
            'invalid_filter',
            'scored: false cannot combine with a facet under the strict cut, which only scored records '
            'can match; use strict: false to match unscored records by their stored labels',
        )
    if 'lifecycle' in raw:
        if raw['lifecycle'] not in LIFECYCLES:
            raise PageError('invalid_filter', 'lifecycle must be active or dormant')
        values['lifecycle'] = raw['lifecycle']
        public['lifecycle'] = raw['lifecycle']
    if 'tier' in raw:
        if raw['tier'] not in TIERS:
            raise PageError('invalid_filter', 'tier must be short or long')
        values['tier'] = raw['tier']
        public['tier'] = raw['tier']
    if 'origin_workspace' in raw:
        name = _text(raw['origin_workspace'], 'origin_workspace')
        values['origin_workspace'] = resolve_workspace(name)
        public['origin_workspace'] = name
    if 'match' in raw and 'contains' not in raw:
        raise PageError('invalid_filter', 'match requires contains')
    if 'contains' in raw:
        text = _text(raw['contains'], 'contains', limit=CONTAINS_MAX_CHARS)
        try:
            values['query'] = compile_query(text, mode=raw.get('match', 'all'),
                                            limits=QueryLimits(CONTAINS_MAX_CHARS))
        except QueryError as exc:
            raise PageError('invalid_filter', str(exc)) from exc
        public.update(contains=text, match=values['query'].mode)
    if 'links' in raw:
        from daecore.server.reads.browse_links import compile_links

        try:
            values['links'] = compile_links(raw['links'])
        except ValueError as exc:
            raise PageError('invalid_filter', f'links: {exc}') from exc
        public['links'] = dict(values['links'])
    if 'archived' in raw:
        if not isinstance(raw['archived'], bool):
            raise PageError('invalid_filter', 'archived must be true or false')
        values['archived'] = raw['archived']
        public['archived'] = raw['archived']
    compiled = Filters(public=public, **values)
    if not compiled.wants_memory and not compiled.wants_corpus:
        raise PageError(
            'invalid_filter',
            f'id_prefix corp_ alone cannot combine with {compiled.memory_only_filter}, which only '
            'memory carries; drop that filter or include mem_ and imp_',
        )
    if compiled.archived and not compiled.wants_corpus:
        raise PageError(
            'invalid_filter',
            f'archived applies only to source passages, which {compiled.memory_only_filter or "id_prefix"} '
            'leaves out',
        )
    return compiled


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


def _freeze(value):
    if isinstance(value, Mapping):
        return MappingProxyType({key: _freeze(item) for key, item in value.items()})
    if isinstance(value, list | tuple):
        return tuple(_freeze(item) for item in value)
    return value


def _plain(value):
    if isinstance(value, Mapping):
        return {key: _plain(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return [_plain(item) for item in value]
    return value


@dataclass(frozen=True)
class ExactRequest:
    population: Filters
    preset: Literal['browse', 'timeline']
    order: Literal['recorded_asc', 'recorded_desc']
    from_date: str | None = None
    to_date: str | None = None

    def __post_init__(self):
        if self.preset not in ('browse', 'timeline') or self.order not in ORDERS:
            raise PageError('invalid_request', 'invalid exact-read preset or order')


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
    timeline_at: str | None
    time_basis: str
    time_precision: str
    current: bool
    roles: tuple[str, ...] | None
    content_types: tuple[str, ...]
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
    superseded_by: str | None = None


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

    def population(self) -> dict:
        filters = self.request.population
        return {'state': filters.state, 'id_prefix': list(filters.lanes),
                'workspaces': list(self.workspace_ids), 'filters': _plain(filters.public)}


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
                           codes, replace(self._continuation, resume=resume))


def continuation_for(prefix: ExactPrefix) -> str | None:
    binding = prefix._continuation
    if binding.resume is None:
        return None
    return encode_cursor(binding.request, binding.state, [binding.resume.sort_at, binding.resume.id],
                         kind=binding.kind, now=binding.now)


def _within(position: Position, frontier: Position, order: str) -> bool:
    return position >= frontier if order == 'recorded_desc' else position <= frontier


def _fts_query(query: CompiledQuery) -> str:
    if query.mode == 'phrase' and not query.has_identifiers:
        return records_phrase_query(' '.join(word for part in query.parts for word in part.words))
    return ' OR '.join('(' + records_word_query(group, every=True) + ')' for group in query.candidate_groups)


def _memory_match(row, *, creators, pending, now_text, matcher, query):
    from daecore.memory.canonical.record_holds import decode_record
    from daecore.memory.deferred_classification import classification_state
    from daecore.memory.records.origin_rights import mirrored_header_length
    from daecore.memory.records.schema import revision_is_current
    from daecore.storage.index.chunk_projection import decode_posteriors
    from daecore.time_utils import format_time

    position = Position(str(row['recorded_key']), str(row['id']))
    record, failure = decode_record(position.id, row['payload'])
    if record is None:
        return Omission(position, 'memory_record_unreadable')
    body = record.content[mirrored_header_length(record):]
    span = matcher.first_span(query, body) if query else None
    if query is not None and span is None:
        return None
    owned = str(row['origin']) == 'authored'
    roles = evidence_roles({'facet_posteriors': decode_posteriors(row['facet_posteriors']),
                            'classifier_version': row['classifier_version'], 'tau_version': row['tau_version']})
    creator = creators.get(position.id)
    lifecycle, tier = _lifecycle_and_tier(row, owned=owned, now_text=now_text)
    facts = RecordFacts(
        kind='owned_memory' if owned else 'source_projection', recorded_at=str(row['created_at']),
        timeline_at=position.sort_at, time_basis=RECORDED, time_precision='instant',
        current=revision_is_current(invalid_at=row['invalid_at'], superseded_by=row['superseded_by'],
                                    pending_winner_for=row['pending_winner_for']),
        roles=tuple(roles) if roles is not None else None,
        content_types=tuple(json.loads(row['content_types']) if row['content_types'] else ()),
        workspace_id=row['workspace_id'], source_provider=row['source_provider'] if not owned else None,
        created_by=Creator(creator.get('client'), creator.get('model')) if creator else None,
        classification=classification_state(record, pending=pending.__contains__).value if owned else None,
        citations=int(row['citation_count'] or 0) if owned else None,
        lifecycle=lifecycle if owned else None, tier=tier if owned else None,
        invalid_at=format_time(record.invalid_at) if record.invalid_at else None,
        superseded_by=record.superseded_by,
    )
    return ExactMatch(position.id, position, body, span, facts)


def _passage_body(row) -> str:
    """A passage's own words: its parser frame is never searched."""
    from daecore.retrieval.context_composer import passage_body

    return passage_body({'text': row['content'], 'header_length': row['header_length']})


def _corpus_match(row, *, matcher, query):
    from daecore.storage.index.chunk_projection import decode_posteriors

    body = _passage_body(row)
    span = matcher.first_span(query, body) if query else None
    if query is not None and span is None:
        return None
    position = Position(str(row['recorded_key']), str(row['id']))
    roles = evidence_roles({**row, 'facet_posteriors': decode_posteriors(row.get('facet_posteriors'))})
    types = row.get('content_types')
    facts = RecordFacts(
        kind='source_projection', recorded_at=row['timeline_at'], timeline_at=row['timeline_at'],
        time_basis=passage_basis(row['timeline_basis'], row['stored_basis']),
        time_precision=row['timeline_precision'], current=True,
        roles=tuple(roles) if roles is not None else None,
        content_types=tuple(json.loads(types) if isinstance(types, str) else types or ()),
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
                    cursor: str | None = None, limits: PageLimits = DEFAULT_PAGE_LIMITS) -> ExactPage:
    """One detached page at the common confirmed frontier of all active lanes."""
    from daecore.memory.canonical.errors import MemoryQueryChanged
    from daecore.retrieval.searcher import RetrievalStateChanged
    from daecore.storage.database import ReadPoolUnavailable
    from daecore.storage.index.payloads import hydrate_text_rows

    filters = request.population
    predicates = {item.name: _plain(getattr(filters, item.name)) for item in fields(filters)
                  if item.name not in ('public', 'query')}
    predicates['query'] = [filters.query.text, filters.query.mode] if filters.query else None
    binding = digest([request.preset, predicates, request.order, selection.workspace_ids])
    decoded = decode_cursor(cursor, kind=request.preset, frozen_time=request.preset == 'browse', undated=True)
    if decoded and decoded['request'] != binding:
        raise PageError('invalid_cursor', 'the cursor belongs to a different query, filters, order or workspace')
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
                                 include_metadata=request.preset == 'browse')
            if decoded and decoded['state'] != snapshot.state:
                raise PageError('cursor_stale', 'data or access changed; restart without a cursor')
            now_text = decoded['now'] if decoded and request.preset == 'browse' else _now_text()
            matcher = stack.enter_context(TextMatcher()) if query else None
            lanes = []
            if snapshot.reader is not None and filters.wants_memory:
                link_read = snapshot.link_read(filters, selection)

                def memory_fetch(position, size):
                    return _memory_rows(snapshot.reader, filters, consent=snapshot.policy['consent'],
                                        now_text=now_text, order=request.order,
                                        after=(position.sort_at, position.id) if position else None, limit=size,
                                        include_payload=True, link_read=link_read).fetchall()

                def memory_project(rows):
                    ids = [str(row['id']) for row in rows]
                    creators = read_creators(snapshot.reader, ids) if request.preset == 'browse' else {}
                    pending = _pending_classifications(snapshot.reader, ids) if request.preset == 'browse' else set()
                    for row in rows:
                        yield row, _memory_match(row, creators=creators, pending=pending, now_text=now_text,
                                                  matcher=matcher, query=query)

                lanes.append(_Lane('memory', memory_fetch, memory_project, after,
                                   positions=positions, confirming=query is not None))
            if snapshot.searcher is not None and filters.wants_corpus:
                membership = snapshot.searcher.exact_membership(query) if query else None

                def corpus_fetch(position, size):
                    return _corpus_rows(snapshot.searcher, selection, filters, order=request.order,
                                        after=(position.sort_at, position.id) if position else None,
                                        limit=size, membership=membership)

                def corpus_project(rows):
                    # Text is read as rows are consumed, so a scan that stops
                    # early reads little past its last position.
                    for start in range(0, len(rows), positions):
                        for row in hydrate_text_rows(snapshot.searcher.conn, rows[start:start + positions]):
                            yield row, _corpus_match(row, matcher=matcher, query=query)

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
            snapshot.recheck()
        unfinished = [lane.after for lane in lanes if not lane.exhausted]
        frontier = ((max(unfinished) if request.order == 'recorded_desc' else min(unfinished))
                    if unfinished else None)
        entries = sorted((entry for lane in lanes for entry in lane.entries
                          if frontier is None or _within(entry.position, frontier, request.order)),
                         key=lambda entry: entry.position, reverse=request.order == 'recorded_desc')
        shown = entries[:limits.max_positions]
        resume = shown[-1].position if len(entries) > limits.max_positions else frontier
        work = ScanWork(*(next((lane.confirmations for lane in lanes if lane.name == name), 0)
                          for name in ('memory', 'corpus')), bool(query and remaining == 0 and unfinished))
        return ExactPage(request, tuple(selection.workspace_ids),
                         tuple(entry for entry in shown if isinstance(entry, ExactMatch)),
                         tuple(entry.position for entry in shown),
                         tuple(entry for entry in shown if isinstance(entry, Omission)),
                         tuple(snapshot.degradations), work,
                         _Continuation(binding, snapshot.state, request.preset,
                                       now_text if request.preset == 'browse' else None, resume))
    except (MemoryQueryChanged, RetrievalStateChanged) as exc:
        raise PageError('cursor_stale', 'data changed during the read; restart without a cursor') from exc
    except ReadPoolUnavailable as exc:
        raise PageError('retrieval_busy', str(exc)) from exc


# --------------------------------------------------------------------------
# Memory lane: records joined to their eligibility projection
# --------------------------------------------------------------------------


def _attribution_sql(alias: str, predicate: dict[str, Any]) -> tuple[list[str], list[Any]]:
    clauses: list[str] = []
    params: list[Any] = []
    for key in ('client', 'model'):
        if key not in predicate:
            continue
        expression = f"json_extract({alias}.payload, '$.metadata.{key}')"
        if predicate[key] is None:
            clauses.append(f'{expression} IS NULL')
        elif key == 'model':
            # One model declared in several spellings is one model.
            clauses.append(f'{model_key_sql(expression)} = ?')
            params.append(model_key(predicate[key]))
        else:
            clauses.append(f'{expression} = ?')
            params.append(predicate[key])
    return clauses, params


def _scored_sql(*, version_expr: str, tau_expr: str, posterior_expr, posterior_type_expr) -> tuple[str, list[Any]]:
    """SQL for a row the current classifier scored: it stamped the row with
    both artifact identities and every facet's posterior, so the rule
    ``strong_facets`` applies. Never null, so its negation selects exactly
    the rows it excludes.
    """
    from daecore.inference.roles.classifier_artifacts import CLASSIFIER_BUNDLE

    # json_type preserves the distinction between numbers and JSON booleans,
    # which json_extract alone loses. The inclusive range excludes nonfinite
    # values; COALESCE makes missing scores false even under NOT.
    qualified = ' AND '.join(
        f"({posterior_type_expr(role)} IN ('integer', 'real') AND {posterior_expr(role)} BETWEEN 0 AND 1)"
        for role in CLASSIFIER_BUNDLE.contract_tau
    )
    return (
        f"COALESCE(({version_expr} = ? AND typeof({tau_expr}) = 'text' AND {tau_expr} <> '' AND {qualified}), 0)",
        [CLASSIFIER_BUNDLE.classifier_version],
    )


def _strong_facet_sql(
    facet: str, *, version_expr: str, tau_expr: str, posterior_expr, posterior_type_expr,
) -> tuple[str, list[Any]]:
    """SQL for the contract cut of one facet over a scored row.

    ``observation`` is a scored row that clears no facet.
    ``posterior_expr(role)`` renders one stored posterior.
    """
    from daecore.inference.roles.classifier_artifacts import CLASSIFIER_BUNDLE

    thresholds = CLASSIFIER_BUNDLE.contract_tau
    scored, params = _scored_sql(version_expr=version_expr, tau_expr=tau_expr, posterior_expr=posterior_expr,
                                 posterior_type_expr=posterior_type_expr)
    if facet == 'observation':
        clears = ' OR '.join(f'{posterior_expr(role)} >= ?' for role in thresholds)
        return f'({scored} AND NOT ({clears}))', [*params, *thresholds.values()]
    return f'({scored} AND {posterior_expr(facet)} >= ?)', [*params, thresholds[facet]]


def _corpus_chunk_sql(render) -> tuple[str, list[Any]]:
    """Apply one strict-cut renderer to the chunk stamp behind a corpus occurrence."""
    inner, params = render(
        version_expr='ch.classifier_version',
        tau_expr='ch.tau_version',
        posterior_expr=lambda role: f"json_extract(ch.facet_posteriors, '$.{role}')",
        posterior_type_expr=lambda role: f"json_type(ch.facet_posteriors, '$.{role}')",
    )
    return f'EXISTS (SELECT 1 FROM chunks ch WHERE ch.id = c.id AND {inner})', params


def _corpus_facet_sql(facet: str) -> tuple[str, list[Any]]:
    return _corpus_chunk_sql(lambda **kwargs: _strong_facet_sql(facet, **kwargs))


def _memory_predicate(filters: Filters, *, consent: dict, now_text: str,
                      database: str = 'main', link_scopes=(), link_roots=None) -> tuple[str, list[Any]]:
    from daecore.memory.policy import canonical_selection_sql

    eligibility, eligible_params = canonical_selection_sql(consent, database=database)
    clauses = [f'({eligibility})']
    params: list[Any] = list(eligible_params)
    # The compact query projection mirrors origin and retirement, so these
    # filters read no record rows; only the page's records are read whole.
    prefixes = [prefix for prefix in filters.id_prefixes if prefix != 'corp_']
    origins = {'mem_': 'authored', 'imp_': 'imported'}
    clauses.append('r.origin IN (' + ','.join('?' for _ in prefixes) + ')')
    params.extend(origins[prefix] for prefix in prefixes)
    if filters.state == 'current':
        clauses.append('r.invalid_at IS NULL AND r.superseded_by IS NULL')
    elif filters.state == 'retired':
        clauses.append('NOT (r.invalid_at IS NULL AND r.superseded_by IS NULL)')
    if filters.recorded_from is not None:
        clauses.append(f'{_RECORDED_KEY} >= ?')
        params.append(filters.recorded_from)
    if filters.recorded_to is not None:
        clauses.append(f'{_RECORDED_KEY} <= ?')
        params.append(filters.recorded_to)
    stamp = {
        'version_expr': "json_extract(rec.payload, '$.classifier_version')",
        'tau_expr': "json_extract(rec.payload, '$.tau_version')",
        'posterior_expr': lambda role: f"json_extract(rec.payload, '$.facet_posteriors.{role}')",
        'posterior_type_expr': lambda role: f"json_type(rec.payload, '$.facet_posteriors.{role}')",
    }
    if filters.facet is not None and filters.strict:
        strong, strong_params = _strong_facet_sql(filters.facet, **stamp)
        clauses.append(strong)
        params.extend(strong_params)
    elif filters.facet is not None:
        clauses.append('EXISTS (SELECT 1 FROM json_each(rec.content_types) ct WHERE ct.value = ?)')
        params.append(filters.facet)
    if filters.scored is not None:
        scored, scored_params = _scored_sql(**stamp)
        clauses.append(scored if filters.scored else f'NOT {scored}')
        params.extend(scored_params)
    if filters.source_provider is not None:
        clauses.append("json_extract(rec.payload, '$.metadata._daecore_source_kind') = ?")
        params.append(filters.source_provider)
    if filters.origin_workspace is not None:
        clauses.append("json_extract(rec.payload, '$.workspace_id') = ?")
        params.append(filters.origin_workspace)
    if filters.lifecycle is not None:
        # Attention is derived from the stored deadline; mirrored records have
        # none and are inapplicable rather than active or dormant. Deadlines
        # are stored times, so they compare through the same fixed-precision
        # key as the read instant.
        dormant_key = padded_time_sql('rec.dormant_at')
        clauses.append("rec.origin = 'authored' AND rec.dormant_at IS NOT NULL")
        clauses.append(f'{dormant_key} > ?' if filters.lifecycle == 'active' else f'{dormant_key} <= ?')
        params.append(now_text)
    if filters.tier is not None:
        # Tier is derived the way the lifecycle engine derives it: pinned
        # long, or an automatic long period still running at the instant of
        # the read; mirrored records have no tier and are inapplicable.
        clauses.append("rec.origin = 'authored' AND rec.tier_mode IS NOT NULL")
        long_now = ("(rec.tier_mode = 'pinned_long' OR (rec.auto_long_until IS NOT NULL AND "
                    f"{padded_time_sql('rec.auto_long_until')} > ?))")
        clauses.append(long_now if filters.tier == 'long' else 'NOT ' + long_now)
        params.append(now_text)
    if filters.created_by is not None:
        inner, inner_params = _attribution_sql('e', filters.created_by)
        clauses.append(
            f"EXISTS (SELECT 1 FROM {database}.events e WHERE e.record_id = rec.id AND e.event_type = 'created'"
            + ''.join(' AND ' + clause for clause in inner) + ')'
        )
        params.extend(inner_params)
    if filters.contributed_by is not None:
        predicate = filters.contributed_by
        inner, inner_params = _attribution_sql('e', predicate)
        event_types = ACTIONS[predicate['action']] if 'action' in predicate else tuple(_EVENT_TYPE_ACTION)
        inner.append('e.event_type IN (' + ','.join('?' for _ in event_types) + ')')
        inner_params.extend(event_types)
        if 'from' in predicate:
            inner.append(f"{padded_time_sql('e.created_at')} >= ?")
            inner_params.append(predicate['from'])
        if 'to' in predicate:
            inner.append(f"{padded_time_sql('e.created_at')} <= ?")
            inner_params.append(predicate['to'])
        clauses.append(
            f'EXISTS (SELECT 1 FROM {database}.events e WHERE e.record_id = rec.id'
            + ''.join(' AND ' + clause for clause in inner) + ')'
        )
        params.extend(inner_params)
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
    f"rec.content_types, {padded_time_sql('rec.dormant_at')} AS dormant_at, rec.tier_mode, "
    f"{padded_time_sql('rec.auto_long_until')} AS auto_long_until, "
    "json_extract(rec.payload, '$.workspace_id') AS workspace_id, "
    "json_extract(rec.payload, '$.metadata._daecore_source_kind') AS source_provider, "
    "json_extract(rec.payload, '$.classifier_version') AS classifier_version, "
    "json_extract(rec.payload, '$.tau_version') AS tau_version, "
    "json_extract(rec.payload, '$.facet_posteriors') AS facet_posteriors, "
    "(SELECT COUNT(*) FROM json_each(rec.payload, '$.citations')) AS citation_count"
)


def _memory_rows(reader, filters: Filters, *, consent: dict, now_text: str, order: str,
                 after: tuple[str, str] | None, limit: int | None, include_payload: bool = False,
                 include_body: bool = False, link_read=None):
    if filters.links is not None and link_read is None:
        raise ValueError('a links filter requires the paired index and canonical snapshot')
    conn, scopes, roots = link_read if link_read is not None else (reader._connection(), (), {})
    database = 'canonical_memory' if link_read is not None else 'main'
    predicate, params = _memory_predicate(filters, consent=consent, now_text=now_text,
                                          database=database, link_scopes=scopes, link_roots=roots)
    direction = 'DESC' if order == 'recorded_desc' else 'ASC'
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
        params.extend((limit, limit))
    # Text hits arrive unordered, so the page is chosen by its keys alone and
    # only its rows read their JSON columns. Bounding both orderings keeps each
    # sort to the page's rows.
    sql = (
        f'WITH page AS MATERIALIZED (SELECT r.id, {_RECORDED_KEY} AS recorded_key FROM {relation} '
        f'WHERE {predicate} ORDER BY recorded_key {direction}, r.id {direction}{bound}) '
        f'SELECT {"rec.payload, " if include_payload else ""}{_STORED_BODY if include_body else ""}'
        f'{_MEMORY_COLUMNS} '
        f'FROM page CROSS JOIN {database}.record_queries r ON r.id = page.id '
        f'CROSS JOIN {database}.records rec ON rec.id = page.id '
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
        return content[frame_length(origin, content, stored):]
    except ValueError:
        return None


def _pending_classifications(reader, record_ids: list[str]) -> set[str]:
    """The page's records that still have a classification stage queued.

    One query for the page, like its creators: readiness is a per-record
    answer but never a per-record round trip.
    """
    if not record_ids:
        return set()
    conn = reader._connection()
    placeholders = ','.join('?' for _ in record_ids)
    return {
        str(row['record_id']) for row in conn.execute(
            f"SELECT record_id FROM projection_outbox WHERE op = 'classify' "
            f'AND record_id IN ({placeholders})',
            tuple(record_ids),
        )
    }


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


def _corpus_predicate(filters: Filters, selection) -> tuple[list[str], list[Any]]:
    """The WHERE clauses a corpus page and its statistics share, over alias ``c``."""
    from daecore.retrieval.selection import ChunkSelection

    allowed = (ChunkSelection.corpus(state=None if filters.archived else 'live')
               & ChunkSelection.workspaces(selection.workspace_ids))
    clauses = [f'({allowed.sql})']
    params: list[Any] = list(allowed.parameters)
    if filters.recorded_from is not None or filters.recorded_to is not None:
        # A passage known only by when it was first indexed has no date to bound.
        clauses.append(dated_sql('c'))
    if filters.recorded_from is not None:
        clauses.append('c.timeline_at >= ?')
        params.append(filters.recorded_from)
    if filters.recorded_to is not None:
        clauses.append('c.timeline_at <= ?')
        params.append(filters.recorded_to)
    if filters.facet is not None and filters.strict:
        strong, strong_params = _corpus_facet_sql(filters.facet)
        clauses.append(strong)
        params.extend(strong_params)
    elif filters.facet is not None:
        clauses.append('EXISTS (SELECT 1 FROM json_each(c.content_types) ct WHERE ct.value = ?)')
        params.append(filters.facet)
    if filters.scored is not None:
        scored, scored_params = _corpus_chunk_sql(_scored_sql)
        clauses.append(scored if filters.scored else f'NOT {scored}')
        params.extend(scored_params)
    if filters.source_provider is not None:
        clauses.append('c.source = ?')
        params.append(filters.source_provider)
    if filters.origin_workspace is not None:
        clauses.append('c.workspace_id = ?')
        params.append(filters.origin_workspace)
    return clauses, params


def _corpus_rows(searcher, selection, filters: Filters, *, order: str, after: tuple[str, str] | None, limit: int | None, membership: bytes | None = None):
    """Ordered passage rows whose text the caller reads with ``hydrate_text_rows``."""
    conn = searcher.conn
    direction = 'DESC' if order == 'recorded_desc' else 'ASC'
    # A passage orders by its own date, else its document's date; one known
    # only by when its revision was first indexed comes after every date.
    key = sort_key_sql('c', descending=direction == 'DESC')
    clauses, predicate_params = _corpus_predicate(filters, selection)
    params: list[Any] = [*predicate_params]
    if after is not None:
        comparison = '<' if direction == 'DESC' else '>'
        clauses.append(f'({key}, c.id) {comparison} (?, ?)')
        params.extend(after)
    relation = ('search_occurrences c' if membership is None else
                'daecore_matches(?) m CROSS JOIN search_occurrences c ON c.atom_id=m.atom_id')
    if membership is not None:
        params.insert(0, membership)
    page_sql = (
        f'SELECT c.id, {key} AS recorded_key, c.timeline_at, c.timeline_basis, c.timeline_precision FROM {relation} '
        f'WHERE {" AND ".join(clauses)} ORDER BY recorded_key {direction}, c.id {direction}'
    )
    if limit is not None:
        page_sql += ' LIMIT ?'
        params.append(limit)
    return conn.execute(
        f'WITH page AS MATERIALIZED ({page_sql}) '
        'SELECT c.id, c.content_ref, c.header_length, c.source, c.source_path, c.section_path, c.workspace_id, '
        'c.content_types, c.facet_posteriors, c.classifier_version, c.tau_version, c.corpus_state, '
        'page.timeline_at, page.timeline_basis, page.timeline_precision, page.recorded_key, '
        f"{STORED_BASIS_SQL.format(alias='c')} AS stored_basis FROM page JOIN chunks c ON c.id = page.id "
        f'ORDER BY page.recorded_key {direction}, page.id {direction}',
        tuple(params),
    ).fetchall()


class _Snapshot:
    """Both lanes' read transactions plus the state digest a cursor binds to."""

    def __init__(self, *, searcher, memory_backend, selection, policy_snapshot, stack: ExitStack,
                 wants_corpus: bool = True, wants_memory: bool = True, wants_links: bool = False,
                 include_metadata: bool = True) -> None:
        from daecore.storage.index import metadata

        self.policy = policy_snapshot()
        self._access = access_binding(self.policy)
        self.degradations: list[str] = []
        # Link reads need the index whatever lanes the population reads: the
        # status cache and memory's written links live there.
        reads_index = (wants_corpus and selection.workspace_ids) or wants_links
        self.searcher = searcher if (reads_index and searcher is not None) else None
        self.links_readable = self.searcher is not None
        # An unreadable corpus lane only degrades a population that reads it.
        # A request whose workspace does not resolve has no corpus lane at all,
        # which is a lane left unread rather than a lane holding nothing.
        if wants_corpus and not selection.workspace_ids:
            self.degradations.append('corpus_workspace_unresolved')
        elif searcher is None and selection.workspace_ids and wants_corpus:
            self.degradations.append('corpus_index_unavailable')
        index_state = None
        if self.searcher is not None:
            index_revision = stack.enter_context(self.searcher.read_snapshot(
                workspace_ids=selection.workspace_ids or None, include_memory=False, include_vectors=False,
            ))
            index_state = [self.searcher.resolved_db_path, metadata.get_meta(self.searcher.conn, 'rebuild_nonce'),
                           index_revision]
        present = wants_memory and memory_backend is not None and memory_backend.store_path.exists()
        self.reader = stack.enter_context(memory_backend.query_snapshot()) if present else None
        if not present and wants_memory:
            self.degradations.append('memory_store_unavailable')
        # Facets, citation counts and attribution can change without changing
        # relevance eligibility. Metadata pages bind the full record revision.
        self.memory_revision = ((self.reader.record_revision() if include_metadata else self.reader.query_revision())
                                if self.reader else None)
        self.state = digest([index_state, self.memory_revision, self._access])
        # The served search revision names the generation read; the index's
        # location is host state and stays out of every packet.
        self.index_revision = index_state[2] if index_state else None
        self._memory_backend = memory_backend if wants_memory else None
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
        self.reader.attach_query_snapshot(self.searcher.conn, include_metadata=True)
        return self.searcher.conn, self.link_scopes(selection), self.link_roots()

    def link_roots(self) -> dict[str, str]:
        return {entry['workspace_id']: entry['root_path'] for entry in self.policy['registry']['workspaces']
                if entry.get('root_path')}

    def recheck(self) -> None:
        if access_binding(self._policy_snapshot()) != self._access or (
            (self._memory_backend is not None and self._memory_backend.store_path.exists()) != self._present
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
                  link_read=None, limits=None, clock=time.monotonic):
    """Compact per-record facts for the memory population, or an incomplete marker.

    ``facets`` holds the stored labels; ``strict_facets`` the contract cut
    over the stored posteriors, None for a record the current classifier
    did not score.
    """
    from daecore.memory.records.coordinates import has_complete_facet_stamp
    from daecore.memory.records.schema import revision_is_current
    from daecore.retrieval.presentation import strong_facets

    facts: list[dict[str, Any]] = []
    # One row past the cap is what proves the population exceeds it, so the
    # query stops there instead of materializing a whole further batch.
    complete = True
    reason = None
    with closing(_memory_rows(reader, filters, consent=consent, now_text=now_text, order='recorded_asc',
                              after=None, limit=None if filters.query else limits.memory_records + 1,
                              include_body=filters.query is not None, link_read=link_read)) as cursor, (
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
                lifecycle, tier = _lifecycle_and_tier(row, owned=owned, now_text=now_text)
                facets = json.loads(row['content_types']) if row['content_types'] else []
                posteriors = json.loads(row['facet_posteriors']) if row['facet_posteriors'] else None
                facts.append({
                    'id': record_id, 'type': 'owned' if owned else 'imported', 'current': current,
                    'facets': facets,
                    'strict_facets': strong_facets({
                        'facet_posteriors': posteriors, 'classifier_version': row['classifier_version'],
                        'tau_version': row['tau_version'],
                    }),
                    'lifecycle': lifecycle, 'tier': tier, 'source_provider': row['source_provider'],
                    'workspace_id': row['workspace_id'],
                    # The same predicate browse items and inspect derive from.
                    'stamped': has_complete_facet_stamp(
                        facets, posteriors, row['classifier_version'], row['tau_version'],
                    ),
                    'cited': int(row['citation_count'] or 0) > 0,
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
    event_types = tuple(_EVENT_TYPE_ACTION) if include_contributors else ('created',)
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
                    'action': _EVENT_TYPE_ACTION[str(row['event_type'])],
                    'client': row['client'], 'model': row['model'],
                    'creator': str(row['event_type']) == 'created',
                })
    return out, True, None


def _corpus_facts(searcher, selection, filters: Filters, dimensions: tuple[str, ...], *,
                  confirmed_ids=None, max_groups=100) -> dict[str, Any]:
    conn = searcher.conn
    clauses, params = _corpus_predicate(filters, selection)
    if confirmed_ids is not None:
        clauses.append('c.id IN (SELECT value FROM json_each(?))')
        params.append(json.dumps(confirmed_ids))
    where = ' AND '.join(clauses)
    total = int(conn.execute(f'SELECT COUNT(*) FROM search_occurrences c WHERE {where}', tuple(params)).fetchone()[0])
    by_facet = {
        str(row[0]): int(row[1]) for row in conn.execute(
            f'SELECT ct.value, COUNT(DISTINCT c.id) FROM search_occurrences c, json_each(c.content_types) ct '
            f'WHERE {where} GROUP BY ct.value', tuple(params),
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
        strong, strong_params = _corpus_facet_sql(facet)
        counters.append(f'SUM(CASE WHEN {strong} THEN 1 ELSE 0 END)')
        counter_params.extend(strong_params)
    scored, scored_params = _corpus_chunk_sql(_scored_sql)
    counters.append(f'SUM(CASE WHEN {scored} THEN 1 ELSE 0 END)')
    counter_params.extend(scored_params)
    counts = conn.execute(
        f'SELECT {", ".join(counters)} FROM search_occurrences c WHERE {where}', (*counter_params, *params),
    ).fetchone()
    by_strict_facet: dict[str | None, int] = {
        facet: int(counts[index] or 0) for index, facet in enumerate(labels) if int(counts[index] or 0)
    }
    unscored = total - int(counts[len(labels)] or 0)
    if unscored:
        by_strict_facet[None] = unscored
    return {'total': total, 'by_facet': by_facet, 'by_strict_facet': by_strict_facet,
            'groups': _corpus_group_counts(conn, where, params, dimensions, max_groups=max_groups) if dimensions else []}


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
        clauses, params = _corpus_predicate(filters, selection)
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
    if dimension == 'record_type':
        return [fact['type']]
    if dimension == 'source_provider':
        return [fact['source_provider'] if fact['type'] != 'owned' else _INAPPLICABLE]
    if dimension == 'facet':
        return list(dict.fromkeys(fact['facets'])) or [_INAPPLICABLE]
    if dimension == 'strict_facet':
        # A record the current classifier never scored is an explicit null
        # bucket, like unknown attribution.
        return [None] if fact['strict_facets'] is None else list(fact['strict_facets'])
    if dimension == 'lifecycle':
        return [fact['lifecycle']]
    if dimension == 'tier':
        return [fact['tier']]
    if dimension == 'origin_workspace':
        return [fact['workspace_id']]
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
    overlapping = bool(contributor_dims) or 'facet' in dimensions or 'strict_facet' in dimensions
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


def _corpus_group_counts(conn, where: str, params: list, dimensions: tuple[str, ...], *, max_groups) -> list[dict[str, Any]]:
    """Count requested joint values on occurrences, under the existing SQL budget.

    Multi-label dimensions expand per occurrence before aggregation. Distinct
    identities prevent repeated stored labels from inflating a bucket; no
    product of marginal counts can reconstruct this correlation.
    """
    expressions = {'record_type': "'corpus'", 'source_provider': 'c.source',
                   'origin_workspace': 'c.workspace_id'}
    joins, join_params = [], []
    if 'facet' in dimensions:
        joins.append('LEFT JOIN json_each(c.content_types) loose ON 1')
        expressions['facet'] = 'loose.value'
    if 'strict_facet' in dimensions:
        joins.append('JOIN chunks ch ON ch.id=c.id')
        labels = []
        for facet in FACETS:
            strong, strong_params = _strong_facet_sql(
                facet, version_expr='ch.classifier_version', tau_expr='ch.tau_version',
                posterior_expr=lambda role: f"json_extract(ch.facet_posteriors, '$.{role}')",
                posterior_type_expr=lambda role: f"json_type(ch.facet_posteriors, '$.{role}')",
            )
            labels.append(f"CASE WHEN {strong} THEN '{facet}' END")
            join_params.extend(strong_params)
        joins.append(f"LEFT JOIN json_each(json_array({', '.join(labels)})) strong ON strong.value IS NOT NULL")
        expressions['strict_facet'] = 'strong.value'
    selected = [expressions.get(dimension, "'inapplicable'") for dimension in dimensions]
    columns = ', '.join(str(index + 1) for index in range(len(dimensions)))
    rows = conn.execute(
        f"SELECT {', '.join(selected)}, COUNT(DISTINCT c.id) FROM search_occurrences c "
        f"{' '.join(joins)} WHERE {where} GROUP BY {columns} LIMIT ?",
        (*join_params, *params, max_groups + 1),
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


class _StatsRead(TypedDict):
    population: dict
    unit: str
    snapshot: dict
    degradations: list[str]


class CompleteStatsRead(_StatsRead):
    complete: Literal[True]
    totals: dict
    attribution: dict
    classification: dict
    citations: dict
    facets: dict
    links: NotRequired[dict]
    groups: NotRequired[dict]


class IncompleteStatsRead(_StatsRead):
    complete: Literal[False]
    reason: str


def _confirmed_corpus(searcher, selection, filters, *, deadline, clock):
    """Confirm once; every aggregate and the link-file population use these ids."""
    from daecore.storage.index.payloads import hydrate_text_rows

    membership = searcher.exact_membership(filters.query)
    confirmed = []
    after = None
    with TextMatcher() as matcher:
        while True:
            if clock() >= deadline:
                raise _StatsBudgetExceeded
            rows = _corpus_rows(searcher, selection, filters, order='recorded_asc', after=after,
                                limit=100, membership=membership)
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
                group_by: tuple[str, ...] = (), limits: StatsLimits = DEFAULT_STATS_LIMITS,
                clock: Callable[[], float] = time.monotonic) -> CompleteStatsRead | IncompleteStatsRead:
    """Exact counts over the eligible population, plus optional breakdowns."""
    from daecore.memory.canonical.errors import MemoryQueryChanged
    from daecore.retrieval.searcher import RetrievalStateChanged
    from daecore.storage.database import ReadPoolUnavailable

    started = clock()
    try:
        with ExitStack() as stack:
            snapshot = _Snapshot(searcher=searcher, memory_backend=memory_backend, selection=selection,
                                 policy_snapshot=policy_snapshot, stack=stack, wants_corpus=filters.wants_corpus,
                                 wants_memory=filters.wants_memory, wants_links=filters.links is not None)
            facts: list[dict[str, Any]] = []
            complete, reason = True, None
            # A lane the population needs that cannot be opened is not a
            # lane with zero records: the count is incomplete and says why.
            if 'memory_store_unavailable' in snapshot.degradations:
                complete, reason = False, 'the memory store could not be opened'
            elif 'corpus_index_unavailable' in snapshot.degradations:
                complete, reason = False, (
                    'the source index could not be opened; count memory alone with id_prefix mem_ and imp_'
                )
            elif 'corpus_workspace_unresolved' in snapshot.degradations:
                complete, reason = False, (
                    'this directory resolves to no workspace, so no source passages were counted; '
                    'name a workspace, or count memory alone with id_prefix mem_ and imp_'
                )
            contributions: dict[str, list[dict[str, Any]]] = {}
            corpus = None
            confirmed_ids = None
            deadline = started + limits.seconds
            try:
                with _sql_budget((snapshot.reader._connection() if snapshot.reader else None,
                                  snapshot.searcher.conn if snapshot.searcher else None), deadline, clock=clock):
                    if complete and snapshot.reader is not None and filters.wants_memory:
                        facts, complete, reason = _record_facts(
                            snapshot.reader, filters, consent=snapshot.policy['consent'], now_text=_now_text(),
                            budget_deadline=started + limits.seconds,
                            link_read=snapshot.link_read(filters, selection), limits=limits, clock=clock,
                        )
                    if snapshot.reader is not None and facts and complete:
                        contributions, complete, reason = _contributions(
                            snapshot.reader, {fact['id'] for fact in facts},
                            budget_deadline=started + limits.seconds,
                            include_contributors=bool(set(group_by or ()) & _CONTRIBUTOR_DIMENSIONS), clock=clock,
                        )
                    if complete and snapshot.searcher is not None and filters.wants_corpus:
                        if filters.query:
                            confirmed_ids = _confirmed_corpus(snapshot.searcher, selection, filters,
                                                              deadline=deadline, clock=clock)
                        corpus = _corpus_facts(snapshot.searcher, selection, filters, group_by,
                                               confirmed_ids=confirmed_ids, max_groups=limits.groups)
            except _StatsBudgetExceeded:
                complete, reason = False, 'the aggregate exceeded its time budget'
            spent = clock() - started
            # Link counts read the index whatever lanes the population reads,
            # in the time the counts above left. Running out of it omits only
            # the optional links report; every other count stays exact.
            links = None
            if complete:
                links, missing = _link_counts(searcher, snapshot, filters, selection, facts, deadline=deadline,
                                              confirmed_ids=confirmed_ids, clock=clock)
                if missing is not None:
                    snapshot.degradations.append(missing)
            snapshot.recheck()
        result: dict[str, Any] = {
            'population': {'state': filters.state, 'id_prefix': list(filters.lanes),
                           'workspaces': list(selection.workspace_ids), 'filters': _plain(filters.public)},
            'unit': 'records',
            'snapshot': {'memory_revision': snapshot.memory_revision, 'index_revision': snapshot.index_revision},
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
        imported = [fact for fact in facts if fact['type'] == 'imported']
        creators = {fact['id']: next((item for item in contributions.get(fact['id'], []) if item['creator']), None)
                    for fact in facts}
        known_model = sum(1 for fact in facts if creators[fact['id']] and creators[fact['id']]['model'] is not None)
        known_client = sum(1 for fact in facts if creators[fact['id']] and creators[fact['id']]['client'] is not None)
        corpus_total = corpus['total'] if corpus else 0
        owned_current = [fact for fact in owned if fact['current']]
        measures = {
            'totals': {'records': len(facts) + corpus_total, 'owned': len(owned), 'imported': len(imported),
                       'corpus': corpus_total},
            'attribution': {
                'creator_model': {'known': known_model, 'unknown': len(facts) - known_model, 'inapplicable': corpus_total},
                'creator_client': {'known': known_client, 'unknown': len(facts) - known_client, 'inapplicable': corpus_total},
                'note': ('the generic host-agent producer fallback counts as unknown client unless a retained '
                         'event names the actual client'),
            },
            # Both coverage blocks name their own denominator: this one counts
            # every owned revision the population holds, retired ones included,
            # while citations count only current bodies.
            'classification': {'complete': sum(1 for fact in owned if fact['stamped']),
                               'incomplete': sum(1 for fact in owned if not fact['stamped']),
                               'population': len(owned),
                               'unit': 'owned records of any state carrying a complete stamp from any classifier'},
            'citations': {'cited': sum(1 for fact in owned_current if fact['cited']), 'population': len(owned_current),
                          'unit': 'owned current records with at least one citation'},
            'facets': _facet_report(facts, corpus),
        }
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
