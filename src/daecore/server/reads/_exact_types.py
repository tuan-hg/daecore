"""Exact-read result contracts, cursor positions and grouping vocabulary."""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any, Literal, NotRequired, TypedDict

from daecore import read_vocabulary as vocabulary
from daecore.classifier import agent_contract as classifier
from daecore.memory.filtering import (
    Filters,
    plain_filter,
)
from daecore.memory.name_state import FileNameMatch
from daecore.server.reads.pagination import (
    PageError,
    encode_cursor,
)
from daecore.storage.index.text_match import (
    MatchSpan,
)

ORDERS = ('newest_first', 'oldest_first')
# Contribution actions name the retained event types they stand for.
GROUP_DIMENSIONS = vocabulary.placed(vocabulary.GROUP, classifier.GROUP_DIMENSIONS,
                                     after=classifier.GROUP_DIMENSIONS_FOLLOW)
GROUP_DIMENSIONS_MAX = 2
_CONTRIBUTOR_DIMENSIONS = frozenset({'contributor_client', 'contributor_model', 'contributor_action'})
_INAPPLICABLE = 'inapplicable'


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
    invalid_at: str | None = None
    memory_revision: str | None = None
    memory_facts: dict | None = None
    named_file: str | None = None
    named_file_match: FileNameMatch | None = None


@dataclass(frozen=True)
class ExactMatch:
    id: str
    position: Position
    body: str
    first_span: MatchSpan | None
    facts: RecordFacts


@dataclass(frozen=True)
class Continuation:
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
    _continuation: Continuation = field(repr=False)
    totals: dict | None = None
    name_metadata: dict | None = None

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
    _continuation: Continuation = field(repr=False)
    # The whole population's exact counts from this page's snapshot, when asked.
    totals: dict | None = None
    name_metadata: dict | None = None

    def prefix(self, count: int | None = None) -> ExactPrefix:
        count = len(self.matches) if count is None else count
        if type(count) is not int or not 0 <= count <= len(self.matches):
            raise ValueError('prefix count must select available matches')
        if count == 0 and self.matches:
            raise ValueError('a nonempty page cannot deliver zero matches')
        full = count == len(self.matches)
        resume = self._continuation.resume if full else self.matches[count - 1].position
        positions = self.positions if full else tuple(
            position for position in self.positions if within(position, resume, self.request.order))
        omissions = tuple(item for item in self.omissions if item.position in positions)
        codes = tuple(dict.fromkeys((*self.degradations, *(item.code for item in omissions))))
        return ExactPrefix(self.request, self.workspace_ids, self.matches[:count], positions, omissions,
                           codes, replace(self._continuation, resume=resume), self.totals, self.name_metadata)


@dataclass(frozen=True)
class StatsLimits:
    groups: int = 100

    def __post_init__(self):
        if type(self.groups) is not int or not 1 <= self.groups <= 100:
            raise ValueError('a statistics page holds between 1 and 100 groups')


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
    labels: NotRequired[dict]
    links: NotRequired[dict]
    groups: NotRequired[dict]
    cursor: NotRequired[str]
    # Internal binding for fitting a group page; never copied into the reply.
    _group_page: NotRequired[dict]


class IncompleteStatsRead(_StatsRead):
    complete: Literal[False]
    reason: str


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


def continuation_for(prefix: ExactPrefix) -> str | None:
    binding = prefix._continuation
    if binding.resume is None:
        return None
    return encode_cursor(binding.request, binding.state, [binding.resume.sort_at, binding.resume.id],
                         kind=binding.kind, now=binding.now)


def within(position: Position, frontier: Position, order: str) -> bool:
    return position >= frontier if order == 'newest_first' else position <= frontier
