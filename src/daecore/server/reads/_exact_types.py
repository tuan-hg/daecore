"""Exact-read result contracts and cursor positions."""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Literal, NotRequired, TypedDict

from daecore.memory.canonical.recall_returns import RecallReturnFacts
from daecore.memory.name_state import FileNameMatch
from daecore.request_deadline import ReadBudgetExceeded
from daecore.server.reads.pagination import encode_cursor
from daecore.storage.index.text_match import MatchSpan

from ._exact_request import Request

# The contributor dimensions keep one retained event's client, model and action together.
_CONTRIBUTOR_DIMENSIONS = frozenset({'contributor_client', 'contributor_model', 'contributor_action'})


@dataclass(frozen=True)
class PageLimits:
    max_positions: int = 20
    ordinary_confirmations: int = 200
    identifier_confirmations: int = 1_000
    # A page of links lists at most this many, taken from its records in order.
    max_links: int = 50

    def __post_init__(self):
        if type(self.max_positions) is not int or not 1 <= self.max_positions <= 20:
            raise ValueError('max_positions must be between 1 and 20')
        if type(self.max_links) is not int or not 1 <= self.max_links <= 50:
            raise ValueError('max_links must be between 1 and 50')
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
    invalid_at: str | None = None
    memory_revision: str | None = None
    memory_facts: dict | None = None
    recall_returns: RecallReturnFacts | None = None
    named_file: str | None = None
    named_file_match: FileNameMatch | None = None
    # For each link condition, in its order: the distinct held items linked that way, and those links.
    link_counts: tuple[tuple[int, int], ...] | None = None


@dataclass(frozen=True)
class ExactMatch:
    id: str
    position: Position
    body: str
    first_span: MatchSpan | None
    facts: RecordFacts
    # The note whose words matched, when the memory's own text did not.
    matched_note: str | None = None


@dataclass(frozen=True)
class Continuation:
    request: str
    state: dict[str, str]
    kind: str
    now: str | None
    # A record position, or for a listing of links the link after which it continues.
    resume: Position | LinkResume | None


@dataclass(frozen=True)
class ExactPrefix:
    request: Request
    workspace_ids: tuple[str, ...]
    matches: tuple[ExactMatch, ...]
    positions: tuple[Position, ...]
    omissions: tuple[Omission, ...]
    degradations: tuple[str, ...]
    _continuation: Continuation = field(repr=False)
    totals: dict | None = None
    name_metadata: dict | None = None


@dataclass(frozen=True)
class ExactPage:
    request: Request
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
            position for position in self.positions if within(position, resume, self.request.direction))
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
    unit: str
    snapshot: dict
    degradations: list[str]


class CompleteStatsRead(_StatsRead):
    complete: Literal[True]
    totals: dict
    measure: NotRequired[dict]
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


@dataclass(frozen=True)
class LinkResume:
    """Where a listing of links continues: after the record at ``after`` (from the start when None), and
    for the record ``within``, the next one read, past its first ``listed`` links."""

    after: Position | None
    within: str = ''
    listed: int = 0

    def encoded(self) -> list:
        return [self.after.sort_at if self.after else None, self.after.id if self.after else None,
                self.within, self.listed]

    @classmethod
    def decoded(cls, value) -> LinkResume:
        if (not isinstance(value, list) or len(value) != 4 or not isinstance(value[2], str)
                or type(value[3]) is not int or value[3] < 0 or (value[3] > 0) != bool(value[2])):
            raise ValueError('invalid link position')
        if value[0] is None and value[1] is None:
            return cls(None, value[2], value[3])
        if not all(isinstance(part, str) for part in value[:2]):
            raise ValueError('invalid link position')
        return cls(Position(value[0], value[1]), value[2], value[3])


@dataclass(frozen=True)
class ListedLink:
    """One link of a listing, found on ``record``, and where the listing continues after it."""

    row: object
    record: str
    resume: LinkResume


@dataclass(frozen=True)
class LinkPage:
    """A page of links: the links of the page's records that meet the one condition, in record order."""

    request: Request
    workspace_ids: tuple[str, ...]
    links: tuple[ListedLink, ...]
    degradations: tuple[str, ...]
    _continuation: Continuation = field(repr=False)
    totals: dict | None = None
    name_metadata: dict | None = None

    def prefix(self, count: int | None = None) -> LinkPage:
        """The page's first ``count`` links, continuing after the last of them."""
        count = len(self.links) if count is None else count
        if type(count) is not int or not 0 <= count <= len(self.links) or (count == 0 and self.links):
            raise ValueError('a prefix selects available links, at least one of a nonempty page')
        if count == len(self.links):
            return self
        return replace(self, links=self.links[:count],
                       _continuation=replace(self._continuation, resume=self.links[count - 1].resume))


def continuation_for(prefix: ExactPrefix | LinkPage) -> str | None:
    """The cursor that continues after ``prefix``, or None when nothing follows it."""
    binding = prefix._continuation
    if binding.resume is None:
        return None
    # Exact counts ride along, so later pages need not count the whole population again.
    totals = prefix.totals if prefix.totals is not None and 'complete' not in prefix.totals else None
    if isinstance(binding.resume, LinkResume):
        return encode_cursor(binding.request, binding.state, binding.resume.encoded(), kind=binding.kind,
                             now=binding.now, totals=totals)
    return encode_cursor(binding.request, binding.state, [binding.resume.sort_at, binding.resume.id],
                         kind=binding.kind, now=binding.now, totals=totals)


def within(position: Position, frontier: Position, order: str) -> bool:
    return position >= frontier if order == 'newest_first' else position <= frontier


class IncompleteCount(Exception):
    """The population cannot be counted whole, so nothing is counted; the message is the reason the reply gives."""


def check_deadline(clock, deadline: float) -> None:
    """Stop a count whose time has run out, by the clock the count was given."""
    if clock() >= deadline:
        raise ReadBudgetExceeded
