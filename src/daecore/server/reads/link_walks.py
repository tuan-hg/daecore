"""Link walks: pages over citations and written links, breadth first, resumable by cursor.

A walk starts from one root and follows links outgoing, incoming or both, to
the requested depth. Each page reads what is committed when it runs, through a
graph opened for that page alone; no read transaction is held between pages.
An item appears once at its earliest discovery depth. Items of one depth
expand in id order. Every selected occurrence on an expanded item is emitted
once, including links to already reached items. A scoped file or heading read
can name exact endpoints without adding them to the traversal.

The walk's state -- the expansions still pending and every item reached --
stays in a continuation cache owned by the serving process; the cursor names
it. A cursor binds the normalized request, the reader's access epoch and the
index generation: a changed scope or a retired generation restarts the walk
rather than returning a false complete result. A page reports when the links
the walk can see changed since its first page, and the flag stays set.

A page ends ``partial`` with a cursor when a page limit binds, ``complete``
when the requested depth is exhausted, and ``limit_reached`` when a per-walk
ceiling binds; an exhausted allowance is never reported as complete.
"""

from __future__ import annotations

import json
import secrets
import sys
import threading
import time
from collections import Counter, OrderedDict
from collections.abc import Callable, Mapping
from contextlib import AbstractContextManager
from dataclasses import dataclass, field, fields, is_dataclass, replace
from typing import Any, Literal, Protocol

from daecore import read_posture
from daecore.link_contract import (
    DEFAULT_LINK_KINDS,
    LINK_DIRECTIONS,
    LINK_KINDS,
    SUPPORT_PRIORITY,
    LinkDirection,
    LinkKind,
    LinkSide,
)
from daecore.request_deadline import (
    ReadBudgetExceeded,
    check_read_budget,
    current_read_budget,
    read_budget,
)
from daecore.server.reads.pagination import PageError, decode_cursor, digest, encode_cursor

DEPTH_MAX = 3
CURSOR_KIND = 'explore_link'
Direction = LinkDirection
Status = Literal['partial', 'complete', 'limit_reached']


@dataclass(frozen=True, slots=True)
class PageLimits:
    """What one page may hold and spend."""

    items: int = 60
    links: int = 256
    # Every rendered field, including metadata, links and the continuation.
    bytes: int = 24_000
    visited: int = 128
    examined: int = 512


@dataclass(frozen=True, slots=True)
class WalkLimits:
    """What a whole walk may spend."""

    visited: int = 512
    examined: int = 2_048


PAGE_LIMITS = PageLimits()
WALK_LIMITS = WalkLimits()


@dataclass(frozen=True, slots=True)
class WalkRequest:
    """One normalized walk request: the root as the caller named it."""

    root: str
    direction: Direction = 'both'
    max_depth: int = 2
    kinds: tuple[LinkKind, ...] = DEFAULT_LINK_KINDS
    include: tuple[str, ...] = ()
    workspaces: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        from daecore.server.refusals import InvalidField

        if not isinstance(self.root, str) or not self.root.strip():
            raise InvalidField('root', 'a walk starts from one id or workspace path')
        if self.direction not in LINK_DIRECTIONS:
            raise InvalidField('direction', 'direction must be out, in or both')
        if type(self.max_depth) is not int or not 1 <= self.max_depth <= DEPTH_MAX:
            raise InvalidField('max_depth', f'max_depth must be 1 to {DEPTH_MAX}')
        if any(kind not in LINK_KINDS for kind in self.kinds):
            raise InvalidField('kinds', 'kinds must contain only ' + ', '.join(LINK_KINDS))
        if any(option != 'excerpts' for option in self.include):
            raise InvalidField('include', 'include accepts excerpts')
        object.__setattr__(self, 'kinds', tuple(kind for kind in LINK_KINDS if kind in self.kinds))
        object.__setattr__(self, 'include', ('excerpts',) if self.include else ())

    @property
    def digest(self) -> str:
        return digest([
            'walk', self.root, self.direction, self.max_depth, list(self.kinds), list(self.include), list(self.workspaces),
        ])


@dataclass(frozen=True, slots=True)
class Link:
    """One link between two items, in its own direction: ``source`` cites,
    links to or contains ``target``. ``detail`` carries what the link says: a
    citation's status and where its file probably moved, a written link's form,
    match and written text."""

    kind: str
    source: str
    target: str
    detail: Mapping[str, Any] = field(default_factory=dict)
    occurrence: tuple = ()

    @property
    def identity(self) -> tuple:
        """Stable endpoints and the owner/revision/position of this assertion."""
        return self.source, self.kind, self.target, *self.occurrence


@dataclass(frozen=True, slots=True)
class Step:
    """One thing an expansion examined, and the position that resumes after it.

    The exact endpoints of ``link`` need not include the expanded scope.
    ``reaches`` identifies the other side the selected traversal follows.
    """

    position: Any
    link: Link | None = None
    reaches: str | None = None
    skipped: str | None = None
    direction: LinkSide | None = None

    def side_from(self, item: str) -> LinkSide:
        """The discovery direction, independent of the canonical writer's scope."""
        assert self.link is not None
        return self.direction or ('out' if self.link.source == item else 'in')

    def followed_item(self, item: str) -> str:
        """The item actually followed, not every endpoint named by the link."""
        assert self.link is not None
        return self.reaches if self.reaches is not None else (
            self.link.target if self.side_from(item) == 'out' else self.link.source)


@dataclass(frozen=True, slots=True)
class Expanded:
    """What one expansion call examined: its steps in order, how many
    candidates it examined, and where the phase resumes (None: done)."""

    steps: tuple[Step, ...]
    examined: int
    resume: Any = None


@dataclass(frozen=True, slots=True)
class Reached:
    """One reached item, its private discovery path and its public presentation."""

    item: str
    kind: str
    depth: int
    path: tuple[str, ...]
    presentation: Mapping[str, Any] = field(default_factory=dict)


class WalkGraph(Protocol):
    """One page's reading of the graph, over one committed snapshot.

    Resume positions are shared with saved walk state; graph readers must
    return new positions rather than mutate an existing one.
    """

    def reading(self) -> AbstractContextManager:
        """Translate storage stops before the page handles them as a partial read."""

    def root(self, spec: str) -> tuple[str, str]:
        """The item a root names and its kind; raises WalkRootError when the
        reader cannot walk from it."""

    def phases(self, item: str, kind: str) -> tuple[str, ...]:
        """The expansions this item gets, in order."""

    def expand(self, item: str, kind: str, phase: str, resume: Any, *, examine: int) -> Expanded:
        """Examine the next links of one phase of one item."""

    def kind(self, item: str) -> str:
        """The kind of an item a link reached: memory or document."""

    def present(self, reached: Reached) -> Mapping[str, Any]:
        """One reached item as a page shows it, read from this snapshot."""

    def present_link(self, link: Link) -> tuple:
        """A fixed-direction link in the compact public form."""

    def root_part(self, root: str, item: str) -> tuple[str, ...] | None:
        """The section path of a heading inside the walk's root, else None."""

    def attention(self, link: Link) -> dict | None:
        """An observed problem and any actionable repair."""

    def links_revision(self) -> int:
        """The watermark of what this reader can walk."""


class WalkRootError(ValueError):
    """A root the reader cannot walk from; ``code`` is stable."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


class WalkRestart(RuntimeError):
    """The walk cannot continue from this cursor and must start again."""

    def __init__(self, code: str, message: str, *, field: str | None = None) -> None:
        super().__init__(message)
        self.code = code
        self.field = field


class SnapshotRetired(RuntimeError):
    """The read snapshot a page used was retired while it read; the page runs again."""


@dataclass(slots=True)
class _Expansion:
    item: str
    kind: str
    depth: int
    path: tuple[str, ...]
    phases: list[str]
    witnesses: tuple[str, ...] = ()
    resume: Any = None


@dataclass(slots=True)
class _Walk:
    id: str
    epoch: str
    generation: str
    started: str
    first_links: int
    root: str = ''
    frontier: list[_Expansion] = field(default_factory=list)
    later: list[_Expansion] = field(default_factory=list)
    reached: set[str] = field(default_factory=set)
    visited: set[str] = field(default_factory=set)
    examined: int = 0
    page: int = 0
    links_changed: bool = False
    seen: set[tuple] = field(default_factory=set)
    counted: set[tuple] = field(default_factory=set)
    levels: Counter[int] = field(default_factory=Counter)
    counts: Counter[tuple[str, str]] = field(default_factory=Counter)
    attention_total: int = 0
    aliases: dict[str, str] = field(default_factory=dict)
    used: float = 0.0

    def size(self) -> int:
        """Count retained objects, including graph positions and their text.

        State consists of dataclasses, containers and scalar values. Shared
        objects count once within a walk; walks are charged independently.
        This bounds retained state, not temporary page reads or allocator RSS.
        """
        seen: set[int] = set()

        def count(value) -> int:
            if id(value) in seen:
                return 0
            seen.add(id(value))
            size = sys.getsizeof(value)
            if is_dataclass(value):
                size += sum(count(getattr(value, member.name)) for member in fields(value))
            elif isinstance(value, Mapping):
                size += sum(count(key) + count(item) for key, item in value.items())
            elif isinstance(value, tuple | list | set | frozenset):
                size += sum(count(item) for item in value)
            return size

        return count(self)

    def copy(self) -> _Walk:
        return replace(
            self,
            frontier=[replace(expansion, phases=list(expansion.phases)) for expansion in self.frontier],
            later=[replace(expansion, phases=list(expansion.phases)) for expansion in self.later],
            reached=set(self.reached),
            visited=set(self.visited),
            seen=set(self.seen), counted=set(self.counted), levels=self.levels.copy(), counts=self.counts.copy(),
            aliases=dict(self.aliases),
        )


class ContinuationCache:
    """The walks a serving process can continue: at most ``walks`` of them and
    ``max_bytes`` of state, each for ``lifetime`` seconds after its last page.
    The least recently used walk is evicted first; a cursor naming an evicted
    or expired walk restarts it."""

    def __init__(
        self,
        *,
        walks: int = 32,
        max_bytes: int = 8 << 20,
        lifetime: float = 900.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._walks: OrderedDict[str, tuple[_Walk, int]] = OrderedDict()
        self._limit = walks
        self._max_bytes = max_bytes
        self._lifetime = lifetime
        self._clock = clock
        self._lock = threading.Lock()

    def take(self, walk_id: str) -> _Walk | None:
        """A copy of one walk's state, or None when it was evicted or expired."""
        with self._lock:
            self._expire()
            saved = self._walks.get(walk_id)
            return saved[0].copy() if saved is not None else None

    def can_retain(self, size: int) -> bool:
        """Whether one walk fits, before a response promises a continuation."""
        return self._limit > 0 and size <= self._max_bytes

    def publish(self, walk: _Walk, *, previous_page: int | None, retained_bytes: int) -> None:
        """Advance a cursor once, including its last page, after the read succeeds.

        Concurrent reads may start from one page; only the first to publish
        advances it. A loser must not overwrite the winner's continuation or
        disclose a second page with a different frontier.
        """
        with self._lock:
            self._expire()
            if previous_page is not None:
                current = self._walks.get(walk.id)
                if current is None:
                    raise WalkRestart('walk_expired', 'the walk is no longer available; restart without a cursor')
                if current[0].page != previous_page:
                    raise WalkRestart('cursor_stale', 'the cursor has already advanced; restart without it')
            if not retained_bytes:
                self._walks.pop(walk.id, None)
                return
            walk.used = self._clock()
            self._walks[walk.id] = (walk, retained_bytes)
            self._walks.move_to_end(walk.id)
            self._expire()
            while len(self._walks) > self._limit or (
                sum(size for _, size in self._walks.values()) > self._max_bytes
            ):
                self._walks.popitem(last=False)

    def discard(self, walk_id: str, *, page: int) -> None:
        """Discard only the version this failed reader observed."""
        with self._lock:
            current = self._walks.get(walk_id)
            if current is not None and current[0].page == page:
                del self._walks[walk_id]

    def __len__(self) -> int:
        with self._lock:
            self._expire()
            return len(self._walks)

    def _expire(self) -> None:
        now = self._clock()
        for walk_id in [key for key, (walk, _) in self._walks.items() if now - walk.used > self._lifetime]:
            del self._walks[walk_id]


@dataclass(frozen=True, slots=True)
class WalkPage:
    """One page of a walk: on the first page the root comes first."""

    root: str
    items: tuple[Reached, ...]
    skipped: Mapping[str, int]
    status: Status
    cursor: str | None
    links_changed: bool
    page: int
    links: tuple[tuple, ...] = ()
    levels: tuple[int, ...] = ()
    counts: Mapping[str, Any] = field(default_factory=dict)
    attention: tuple[dict, ...] = ()
    attention_total: int = 0
    aliases: dict[str, str] = field(default_factory=dict)
    names_pending: bool = False
    # Headings inside the root that this page's links name, by section path.
    root_parts: Mapping[str, tuple[str, ...]] = field(default_factory=dict)

    def payload(self) -> dict:
        """The shared map fields used for exact fitting and final publication."""
        return {
            'root': self.root, 'items': [dict(item.presentation) for item in self.items],
            'links': list(self.links), 'levels': list(self.levels), 'counts': dict(self.counts),
            **({'root_parts': {item: list(path) for item, path in self.root_parts.items()}} if self.root_parts else {}),
            'skipped': dict(self.skipped), 'complete': self.status == 'complete',
            'cursor': self.cursor, 'links_changed': self.links_changed,
            'attention': list(self.attention), 'attention_total': self.attention_total,
            **({'reason': 'limit_reached'} if self.status == 'limit_reached' else {}),
        }


def read_instant() -> str:
    """Now, as the fixed-precision text a cursor carries its read instant in."""
    from daecore.memory.records.schema import format_time, utc_now
    from daecore.time_utils import sortable_time

    return sortable_time(format_time(read_posture.content_time(utc_now)))


def walk_page(
    request: WalkRequest,
    *,
    cursor: str | None,
    open_graph: Callable[[], AbstractContextManager[WalkGraph]],
    epoch: str,
    generation: str,
    cache: ContinuationCache,
    validate_page: Callable[[WalkPage], None] | None = None,
    measure_page: Callable[[WalkPage], int] | None = None,
    limits: PageLimits = PAGE_LIMITS,
    ceilings: WalkLimits = WALK_LIMITS,
    clock: Callable[[], float] = time.monotonic,
) -> WalkPage:
    """Read one page of a walk: the first when ``cursor`` is None.

    ``epoch`` digests the reader's access (scope and consent) and
    ``generation`` names the index generation read; either changing since the
    walk began restarts it. Items, links and metadata are fitted together in
    their rendered form while the page's snapshot is open.
    """
    with read_budget(clock=clock):
        walk = _resume(request, cursor, cache=cache, epoch=epoch, generation=generation)
        for attempt in range(2):
            state = walk.copy() if walk is not None else None
            try:
                with open_graph() as graph:
                    if state is None:
                        with graph.reading():
                            state = _begin(request, graph, epoch=epoch, generation=generation)
                    page = _Page(request, state, graph, limits, ceilings, measure_page).read()
                break
            except SnapshotRetired:
                if attempt:
                    raise WalkRestart('retrieval_changed', 'the index kept changing while the page was read; retry') from None
            except ReadBudgetExceeded:
                raise WalkRestart('read_incomplete', 'the read deadline was reached before a page could start; retry') from None
            except WalkRestart:
                if walk is not None:
                    cache.discard(walk.id, page=walk.page)
                raise
        if page.status != 'partial':
            page = replace(page, cursor=None)
        if measure_page is not None:
            measure_page(page)
        state.aliases = dict(page.aliases)
        # Count the exact retained names after rendering, outside the cache lock.
        retained_bytes = state.size() if page.status == 'partial' else 0
        if retained_bytes and not cache.can_retain(retained_bytes):
            page = replace(page, status='limit_reached', cursor=None)
            retained_bytes = 0
        # Validate the final completion state before advancing its old cursor.
        if validate_page is not None:
            validate_page(page)
        cache.publish(state, previous_page=walk.page if walk is not None else None, retained_bytes=retained_bytes)
        return page


def _resume(request: WalkRequest, cursor: str | None, *, cache, epoch: str, generation: str) -> _Walk | None:
    if cursor is None:
        return None
    try:
        payload = decode_cursor(cursor, kind=CURSOR_KIND, frozen_time=True)
    except PageError as exc:
        raise WalkRestart(exc.code, str(exc), field=exc.field) from exc
    if payload['request'] != request.digest:
        raise WalkRestart('invalid_cursor', 'the cursor belongs to a different walk; restart without it')
    walk_id, page = payload['after']
    walk = cache.take(walk_id)
    if walk is None:
        raise WalkRestart('walk_expired', 'the walk expired or was evicted; restart without a cursor')
    if walk.epoch != epoch:
        cache.discard(walk_id, page=walk.page)
        raise WalkRestart('scope_changed', 'workspace access or consent changed; restart without a cursor')
    if walk.generation != generation:
        cache.discard(walk_id, page=walk.page)
        raise WalkRestart('generation_retired', 'the index was rebuilt; restart without a cursor')
    if str(walk.page) != page:
        raise WalkRestart('cursor_stale', 'the cursor is not the latest page of this walk; restart without it')
    return walk


def _with_row(links: tuple[tuple, ...], row: tuple) -> tuple[tuple, ...]:
    """Add a link row, or count it on the identical row this page already shows.

    Several written occurrences of one link look the same in the map, so a
    page shows the row once with how many occurrences it stands for.
    """
    detail = row[3] if len(row) > 3 else {}
    for index, shown in enumerate(links):
        shown_detail = dict(shown[3]) if len(shown) > 3 else {}
        occurrences = shown_detail.pop('occurrences', 1)
        if shown[:3] == row[:3] and shown_detail == detail:
            return (*links[:index], (*row[:3], {**detail, 'occurrences': occurrences + 1}), *links[index + 1:])
    return (*links, row)


def _begin(request: WalkRequest, graph: WalkGraph, *, epoch: str, generation: str) -> _Walk:
    item, kind = graph.root(request.root)
    walk = _Walk(
        id=secrets.token_hex(16), epoch=epoch, generation=generation,
        started=read_instant(), first_links=graph.links_revision(), root=item,
    )
    walk.reached.add(item)
    walk.frontier.append(_Expansion(item, kind, 0, (item,), list(graph.phases(item, kind))))
    return walk


@dataclass(slots=True)
class _Proposal:
    """What one occurrence would add to the page and the walk, gathered before any of it is taken."""

    link: Link | None
    skipped: str | None
    identity: tuple
    # The root count the occurrence adds: its key in the walk, and its category.
    counted: tuple | None
    # Whether the walk has not shown this occurrence yet.
    new: bool
    row: tuple | None = None
    attention: dict | None = None
    # The item it reaches for the first time, and what expanding that item reads.
    item: Reached | None = None
    phases: tuple[str, ...] = ()
    # The root's headings its link row names.
    parts: dict[str, tuple[str, ...]] = field(default_factory=dict)


class _Page:
    """Accept each occurrence and its reached item atomically, after exact fitting."""

    def __init__(self, request, walk, graph, limits, ceilings, measure_page) -> None:
        self.request, self.walk, self.graph = request, walk, graph
        self.limits, self.ceilings = limits, ceilings
        self.measure_page = measure_page or (lambda page: len(json.dumps(page.payload(), ensure_ascii=False).encode('utf-8')))
        self.items: list[Reached] = []
        self.links: list[tuple] = []
        self.attention: list[dict] = []
        self.skipped: Counter[str] = Counter()
        self.names_pending = False
        self.root_parts: dict[str, tuple[str, ...]] = {}
        self.visited = self.examined = 0
        self.checked: set[str] = set()
        self.cursor: str | None = None

    def _parts(self, row: tuple | None) -> dict[str, tuple[str, ...]]:
        """The root's headings a link row names, so a reader can count links into them as links into the root."""
        if row is None:
            return {}
        parts = {}
        for endpoint in (row[0], row[2]):
            if endpoint and (path := self.graph.root_part(self.walk.root, endpoint)) is not None:
                parts[endpoint] = path
        return parts

    def _snapshot(self, status='partial', **changes) -> WalkPage:
        counts: dict[str, Any] = {}
        for (kind, direction), count in self.walk.counts.items():
            if kind == 'outside':
                counts[kind] = count
            else:
                counts.setdefault(kind, {})[direction] = count
        page = WalkPage(
            root=self.walk.root, items=tuple(self.items), links=tuple(self.links),
            levels=tuple(self.walk.levels[depth] for depth in range(max(self.walk.levels, default=0) + 1)),
            counts=counts, attention=tuple(self.attention), attention_total=self.walk.attention_total,
            skipped=dict(self.skipped), status=status, cursor=self.cursor if status == 'partial' else None,
            links_changed=self.walk.links_changed, page=self.walk.page, aliases=dict(self.walk.aliases),
            names_pending=self.names_pending, root_parts=dict(self.root_parts),
        )
        return replace(page, **changes) if changes else page

    def _fits(self, page: WalkPage) -> bool:
        check_read_budget()
        size = self.measure_page(page)
        # A root-only complete reply adds an explanatory note. Charge it too.
        if page.page == 1 and not page.links:
            size = max(size, self.measure_page(replace(page, status='complete', cursor=None)))
        check_read_budget()
        return size <= self.limits.bytes

    def read(self) -> WalkPage:
        walk = self.walk
        walk.page += 1
        self.cursor = encode_cursor(self.request.digest, digest([walk.epoch, walk.generation]),
                                    [walk.id, str(walk.page)], kind=CURSOR_KIND, now=walk.started)
        try:
            with self.graph.reading():
                walk.links_changed |= self.graph.links_revision() != walk.first_links
                if walk.page > 1:
                    self._available((walk.root,))
                if walk.root not in walk.visited:
                    expansion = walk.frontier[0]
                    root = self._presented(Reached(expansion.item, expansion.kind, 0, expansion.path))
                    candidate = self._snapshot(items=(root,), levels=(1,))
                    if self._fits(candidate):
                        self.items.append(root)
                        walk.levels[0] += 1
                        walk.aliases = candidate.aliases
                    else:
                        self.skipped['oversized'] += 1
                    self._visit(walk.root)
                status = self._walk()
        except ReadBudgetExceeded:
            status = 'partial'
        return self._snapshot(status)

    def _bound(self) -> Status | None:
        if len(self.walk.visited) >= self.ceilings.visited or self.walk.examined >= self.ceilings.examined:
            return 'limit_reached'
        if (len(self.items) >= self.limits.items or len(self.links) >= self.limits.links
                or self.visited >= self.limits.visited or self.examined >= self.limits.examined
                or current_read_budget().remaining() <= 0):
            return 'partial'
        return None

    def _available(self, witnesses) -> None:
        """A continuation cannot use a discovery path whose evidence disappeared."""
        for item in witnesses:
            if item in self.checked:
                continue
            try:
                self.graph.root(item)
            except WalkRootError:
                raise WalkRestart('path_changed', 'evidence used by this walk is no longer available; restart without a cursor') from None
            self.checked.add(item)

    def _walk(self) -> Status:
        walk = self.walk
        while True:
            if len(walk.visited) >= self.ceilings.visited or walk.examined >= self.ceilings.examined:
                return 'limit_reached'
            expansion = self._next()
            if expansion is None:
                return 'complete'
            if bound := self._bound():
                return bound
            self._available((*expansion.path, *expansion.witnesses))
            expanded = self.graph.expand(expansion.item, expansion.kind, expansion.phases[0],
                                         expansion.resume, examine=self._allowance())
            if (not expanded.steps and not expanded.examined and expanded.resume is not None
                    and expanded.resume == expansion.resume):
                raise RuntimeError(f'the walk graph made no progress expanding {expansion.item}')
            self.examined += expanded.examined
            walk.examined += expanded.examined
            for step in expanded.steps:
                if not self._accept(expansion, step):
                    return self._bound() or 'partial'
                expansion.resume = step.position
            expansion.resume = expanded.resume
            if expanded.resume is None:
                expansion.phases.pop(0)

    def _next(self) -> _Expansion | None:
        """The expansion the walk reads next: the first on the frontier with something left to read, the
        next level taken up in item order once a level is done. None when nothing is left."""
        walk = self.walk
        while True:
            if not walk.frontier:
                if not walk.later:
                    return None
                walk.frontier = sorted(walk.later, key=lambda expansion: expansion.item)
                walk.later = []
            if walk.frontier[0].phases:
                return walk.frontier[0]
            walk.frontier.pop(0)

    def _allowance(self) -> int:
        """How many links one read of the graph may examine: what the page and the walk have left, at least one."""
        walk = self.walk
        return max(1, min(
            self.limits.examined - self.examined, self.ceilings.examined - walk.examined,
            self.limits.links - len(self.links), self.limits.items - len(self.items),
            self.limits.visited - self.visited, self.ceilings.visited - len(walk.visited),
        ))

    def _root_counts(self, expansion, step, identity):
        if expansion.item != self.walk.root or step.link is None or step.skipped not in (None, 'outside'):
            return None
        direction = step.side_from(expansion.item)
        category = ('outside', '') if step.skipped == 'outside' else (step.link.kind, direction)
        key = identity, category
        return None if key in self.walk.counted else (key, category)

    def _accept(self, expansion: _Expansion, step: Step) -> bool:
        """Add one occurrence and the item it reaches to the page and the walk together, or neither.
        False when the page is full and the occurrence waits for the next one."""
        check_read_budget()
        proposal = self._proposed(expansion, step)
        if proposal is None:
            return True
        candidate = self._with(proposal)
        if self._has_room(candidate, proposal.item) and self._fits(candidate):
            self._show(candidate, proposal, expansion)
        elif self._fits(self._alone(candidate, proposal)):
            # It fits a fresh page, so it waits for the next one.
            return False
        else:
            # It can never fit a page: the walk passes it and says so.
            self.skipped['oversized'] += 1
            if proposal.item is not None:
                self._visit(proposal.item.item)
        if proposal.counted is not None:
            self.walk.counted.add(proposal.counted[0])
            self.walk.counts[proposal.counted[1]] += 1
        if proposal.new:
            self.walk.seen.add(proposal.identity)
            self.walk.attention_total += proposal.attention is not None
        return True

    def _proposed(self, expansion: _Expansion, step: Step) -> _Proposal | None:
        """What accepting ``step`` would add, or None when the walk already holds all of it."""
        link = step.link
        if link is None and step.skipped is None:
            return None
        identity = link.identity if link is not None else ('skip', expansion.item, expansion.phases[0], digest(step.position))
        followed = link is not None and step.skipped is None
        proposal = _Proposal(link, step.skipped, identity, counted=self._root_counts(expansion, step, identity),
                             new=identity not in self.walk.seen)
        target = step.followed_item(expansion.item) if followed else None
        reaches = target is not None and target not in self.walk.reached
        if not proposal.new and proposal.counted is None and not reaches:
            return None
        if proposal.new and link is not None:
            proposal.row = self.graph.present_link(link) if followed else None
            proposal.attention = self.graph.attention(link)
        if reaches:
            proposal.item = self._presented(Reached(target, self.graph.kind(target), expansion.depth + 1,
                                                    (*expansion.path, target)))
            if proposal.item.depth < self.request.max_depth:
                proposal.phases = tuple(self.graph.phases(proposal.item.item, proposal.item.kind))
        proposal.parts = self._parts(proposal.row)
        return proposal

    def _with(self, proposal: _Proposal) -> WalkPage:
        """The page as it would read with the proposal on it."""
        # Build only the small proposed public fields; never copy a whole frontier per link.
        candidate = self._snapshot()
        link, item, row, attention = proposal.link, proposal.item, proposal.row, proposal.attention
        counts = {kind: dict(value) if isinstance(value, dict) else value for kind, value in candidate.counts.items()}
        if proposal.counted is not None:
            kind, direction = proposal.counted[1]
            if kind == 'outside':
                counts[kind] = counts.get(kind, 0) + 1
            else:
                counts.setdefault(kind, {})[direction] = counts.get(kind, {}).get(direction, 0) + 1
        levels = list(candidate.levels)
        if item is not None:
            levels.extend([0] * (item.depth + 1 - len(levels)))
            levels[item.depth] += 1
        skipped = dict(self.skipped)
        if proposal.new and proposal.skipped is not None:
            skipped[proposal.skipped] = skipped.get(proposal.skipped, 0) + 1
        problems = sorted([*self.attention, *([attention] if attention is not None else [])],
                          key=lambda problem: SUPPORT_PRIORITY.index(problem['status']))[:5]
        return replace(candidate, items=(*candidate.items, *((item,) if item is not None else ())),
                       links=_with_row(candidate.links, row) if row is not None else candidate.links, counts=counts,
                       levels=tuple(levels), skipped=skipped, attention=tuple(problems),
                       attention_total=self.walk.attention_total + (attention is not None),
                       names_pending=self.names_pending or bool(link and link.detail.get('names_pending')),
                       root_parts={**candidate.root_parts, **proposal.parts})

    def _has_room(self, candidate: WalkPage, item: Reached | None) -> bool:
        """Whether the page's and the walk's limits leave room for the candidate and a first visit of ``item``."""
        if len(candidate.items) > self.limits.items or len(candidate.links) > self.limits.links:
            return False
        if item is None or item.item in self.walk.visited:
            return True
        return self.visited < self.limits.visited and len(self.walk.visited) < self.ceilings.visited

    def _alone(self, candidate: WalkPage, proposal: _Proposal) -> WalkPage:
        """The proposal as the first thing on a fresh page, to tell one that must wait from one that never fits."""
        item, row, attention = proposal.item, proposal.row, proposal.attention
        return replace(candidate, items=(item,) if item is not None else (),
                       links=(row,) if row is not None else (),
                       attention=(attention,) if attention is not None else (),
                       skipped={proposal.skipped: 1} if proposal.skipped else {}, aliases=dict(self.walk.aliases),
                       root_parts=proposal.parts)

    def _show(self, candidate: WalkPage, proposal: _Proposal, expansion: _Expansion) -> None:
        """Take the candidate as the page, and the item the proposal reaches into the walk."""
        self.items = list(candidate.items)
        self.links = list(candidate.links)
        self.attention = list(candidate.attention)
        self.skipped = Counter(candidate.skipped)
        self.names_pending = candidate.names_pending
        self.root_parts = dict(candidate.root_parts)
        self.walk.aliases = candidate.aliases
        item, link = proposal.item, proposal.link
        if item is None:
            return
        self.walk.reached.add(item.item)
        self.walk.levels[item.depth] += 1
        self._visit(item.item)
        if proposal.phases:
            self.walk.later.append(_Expansion(
                item.item, item.kind, item.depth, item.path, list(proposal.phases),
                witnesses=tuple(dict.fromkeys((*expansion.witnesses, link.source, link.target))),
            ))

    def _presented(self, reached: Reached) -> Reached:
        check_read_budget()
        shown = self.graph.present(reached)
        check_read_budget()
        return replace(reached, presentation=shown)

    def _visit(self, item: str) -> None:
        if item not in self.walk.visited:
            self.walk.visited.add(item)
            self.visited += 1


__all__ = [
    'CURSOR_KIND',
    'DEPTH_MAX',
    'PAGE_LIMITS',
    'WALK_LIMITS',
    'ContinuationCache',
    'Expanded',
    'Link',
    'PageLimits',
    'Reached',
    'SnapshotRetired',
    'Step',
    'WalkGraph',
    'WalkLimits',
    'WalkPage',
    'WalkRequest',
    'WalkRestart',
    'WalkRootError',
    'read_instant',
    'walk_page',
]
