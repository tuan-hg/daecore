"""Link walks: pages over citations and written links, breadth first, resumable by cursor.

A walk starts from one root and follows links outgoing, incoming or both, to
the requested depth. Each page reads what is committed when it runs, through a
graph opened for that page alone; no read transaction is held between pages.
An item appears at most once per walk, reached by one shortest path: items of
one depth are expanded in the order of their ids, so a tie goes to the lower
id. A walk presents one discovery path to each item; it does not claim to list
every relationship among the items it returns.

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
from daecore.request_deadline import (
    ReadBudgetExceeded,
    check_read_budget,
    current_read_budget,
    read_budget,
)
from daecore.server.reads.pagination import PageError, decode_cursor, digest, encode_cursor

DEPTH_MAX = 3
CURSOR_KIND = 'explore_link'
Direction = Literal['outgoing', 'incoming', 'both']
Status = Literal['partial', 'complete', 'limit_reached']


@dataclass(frozen=True, slots=True)
class PageLimits:
    """What one page may hold and spend."""

    items: int = 20
    links: int = 64
    # Rendered UTF-8 bytes of the page's items, the array's brackets and commas included.
    item_bytes: int = 24_000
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
    depth: int = 1
    mentions: bool = False
    history: bool = False
    structure: bool = False
    workspaces: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.root, str) or not self.root.strip():
            raise ValueError('a walk starts from one id or workspace path')
        if self.direction not in ('outgoing', 'incoming', 'both'):
            raise ValueError('direction must be outgoing, incoming or both')
        if type(self.depth) is not int or not 1 <= self.depth <= DEPTH_MAX:
            raise ValueError(f'depth must be 1 to {DEPTH_MAX}')

    @property
    def digest(self) -> str:
        return digest([
            'walk', self.root, self.direction, self.depth, self.mentions, self.history,
            self.structure, list(self.workspaces),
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


@dataclass(frozen=True, slots=True)
class Step:
    """One thing an expansion examined, and the position that resumes after it.

    A step follows ``links`` to ``reaches`` -- one link to its other end, or
    two for a shortcut through what both cite -- or records why it was
    ``skipped``.
    """

    position: Any
    links: tuple[Link, ...] = ()
    reaches: str | None = None
    skipped: str | None = None


@dataclass(frozen=True, slots=True)
class Expanded:
    """What one expansion call examined: its steps in order, how many
    candidates it examined, and where the phase resumes (None: done)."""

    steps: tuple[Step, ...]
    examined: int
    resume: Any = None


@dataclass(frozen=True, slots=True)
class Reached:
    """One item a page reached, with the links that reached it, the items from
    its root to it, and how the graph presents it."""

    item: str
    kind: str
    depth: int
    links: tuple[Link, ...]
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

    def links_revision(self) -> int:
        """The watermark of what this reader can walk."""


class WalkRootError(ValueError):
    """A root the reader cannot walk from; ``code`` is stable."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


class WalkRestart(RuntimeError):
    """The walk cannot continue from this cursor and must start again."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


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
    names_pending: bool = False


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
    limits: PageLimits = PAGE_LIMITS,
    ceilings: WalkLimits = WALK_LIMITS,
    clock: Callable[[], float] = time.monotonic,
) -> WalkPage:
    """Read one page of a walk: the first when ``cursor`` is None.

    ``epoch`` digests the reader's access (scope and consent) and
    ``generation`` names the index generation read; either changing since the
    walk began restarts it. Each reached item is presented by the graph while
    the page's snapshot is open and charged by its size against the page's
    character limit, so an item that does not fit waits whole for the next
    page.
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
                    page = _Page(request, state, graph, limits, ceilings).read()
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
        # Count once outside the cache lock; publication only sums saved sizes.
        retained_bytes = state.size() if page.status == 'partial' else 0
        if retained_bytes and not cache.can_retain(retained_bytes):
            page = replace(page, status='limit_reached')
            retained_bytes = 0
        if page.status == 'partial':
            page = replace(page, cursor=encode_cursor(
                request.digest, digest([epoch, generation]), [state.id, str(state.page)],
                kind=CURSOR_KIND, now=state.started,
            ))
        # A reader must be able to serve the complete response before consuming
        # its old cursor. Rejection leaves the cached page available for retry.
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
        raise WalkRestart(exc.code, str(exc)) from exc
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


def _begin(request: WalkRequest, graph: WalkGraph, *, epoch: str, generation: str) -> _Walk:
    item, kind = graph.root(request.root)
    walk = _Walk(
        id=secrets.token_hex(16), epoch=epoch, generation=generation,
        started=read_instant(), first_links=graph.links_revision(), root=item,
    )
    walk.reached.add(item)
    walk.frontier.append(_Expansion(item, kind, 0, (item,), list(graph.phases(item, kind))))
    return walk


class _Page:
    """One page's reading: what it reached and what it spent."""

    def __init__(self, request, walk, graph, limits, ceilings) -> None:
        self.request, self.walk, self.graph = request, walk, graph
        self.limits, self.ceilings = limits, ceilings
        self.items: list[Reached] = []
        self.skipped: Counter[str] = Counter()
        self.names_pending = False
        self.links = self.visited = self.examined = 0
        self.item_bytes = 2  # The serialized items array's brackets.
        self.checked: set[str] = set()

    def read(self) -> WalkPage:
        walk = self.walk
        walk.page += 1
        try:
            with self.graph.reading():
                if self.graph.links_revision() != walk.first_links:
                    walk.links_changed = True
                if walk.page > 1:
                    self._available((walk.root,))
                if walk.root not in walk.visited:
                    (expansion,) = walk.frontier
                    root, size = self._presented(Reached(expansion.item, expansion.kind, 0, (), expansion.path))
                    self.item_bytes += size
                    self.items.append(root)
                    self._visit(expansion.item)
                    if self.item_bytes > self.limits.item_bytes:
                        raise WalkRootError(
                            'root_too_large', 'the starting item and its outline do not fit one page',
                        )
                status = self._walk()
        except ReadBudgetExceeded:
            status = 'partial'
        return WalkPage(
            root=walk.root, items=tuple(self.items), skipped=dict(self.skipped), status=status,
            cursor=None, links_changed=walk.links_changed, page=walk.page, names_pending=self.names_pending,
        )

    def _bound(self) -> Status | None:
        walk, limits = self.walk, self.limits
        if len(walk.visited) >= self.ceilings.visited or walk.examined >= self.ceilings.examined:
            return 'limit_reached'
        if (
            len(self.items) >= limits.items or self.links >= limits.links or self.visited >= limits.visited
            or self.examined >= limits.examined or current_read_budget().remaining() <= 0
        ):
            return 'partial'
        return None

    def _available(self, witnesses) -> None:
        """A saved route cannot use evidence no longer available in this page.

        Check each identity once per page, including the document between
        the two citations of a shortcut. Ordinary link changes still use the
        live-walk watermark; this check refuses unavailable path members.
        """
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
            if not walk.frontier:
                if not walk.later:
                    return 'complete'
                # The next depth expands in the order of its ids.
                walk.frontier = sorted(walk.later, key=lambda expansion: expansion.item)
                walk.later = []
                continue
            expansion = walk.frontier[0]
            if not expansion.phases:
                walk.frontier.pop(0)
                continue
            bound = self._bound()
            if bound is not None:
                return bound
            self._available((*expansion.path, *expansion.witnesses))
            if current_read_budget().remaining() <= 0:
                return 'partial'
            # Examine no more than the page can still take: every link it
            # follows takes a place, so the rest would only be read again.
            examine = max(1, min(
                self.limits.examined - self.examined, self.ceilings.examined - walk.examined,
                self.limits.links - self.links,
                self.limits.visited - self.visited, self.ceilings.visited - len(walk.visited),
            ))
            expanded = self.graph.expand(
                expansion.item, expansion.kind, expansion.phases[0], expansion.resume, examine=examine,
            )
            if (
                not expanded.steps and not expanded.examined
                and expanded.resume is not None and expanded.resume == expansion.resume
            ):
                raise RuntimeError(f'the walk graph made no progress expanding {expansion.item}')
            self.examined += expanded.examined
            walk.examined += expanded.examined
            if not self._consume(expansion, expanded.steps):
                return self._bound() or 'partial'
            expansion.resume = expanded.resume
            if expanded.resume is None:
                expansion.phases.pop(0)

    def _consume(self, expansion: _Expansion, steps) -> bool:
        """Take each step in order; False when the page fills first, leaving
        the expansion to resume after the last step taken."""
        for step in steps:
            if current_read_budget().remaining() <= 0:
                return False
            self.names_pending |= any(link.detail.get('names_pending', False) for link in step.links)
            if step.skipped is not None:
                self.skipped[step.skipped] += 1
            elif step.links:
                target = step.reaches or _other_end(step.links[0], expansion.item)
                if target not in self.walk.reached and not self._reach(expansion, target, step.links):
                    return False
            expansion.resume = step.position
        return True

    def _presented(self, reached: Reached) -> tuple[Reached, int]:
        check_read_budget()
        presentation = self.graph.present(reached)
        size = len(json.dumps(presentation, ensure_ascii=False).encode('utf-8'))
        check_read_budget()
        return replace(reached, presentation=presentation), size

    def _reach(self, expansion: _Expansion, target: str, links: tuple[Link, ...]) -> bool:
        if target not in self.walk.visited and (
            self.visited >= self.limits.visited or len(self.walk.visited) >= self.ceilings.visited
        ):
            return False
        kind = self.graph.kind(target)
        reached, size = self._presented(Reached(target, kind, expansion.depth + 1, links, (*expansion.path, target)))
        limits = self.limits
        if size + 2 > limits.item_bytes or len(links) > limits.links:
            # This item cannot fit even on a fresh page. Consume this step
            # whole so it cannot stall every continuation or breach the cap.
            self.skipped['oversized'] += 1
            self._visit(target)
            return True
        size += 2 if self.items else 0
        if self.items and (
            len(self.items) + 1 > limits.items or self.links + len(links) > limits.links
            or self.item_bytes + size > limits.item_bytes
        ):
            return False
        self.items.append(reached)
        self.links += len(links)
        self.item_bytes += size
        self.walk.reached.add(target)
        self._visit(target)
        if reached.depth < self.request.depth:
            phases = self.graph.phases(target, kind)
            if phases:
                self.walk.later.append(_Expansion(
                    target, kind, reached.depth, reached.path, list(phases),
                    witnesses=tuple(dict.fromkeys((*expansion.witnesses,
                                                   *(item for link in links for item in (link.source, link.target))))),
                ))
        return True

    def _visit(self, item: str) -> None:
        """Charge a distinct item once, including the root and skipped oversize items.

        A temporarily deferred item is charged on the page that accepts it.
        Oversize items remain eligible through another route whose links fit.
        """
        if item not in self.walk.visited:
            self.walk.visited.add(item)
            self.visited += 1


def _other_end(link: Link, item: str) -> str:
    return link.target if link.source == item else link.source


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
