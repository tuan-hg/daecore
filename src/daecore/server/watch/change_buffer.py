"""What waits in a change queue: paths in their quiet window, scopes to recover and scopes that gave up.

Bookkeeping only. The queue that owns a buffer holds its lock, reads its clock and calls its callbacks.
"""
from __future__ import annotations

from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Literal


@dataclass
class Change:
    """Work waiting for its turn: the newest change to one path, or the recovery of one scope."""

    scope: str
    payload: Any
    first_seen: float
    last_seen: float
    attempts: int = 0
    not_before: float = 0.0
    # Clock time of the FIRST fence deferral; 0.0 when never deferred.
    deferred_since: float = 0.0
    # A blocked scope received a change it has not applied: it re-arms with
    # that change when its cooldown (``not_before``) ends.
    held_change: bool = False
    # Delayed requests only, still waiting for their time: a look to take
    # later, with no change of its own to apply.
    delayed: bool = False


@dataclass(frozen=True)
class Work:
    """A change taken for its turn: the path ``key`` to apply, or the scope ``key`` to recover."""

    kind: Literal['path', 'scope']
    key: str
    change: Change


@dataclass(frozen=True)
class Batch:
    """Work taken together, and the blocked scopes whose held change made them due again."""

    paths: list[Work]
    scopes: list[Work]
    rearmed: tuple[str, ...] = ()

    def __len__(self) -> int:
        return len(self.paths) + len(self.scopes)


@dataclass(frozen=True)
class Added:
    """What a new change did to its scope: how many paths it collapsed, or that it re-armed a blocked one."""

    overflow: tuple[str, int] | None = None
    rearmed: str | None = None


@dataclass(frozen=True)
class QueueTiming:
    """How long a change waits: for its quiet window, after a failure and after its scope gave up."""

    quiet: float
    max_wait: float
    retry_base: float
    retry_max: float
    blocked_cooldown: float

    def deadline(self, change: Change) -> float:
        return max(change.not_before, min(change.last_seen + self.quiet, change.first_seen + self.max_wait))

    def retry_delay(self, attempts: int) -> float:
        return min(self.retry_max, self.retry_base * (2 ** max(0, attempts - 1)))


def _merged(changes: list[Change], **fields) -> Change:
    """One change standing for several: the newest payload, waiting since the first was seen."""
    newest = max(changes, key=lambda change: change.last_seen)
    return Change(**{
        'scope': newest.scope, 'payload': newest.payload,
        'first_seen': min(change.first_seen for change in changes), 'last_seen': newest.last_seen,
        'attempts': max(change.attempts for change in changes), **fields,
    })


class ChangeBuffer:
    """At most ``limit`` paths. A scope with more than its share, or whose path keeps failing, is recovered whole,
    and one whose recovery keeps failing is blocked until a change after its cooldown or ``unblock``."""

    def __init__(self, timing: QueueTiming, *, limit: int, max_attempts: int) -> None:
        self._timing, self._limit, self._max_attempts = timing, limit, max_attempts
        self.paths: dict[str, Change] = {}
        self.recovering: dict[str, Change] = {}
        self.blocked: dict[str, Change] = {}

    def waiting(self) -> tuple[Change, ...]:
        return (*self.paths.values(), *self.recovering.values())

    def next_due(self, *, stopping: bool) -> float | None:
        """When the next change falls due, a blocked scope's held change included."""
        due = [self._timing.deadline(change) for change in self.waiting()]
        if not stopping:  # A shutdown drain retains blocked scopes, held changes included.
            due += [change.not_before for change in self.blocked.values() if change.held_change]
        return min(due, default=None)

    def add(self, key: str, arriving: Change) -> Added:
        """Coalesce a change into what already waits for its path or its scope."""
        scope = arriving.scope
        blocked, recovering = self.blocked.get(scope), self.recovering.get(scope)
        if blocked is None and recovering is None:
            return Added(overflow=self._add_path(key, arriving))
        if arriving.delayed:
            return Added()  # A look to take later adds nothing to a recovery, and revives no blocked scope.
        if blocked is None:
            recovering.payload, recovering.last_seen = arriving.payload, arriving.last_seen
            if recovering.delayed:
                # A change makes a recovery of delayed requests due.
                recovering.delayed, recovering.not_before = False, 0.0
            return Added()
        if arriving.last_seen < blocked.not_before:
            # Hold the newest change until the cooldown ends; the scope then
            # re-arms with it, so a repair that arrives early is not lost.
            blocked.payload, blocked.last_seen, blocked.held_change = arriving.payload, arriving.last_seen, True
            return Added()
        # A change after the cooldown re-arms one full bounded recovery, waiting
        # out its quiet window like any new change: the cause may be repaired,
        # and a scope still broken blocks again with a fresh receipt.
        del self.blocked[scope]
        self.recovering[scope] = arriving
        return Added(rearmed=scope)

    def _add_path(self, key: str, arriving: Change) -> tuple[str, int] | None:
        waiting = self.paths.get(key)
        if waiting is None and len(self.paths) >= self._limit:
            return self._collapse_largest_scope(key, arriving)
        if waiting is None or (waiting.delayed and not arriving.delayed):
            self.paths[key] = arriving
        elif not arriving.delayed:
            waiting.scope, waiting.payload, waiting.last_seen = arriving.scope, arriving.payload, arriving.last_seen
        return None

    def _collapse_largest_scope(self, key: str, arriving: Change) -> tuple[str, int]:
        """Recover one scope whole to make room. The bound is global, so collapse the scope consuming the most
        slots: escalating a brand-new one-path workspace neither restores the bound nor reflects where the overload
        occurred. Prefer the incoming scope on a tie, because this change is itself another of its members."""
        counts = Counter(change.scope for change in self.paths.values())
        most = max(counts.values())
        scope = min((name for name, count in counts.items() if count == most),
                    key=lambda name: (name != arriving.scope, name))
        members = self._take_paths(scope)
        dropped = len(members)
        if scope == arriving.scope:
            members.insert(0, arriving)
        else:
            self.paths[key] = arriving
        # Delayed requests alone collapse into one delayed recovery, due with the
        # earliest of them; a change among them is due now.
        delayed = all(change.delayed for change in members)
        self.recovering[scope] = _merged(
            members, attempts=0, delayed=delayed,
            not_before=min(change.not_before for change in members) if delayed else 0.0)
        return scope, dropped

    def unblock(self, scope: str) -> bool:
        """Give a blocked scope a fresh bounded recovery."""
        blocked = self.blocked.pop(scope, None)
        if blocked is None:
            return False
        self.recovering[scope] = _merged([blocked], attempts=0)
        return True

    def take_due(self, now: float) -> Batch:
        """Take what has fallen due, after re-arming each blocked scope whose held change waited out its cooldown."""
        rearmed = [scope for scope, change in self.blocked.items() if change.held_change and change.not_before <= now]
        for scope in rearmed:
            held = self.blocked.pop(scope)
            self.recovering[scope] = Change(scope, held.payload, held.last_seen, held.last_seen)
        return self._take(lambda change: self._timing.deadline(change) <= now, rearmed)

    def take_all(self, now: float) -> Batch:
        """Take everything before a stop. A delayed request that is not due yet is dropped: it holds no change."""
        batch = self._take(lambda change: not change.delayed or change.not_before <= now)
        self.paths.clear()
        self.recovering.clear()
        return batch

    def _take(self, ready: Callable[[Change], bool], rearmed=()) -> Batch:
        paths = [Work('path', key, change) for key, change in self.paths.items() if ready(change)]
        scopes = [Work('scope', scope, change) for scope, change in self.recovering.items() if ready(change)]
        for work in paths:
            del self.paths[work.key]
        for work in scopes:
            del self.recovering[work.key]
        return Batch(paths, scopes, tuple(rearmed))

    def _take_paths(self, scope: str) -> list[Change]:
        keys = [key for key, change in self.paths.items() if change.scope == scope]
        return [self.paths.pop(key) for key in keys]

    def _with_arrivals(self, work: Work) -> list[Change]:
        """The work, and what arrived for it while its callback ran. A path's arrival comes first, so it wins even in
        the same instant. For a scope that is everything that waits for it: leaving an arrival as a path would
        duplicate a recovery that covers it."""
        if work.kind == 'path':
            arrived = self.paths.get(work.key)
            return [work.change] if arrived is None else [arrived, work.change]
        paths, recovering = self._take_paths(work.key), self.recovering.pop(work.key, None)
        return [work.change, *paths, *([] if recovering is None else [recovering])]

    def defer(self, work: Work, now: float) -> None:
        """Put fenced work back. It failed at nothing, so it keeps its attempts."""
        scope = work.change.scope
        if scope in self.blocked:
            return
        changes = self._with_arrivals(work)
        since = min((change.deferred_since for change in changes if change.deferred_since), default=now)
        waiting = self.paths if work.kind == 'path' else self.recovering
        waiting[work.key] = _merged(changes, scope=scope, not_before=now + self._timing.retry_max, deferred_since=since)

    def retry(self, work: Work, now: float) -> int | None:
        """Put failed work back after a growing delay. Returns the attempts made once its scope is given up."""
        if work.change.scope in self.blocked:
            return None
        if work.kind == 'scope':
            return self._retry_scope(work, now)
        if work.change.attempts >= self._max_attempts:
            self._escalate(work.change, now)
        else:
            self.paths[work.key] = _merged(self._with_arrivals(work), scope=work.change.scope,
                                           not_before=now + self._timing.retry_delay(work.change.attempts))
        return None

    def _escalate(self, failed: Change, now: float) -> None:
        """Recover the whole scope of a path that keeps failing. A recovery already retrying keeps its attempts."""
        changes, recovering = [failed, *self._take_paths(failed.scope)], self.recovering.get(failed.scope)
        if recovering is not None:
            changes.append(recovering)
        self.recovering[failed.scope] = _merged(changes, attempts=recovering.attempts if recovering is not None else 0,
                                                not_before=now + self._timing.retry_delay(failed.attempts))

    def _retry_scope(self, work: Work, now: float) -> int | None:
        changes = self._with_arrivals(work)
        attempts = max(change.attempts for change in changes)
        if attempts >= self._max_attempts:
            # A change that landed during the failed attempt may never have
            # been applied; a delayed look holds none.
            self.blocked[work.key] = _merged(changes, not_before=now + self._timing.blocked_cooldown,
                                             held_change=any(not change.delayed for change in changes[1:]))
            return attempts
        # A delayed look's time is a schedule, not a backoff: this retry looks
        # at the whole scope itself.
        backoffs = [change.not_before for change in changes if not change.delayed]
        self.recovering[work.key] = _merged(changes, not_before=max([now + self._timing.retry_delay(attempts), *backoffs]))
        return None

    def retain(self, work: Work) -> bool:
        """Block the scope of work a stop could not finish, so that it stays visible. Returns whether it was not
        blocked yet."""
        blocked = self.blocked.get(work.change.scope)
        if blocked is None:
            self.blocked[work.change.scope] = _merged([work.change])
            return True
        self.blocked[work.change.scope] = _merged([work.change, blocked], not_before=blocked.not_before,
                                                  held_change=blocked.held_change)
        return False
