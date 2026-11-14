"""The state a serving process keeps so a cursor can continue a read.

A read that cannot rebuild its next page from the cursor alone keeps what it
needs here: a link walk its pending expansions, page by page, and a recall the
ranked results past its first reply, unchanged while they are kept. The cursor
names the kept state and where its next page starts. The state lives only in
this process, for a bounded time and size; a cursor whose state is gone
restarts the read.
"""
from __future__ import annotations

import sys
import threading
import time
from collections import OrderedDict
from collections.abc import Callable, Mapping
from dataclasses import fields, is_dataclass
from typing import Protocol, Self


class CursorRestart(RuntimeError):
    """The read cannot continue from this cursor and must start again."""

    def __init__(self, code: str, message: str, *, field: str | None = None) -> None:
        super().__init__(message)
        self.code = code
        self.field = field


class Continuation(Protocol):
    """One read's kept state: its name and when it was last used. A state that
    advances page by page also has the ``page`` it last served."""

    id: str
    used: float

    def copy(self) -> Self: ...


def retained_size(state) -> int:
    """Count one read's retained objects, including the text they hold.

    State consists of dataclasses, containers and scalar values. Shared
    objects count once within a read; reads are charged independently. This
    bounds retained state, not temporary page reads or allocator RSS.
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

    return count(state)


class ContinuationCache[State: Continuation]:
    """The reads a serving process can continue: at most ``entries`` of them and
    ``max_bytes`` of state, each for ``lifetime`` seconds after it was last read
    or kept. The least recently used is evicted first; a cursor naming evicted
    or expired state restarts its read."""

    def __init__(
        self,
        *,
        entries: int = 32,
        max_bytes: int = 8 << 20,
        lifetime: float = 900.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._states: OrderedDict[str, tuple[State, int]] = OrderedDict()
        self._limit = entries
        self._max_bytes = max_bytes
        self._lifetime = lifetime
        self._clock = clock
        self._lock = threading.Lock()

    def take(self, state_id: str) -> State | None:
        """A copy of one read's state, or None when it was evicted or expired.

        Reading a state is using it: its lifetime starts again and it becomes
        the last to be evicted.
        """
        with self._lock:
            self._expire()
            saved = self._states.get(state_id)
            if saved is None:
                return None
            saved[0].used = self._clock()
            self._states.move_to_end(state_id)
            return saved[0].copy()

    def can_retain(self, size: int) -> bool:
        """Whether one read's state fits, before a response promises a continuation."""
        return self._limit > 0 and size <= self._max_bytes

    def publish(self, state: State, *, previous_page: int | None, retained_bytes: int) -> None:
        """Keep a read's state, or advance it once, including its last page, after the read succeeds.

        With ``previous_page``, the state advances page by page: concurrent
        reads may start from one page, and only the first to publish advances
        it. A loser must not overwrite the winner's continuation or disclose a
        second page with a different starting point.
        """
        with self._lock:
            self._expire()
            if previous_page is not None:
                current = self._states.get(state.id)
                if current is None:
                    raise CursorRestart('cursor_expired', 'the cursor is no longer available; restart without it')
                if current[0].page != previous_page:
                    raise CursorRestart('cursor_stale', 'the cursor has already advanced; restart without it')
            if not retained_bytes:
                self._states.pop(state.id, None)
                return
            state.used = self._clock()
            self._states[state.id] = (state, retained_bytes)
            self._states.move_to_end(state.id)
            self._expire()
            while len(self._states) > self._limit or (
                sum(size for _, size in self._states.values()) > self._max_bytes
            ):
                self._states.popitem(last=False)

    def discard(self, state_id: str, *, page: int) -> None:
        """Discard only the version this failed reader observed."""
        with self._lock:
            current = self._states.get(state_id)
            if current is not None and current[0].page == page:
                del self._states[state_id]

    def __len__(self) -> int:
        with self._lock:
            self._expire()
            return len(self._states)

    def _expire(self) -> None:
        now = self._clock()
        for state_id in [key for key, (state, _) in self._states.items() if now - state.used > self._lifetime]:
            del self._states[state_id]


__all__ = ['Continuation', 'ContinuationCache', 'CursorRestart', 'retained_size']
