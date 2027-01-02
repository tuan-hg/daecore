"""Count the steps SQLite takes on every database the code opens, a number a busy machine cannot change."""
from __future__ import annotations

import re
from collections import Counter
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from functools import cache, partial

_EVERY = 10  # Steps between two reports of SQLite. What a statement has left over below this is not counted.
_VALUE = re.compile(r"x?'(?:[^']|'')*'|\b\d+(?:\.\d+)?\b", re.IGNORECASE)
_VALUES = re.compile(r'\?(?:[\s,()]*\?)+')
# SQLite counts the rows of a whole table in one step, however many pages it reads for that.
_WHOLE_TABLE = re.compile(r'\bcount\(\*\)\s+from\s+(?!sqlite_)(\w+)\s*(?:\)|;|$)', re.IGNORECASE)


@dataclass
class Work:
    """Steps by statement, without the values in it, and the tables counted whole."""

    steps: Counter[str] = field(default_factory=Counter)
    whole_tables: set[str] = field(default_factory=set)


def _without_values(statement: str) -> str:
    """The same text for every run of one statement, however long its lists of values are."""
    return ' '.join(_VALUES.sub('?', _VALUE.sub('?', statement)).split())


class _Watch:
    """The statements of one connection, and the progress handler its owner set."""

    def __init__(self, log: DatabaseWork) -> None:
        self._log = log
        self.steps: Counter[str] = Counter()
        self._statement = ''
        self.follow(None, 0)

    def follow(self, handler: Callable[[], int] | None, every: int) -> None:
        self._handler, self._handler_every, self._since = handler, every, 0

    def begin(self, statement: str) -> None:
        self._statement = statement
        self._add(0)

    def report(self) -> int:
        self._add(_EVERY)
        if self._handler is None:
            return 0
        self._since += _EVERY
        if self._since < self._handler_every:
            return 0
        self._since = 0
        return self._handler()

    def _add(self, steps: int) -> None:
        if self._log.measuring:
            self.steps[self._statement] += steps


def _watched(log: DatabaseWork, factory: type) -> type:
    """The connection class ``factory``, reporting to ``log``."""

    class WatchedConnection(factory):
        def __init__(self, *args, **options):
            super().__init__(*args, **options)
            self._watch = log.watch()
            super().set_trace_callback(self._watch.begin)
            super().set_progress_handler(self._watch.report, _EVERY)

        def set_progress_handler(self, handler, every):
            self._watch.follow(handler, every)

    return WatchedConnection


class DatabaseWork:
    """Watches every connection opened after :meth:`install`, whichever thread uses it."""

    def __init__(self) -> None:
        self.measuring = False
        self._watches: list[_Watch] = []

    def watch(self) -> _Watch:
        self._watches.append(_Watch(self))
        return self._watches[-1]

    def install(self, monkeypatch) -> None:
        from daecore_core import sqlcipher

        connect, plain = sqlcipher.connect, sqlcipher.Connection
        watched = cache(partial(_watched, self))
        monkeypatch.setattr(sqlcipher, 'connect', lambda *args, factory=plain, **options: connect(
            *args, factory=watched(factory), **options))

    @contextmanager
    def measured(self) -> Iterator[Work]:
        """Yield the work of the block, which is complete once the block ends."""
        work = Work()
        for watch in self._watches:
            watch.steps.clear()
        self.measuring = True
        try:
            yield work
        finally:
            self.measuring = False
        for watch in self._watches:
            for statement, steps in watch.steps.items():
                work.steps[_without_values(statement)] += steps
                work.whole_tables.update(_WHOLE_TABLE.findall(statement))
