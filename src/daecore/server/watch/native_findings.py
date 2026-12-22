"""What imports of agent memory refused or could not do, as health shows it."""
from __future__ import annotations

import itertools
import threading
from collections.abc import Collection, Iterable
from pathlib import Path
from typing import TYPE_CHECKING

from daecore import file_probe

if TYPE_CHECKING:
    from daecore.memory.native_import import ImportProblem

# How many sync failures health shows, and how much of each.
_FAILURES_SHOWN = 5
_FAILURE_CHARS = 300


class NativeFindings:
    """The refusals and failures that stand now.

    Imports overlap, so each takes its ``turn`` before it starts and reports under it: a judgement made by an
    import that started earlier never replaces a later one's, whichever finishes first.
    """

    def __init__(self) -> None:
        self._turns = itertools.count()
        self._lock = threading.Lock()
        # Items refused for their own content, by file, as the latest-started import of
        # each file found them: (that import's turn, its refusals).
        self._refusals: dict[Path, tuple[int, tuple[str, ...]]] = {}
        # The turn of the latest-started full sync that recorded. It judged
        # every file, so an import that started before it has nothing newer.
        self._refusals_full_turn = -1
        # File and folder results by path, other failures by message. Remember a
        # successful read until the next full pass so an older failure cannot return.
        self._failures: dict[Path | str, tuple[int, str | None]] = {}
        self._failures_full_turn = -1

    def turn(self) -> int:
        """The place of an import that starts now."""
        return next(self._turns)

    def refusals(self) -> list[str]:
        """The refusals of files' own content that stand now, each naming its file, in file order, cut to fit
        health as failures are."""
        with self._lock:
            refusals = [item for _path, (_turn, items) in sorted(self._refusals.items()) for item in items]
        return [_shortened(text) for text in refusals]

    def failures(self) -> tuple[list[str], int]:
        """What the latest full sync, and the one-file imports started after it, could not import: the first
        few, each naming its file or source and why, and how many there are."""
        with self._lock:
            failures = [text for _, text in self._failures.values() if text is not None]
        return [_shortened(text) for text in failures[:_FAILURES_SHOWN]], len(failures)

    def record_failures(self, failures: Iterable[ImportProblem], turn: int, *, full: bool,
                        cleared: Collection[Path] = ()) -> None:
        """Replace only what this pass judged, in start order even when imports finish out of order. ``cleared``
        names the files and folders it found free of a failure."""
        found: dict[Path | str, str | None] = {} if full else dict.fromkeys(cleared)
        found.update((problem.path or problem.reason, str(problem)) for problem in failures)
        with self._lock:
            if turn <= self._failures_full_turn:
                return
            if full:
                self._failures_full_turn = turn
                self._failures = {key: held for key, held in self._failures.items() if held[0] > turn}
            for key, text in found.items():
                if _is_newer(turn, self._failures.get(key)):
                    self._failures[key] = (turn, text)

    def record_refusals(self, skipped: Iterable[ImportProblem], judged: set[Path] | None, turn: int) -> None:
        """Replace the refusals of the files an import judged; ``None`` means every file."""
        found: dict[Path, list[str]] = {}
        for item in skipped:
            found.setdefault(item.path, []).append(str(item))
        with self._lock:
            known = set(self._refusals)
        # Look at the disk outside the lock, so a slow source never stalls a status read.
        deleted, unknown = _gone(known | set(found) | (judged or set()))
        with self._lock:
            if turn < self._refusals_full_turn:
                return
            if judged is None:
                self._refusals_full_turn = turn
            examined = (set(self._refusals) if judged is None else judged) - unknown
            for path in examined | set(found) | deleted:
                if _is_newer(turn, self._refusals.get(path)):
                    # A deleted file has nothing left to refuse, and that
                    # judgement still outranks an import that started earlier.
                    self._refusals[path] = (turn, () if path in deleted else tuple(found.get(path, ())))


def _is_newer(turn: int, held: tuple[int, object] | None) -> bool:
    return held is None or held[0] < turn


def _gone(files: Collection[Path]) -> tuple[set[Path], set[Path]]:
    """The files that are deleted, and those the disk would not say about."""
    deleted, unknown = set(), set()
    for path in files:
        try:
            if not file_probe.path_exists(path):
                deleted.add(path)
        except OSError:
            # Keep the prior refusal on an inconclusive probe. A second
            # access error here must not mask the import's own failure.
            unknown.add(path)
    return deleted, unknown


def _shortened(text: str) -> str:
    """A failure or refusal cut to fit health, from the middle, so it keeps the file it names and the reason it
    ends with."""
    if len(text) <= _FAILURE_CHARS:
        return text
    half = (_FAILURE_CHARS - 1) // 2
    return text[:half] + '…' + text[-half:]
