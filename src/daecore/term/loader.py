"""The shared loader: the logo's diamond drawn in Braille, and when it shows.

Every live row borrows these rules, so a wait looks and behaves the same in a
standalone step, a lifecycle flow, a progress bar and setup's progress screen.
A wait shows nothing for its first second, so quick work only ever shows its
result. Once a row shows, it follows the work in place; a terminal without
animation gets one line instead, held back for the same second.
"""
from __future__ import annotations

import threading
import time

from daecore.term.capabilities import live_width, use_unicode
from daecore.term.output import emit_text
from daecore.term.styled_text import with_reason
from daecore.term.wrapping import wrap_row

DELAY = 1.0
"""Seconds a wait runs before any loader or bar appears."""

FRAME_SECONDS = 0.15

# Two Braille characters make a 4 x 4 grid of dots. The diamond uses the top
# three dot rows, which sit between the baseline and the top of capital
# letters, and its middle column is the one where the marks (✓ ✗ ▲) appear.
# Its outline has four dots and one gap that travels clockwise.
_DIAMOND = ('⠐⠔', '⠐⠅', '⠐⠑', '⠀⠕')
_PLAIN = ('-', '\\', '|', '/')

LABEL_COLUMN = 4
"""The column where a live row's text starts, level with marked rows' text."""


def appear_at(started: float) -> float:
    """When a wait that began at ``started`` (a ``time.monotonic()`` reading)
    may first show its loader or bar."""
    return started + DELAY


def frame(elapsed: float, stream=None) -> str:
    """The loader frame for a wait that has run ``elapsed`` seconds."""
    frames = _DIAMOND if use_unicode(stream) else _PLAIN
    return frames[int(max(0.0, elapsed) / FRAME_SECONDS) % len(frames)]


def lead(stream=None) -> str:
    """The margin before the loader, so the text after it starts at ``LABEL_COLUMN``."""
    width = len(_DIAMOND[0]) if use_unicode(stream) else len(_PLAIN[0])
    return ' ' * (LABEL_COLUMN - width - 1)


def working(label: str) -> str:
    """A label for work in progress: it ends in three dots."""
    text = label.rstrip()
    if not text or text.endswith(('...', '…')):
        return text
    return text + '...'


def plain_line(label: str, detail: str | None, stream) -> str:
    """Work in progress as one static line, for a terminal without animation:
    the text a live row shows, in the same column, wrapped without loss."""
    margin = ' ' * LABEL_COLUMN
    return wrap_row(with_reason(working(label), detail or None, stream), live_width(stream),
                     prefix=margin, hang=margin) + '\n'


class Hold:
    """One line for a terminal without animation, written at ``at`` (a
    ``time.monotonic()`` reading, usually :func:`appear_at`), so work that
    ends sooner shows only its result.

    ``text`` is the line, or a function that returns it when it is written,
    such as a bar's latest frame. The owner keeps the hold before calling
    ``start``, so an interruption at any point leaves it able to cancel: a
    line whose time has passed is written at once, a later one by a timer.
    """

    def __init__(self, stream, text, *, at: float) -> None:
        self._stream = stream
        self._text = text
        self._at = at
        self._lock = threading.Lock()
        self._ended = False
        self._timer = None
        self.written = False

    def start(self) -> None:
        delay = self._at - time.monotonic()
        if delay <= 0:
            self._write()
            return
        timer = threading.Timer(delay, self._write)
        timer.daemon = True
        self._timer = timer
        timer.start()

    def _write(self) -> None:
        with self._lock:
            if self._ended:
                return
            self._ended = True
            try:
                text = self._text() if callable(self._text) else self._text
                # A timer's line never pauses the flow, which belongs to the main thread.
                emit_text(self._stream, text, pause_flow=False)
            except Exception:  # noqa: BLE001 - a sign of life, not a result: it never fails the work
                return
            self.written = True

    def cancel(self) -> bool:
        """End the hold and say whether its line was written. Once this
        returns the line is written or never will be, so the caller's next
        output always follows it."""
        with self._lock:
            self._ended = True
        if self._timer is not None:
            self._timer.cancel()
        return self.written
