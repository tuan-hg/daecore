"""The shared loader: the logo's diamond drawn in Braille, and when it shows.

Every live row borrows these rules, so a wait looks and behaves the same in a
standalone step, a lifecycle flow, a progress bar and setup's progress screen.
A wait shows nothing for its first second, so quick work only ever shows its
result. Once a row shows, it follows the work in place.
"""
from __future__ import annotations

from daecore.term.capabilities import use_unicode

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
