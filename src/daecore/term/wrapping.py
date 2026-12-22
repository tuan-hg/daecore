"""Measure text in terminal cells and wrap it, without writing any."""
from __future__ import annotations

import re
import unicodedata

ANSI_RE = re.compile('\x1b\\[[0-9;]*m')  # strip SGR codes when measuring width


def _cell_width(char: str) -> int:
    if unicodedata.category(char) in {'Mn', 'Me', 'Cf'}:
        return 0
    return 2 if unicodedata.east_asian_width(char) in {'W', 'F'} else 1


def visible_len(text: str) -> int:
    """Terminal cells, excluding SGR and combining/format characters."""
    plain = ANSI_RE.sub('', text)
    return len(plain) if plain.isascii() else sum(map(_cell_width, plain))


def _split_word(word: str, width: int) -> list[str]:
    """One word in pieces of at most ``width`` cells.

    SGR sequences occupy no cells and must never be split. The style stays
    active across inserted line breaks until its reset.
    """
    pieces: list[str] = []
    piece, cells = '', 0
    for char in re.findall(r'\x1b\[[0-9;]*m|.', word, flags=re.DOTALL):
        size = 0 if ANSI_RE.fullmatch(char) else _cell_width(char)
        if piece and size and cells + size > width:
            pieces.append(piece)
            piece, cells = '', 0
        piece += char
        cells += size
    return [*pieces, piece]


def wrap_text(text: str, width: int, *, preserve_whitespace: bool = False) -> list[str]:
    """Greedy word-wrap ``text`` to ``width`` visible columns.

    Breaks on spaces; a single token longer than ``width`` (a long path/URL) is
    hard-split so it still fits the column. Always returns at least one line,
    and the text whole when ``width`` leaves no room, as for a pipe.
    """
    if width <= 0 or visible_len(text) <= width:
        return [text]
    separator, words = ('', re.findall(r' +|[^ ]+', text)) if preserve_whitespace else (' ', text.split(' '))
    lines: list[str] = []
    row, cells = '', 0
    for word in words:
        size = visible_len(word)
        if row and cells + len(separator) + size <= width:
            row += separator + word
            cells += len(separator) + size
            continue
        if row:
            lines.append(row)
        *full, row = _split_word(word, width) if size > width else [word]
        lines.extend(full)
        cells = visible_len(row)
    return [*lines, row]


def wrap_row(text: str, width: int, *, prefix: str = '', hang: str = '') -> str:
    """Wrap one complete styled row.

    The first line keeps the row's own leading margin and all of the width
    after ``prefix``; every later line starts under ``hang``. A row that fits
    the width is never wrapped.
    """
    first, *lines = text.split('\n')
    body = first.lstrip(' ')
    lead = prefix + first[:len(first) - len(body)]
    head = wrap_text(body, max(1, width - visible_len(lead)))[0]
    # The words after the first line continue under the hang.
    rest = body[len(head):].lstrip(' ')
    room = max(1, width - visible_len(hang))
    tail = [hang + chunk for line in ([rest] if rest else []) + lines for chunk in wrap_text(line, room)]
    return '\n'.join([lead + head, *tail])


BACKTICKED = re.compile(r'`([^`\n]+)`')

# A backticked command never breaks across lines: its spaces hide behind this
# private-use character while text wraps.
_HELD_SPACE = ''


def _hold_together(text: str, phrases: tuple[str, ...]) -> str:
    """``text`` with the spaces inside each backticked command and phrase hidden from wrapping."""
    held = BACKTICKED.sub(lambda match: match[0].replace(' ', _HELD_SPACE), text)
    for phrase in phrases:
        held = held.replace(phrase, phrase.replace(' ', _HELD_SPACE))
    return held


def wrap_copy(text: str, width: int, *, keep_together: tuple[str, ...] = ()) -> list[str]:
    """Wrap interface copy to ``width`` cells. A backticked command is never
    split: one wider than the row keeps a line of its own, whole, so it still
    copies as one command when the terminal soft-wraps it."""
    if width <= 0:
        return [text]
    rows: list[str] = []
    run: list[str] = []
    for word in _hold_together(text, keep_together).split(' '):
        if not (BACKTICKED.search(word) and visible_len(word) > width):
            run.append(word)
            continue
        if run:
            rows.extend(wrap_text(' '.join(run), width))
        rows.append(word)
        run = []
    if run or not rows:
        rows.extend(wrap_text(' '.join(run), width))
    return [row.replace(_HELD_SPACE, ' ') for row in rows]
