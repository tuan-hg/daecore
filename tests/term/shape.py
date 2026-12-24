"""Shape-contract helpers: pin output STRUCTURE, never styling bytes.

``shape()`` canonicalizes a rendered chunk — ANSI stripped, status glyphs
from BOTH tiers mapped to one token vocabulary, elapsed durations
tokenized — so a test written against it survives palette, alignment, and
tier changes while still failing when the structure lies (wrong status,
missing hint, verdict without footer).

``assert_clean()`` pins the tier invariants that must NEVER regress: a
captured stream carries no escape codes; a non-UTF-8 stream carries no
multi-byte glyphs.

Rule for consumers: no test asserts a raw SGR byte sequence except
``style()``'s own unit test.
"""
from __future__ import annotations

import re

# Both tiers map into ONE status vocabulary — a shape test cannot tell (and
# must not care) which tier rendered.
_GLYPH_TOKENS = {
    '✓': 'OK', '+': 'OK',
    '✗': 'FAIL', 'x': 'FAIL',
    '▲': 'WARN', '!': 'WARN',
    '‒': 'SKIP',
    '·': 'INFO',
    '→': '->',
}

_ANSI_RE = re.compile('\x1b\\[[0-9;?]*[a-zA-Z]')
_ELAPSED_RE = re.compile(r'\b\d+(?:\.\d+)?s\b|\b\d+m \d{2}s\b')
_SPACES_RE = re.compile(r'[ \t]{2,}')


def strip_ansi(text: str) -> str:
    """Drop SGR escape sequences, leaving the plain glyph stream — for tests
    that assert glyphs survive coloring regardless of how many color spans a
    line was split into."""
    return _ANSI_RE.sub('', text)


def shape(text: str) -> list[str]:
    """Canonical structural lines for a rendered chunk (see module doc)."""
    plain = _ANSI_RE.sub('', text).replace('\r', '')
    lines = []
    for raw in plain.splitlines():
        line = raw.strip()
        if not line:
            continue
        parts = line.split(' ', 1)
        head = parts[0]
        if head in _GLYPH_TOKENS:
            line = _GLYPH_TOKENS[head] + (' ' + parts[1] if len(parts) > 1 else '')
        line = _ELAPSED_RE.sub('<ELAPSED>', line)
        line = _SPACES_RE.sub('  ', line)
        lines.append(line.strip())
    return lines


def closing_verdicts(text: str) -> list[str]:
    """Each closing verdict as ``Ready — detail``, without its mark or elapsed
    time: a flush-left verdict line (``✓ Ready · 1.2s``) joined to the note on
    the line right beneath it, or a one-line verdict that carries its note
    (``✓ Ready · 1.2s — detail``, ASCII ``--``) as it stands."""
    marks = {'✓', '✗', '▲', '‒', '+', 'x', '!', '-'}
    lines = strip_ansi(text).replace('\r', '').splitlines()
    verdicts = []
    for index, raw in enumerate(lines):
        if not (raw[:1] in marks and raw[1:2] == ' ' and raw[2:3] not in {' ', ''}):
            continue
        verdict, inline = re.subn(rf' [·-] (?:{_ELAPSED_RE.pattern})(?= (?:—|--) )', '', raw[2:].rstrip())
        if not inline:
            verdict = re.sub(rf' [·-] (?:{_ELAPSED_RE.pattern})$', '', verdict)
            note = lines[index + 1] if index + 1 < len(lines) else ''
            if note.startswith('  ') and not note.startswith('   ') and note.strip():
                verdict += ' — ' + note.strip()
        verdicts.append(_SPACES_RE.sub('  ', verdict).strip())
    return verdicts


def assert_clean(text: str, *, tier: str) -> None:
    """Tier invariants: ``piped`` ⇒ no escapes; ``ascii`` ⇒ single-byte only."""
    if tier == 'piped':
        assert '\x1b[' not in text, f'escape codes leaked into a captured stream: {text!r}'
    if tier in ('piped', 'ascii'):
        non_ascii = {ch for ch in text if ord(ch) > 127}
        assert not non_ascii, f'non-ASCII leaked into an ASCII tier: {sorted(non_ascii)!r}'


def terminal_screen(text: str, *, blank_rows: bool = False) -> list[str]:
    """Apply the small ANSI cursor subset emitted by Rich live regions.

    Raw capture contains every repaint, so searching it mistakes transient
    frames for scrollback.  This tiny terminal model applies carriage return,
    line erase, cursor movement, and SGR before returning the visible screen.
    It intentionally rejects no unknown CSI command: unsupported decoration is
    ignored while printable content remains testable. Blank rows are dropped
    unless ``blank_rows`` keeps them, as a screen's spacing must for snapshots.
    """
    rows: list[list[str]] = [[]]
    row = 0
    col = 0
    index = 0

    def ensure(target: int) -> None:
        while len(rows) <= target:
            rows.append([])

    while index < len(text):
        char = text[index]
        if char == '\x1b' and index + 1 < len(text) and text[index + 1] == '[':
            end = index + 2
            while end < len(text) and not ('@' <= text[end] <= '~'):
                end += 1
            if end >= len(text):
                break
            params = text[index + 2:end]
            command = text[end]
            numeric = params.lstrip('?').split(';')[0]
            amount = int(numeric) if numeric.isdigit() and int(numeric) > 0 else 1
            if command == 'K' and params in {'2', '2;'}:
                rows[row] = []
                col = 0
            elif command == 'A':
                row = max(0, row - amount)
                col = 0
            elif command == 'B':
                row += amount
                ensure(row)
                col = 0
            elif command == 'C':
                col += amount
            elif command == 'D':
                col = max(0, col - amount)
            index = end + 1
            continue
        if char == '\r':
            col = 0
        elif char == '\n':
            row += 1
            col = 0
            ensure(row)
        elif char >= ' ':
            ensure(row)
            current = rows[row]
            if col >= len(current):
                current.extend(' ' for _ in range(col - len(current) + 1))
            current[col] = char
            col += 1
        index += 1

    return [''.join(line).rstrip() for line in rows if blank_rows or ''.join(line).strip()]


def redrawn(stream) -> list[str]:
    """The screen once the live row has redrawn, which it does twenty times a second."""
    from daecore.term import live_region

    renderer = live_region._LIVE_RENDERERS.get(id(stream))
    if renderer is not None:
        renderer.refresh()
    return terminal_screen(stream.getvalue())
