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
    '✔': 'PASS', '*': 'PASS',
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


def assert_clean(text: str, *, tier: str) -> None:
    """Tier invariants: ``piped`` ⇒ no escapes; ``ascii`` ⇒ single-byte only."""
    if tier == 'piped':
        assert '\x1b[' not in text, f'escape codes leaked into a captured stream: {text!r}'
    if tier in ('piped', 'ascii'):
        non_ascii = {ch for ch in text if ord(ch) > 127}
        assert not non_ascii, f'non-ASCII leaked into an ASCII tier: {sorted(non_ascii)!r}'
