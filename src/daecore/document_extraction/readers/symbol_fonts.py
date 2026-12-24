"""The characters that the symbol fonts of Office files draw for their codes.

Such a font, Wingdings for example, draws its own pictures for the codes 20 to FF. A file names the font and keeps
the code, mostly moved to F020-F0FF in Unicode's private area.
"""
from __future__ import annotations

import re
from collections.abc import Callable

_ARROWS = '←→↑↓↖↗↙↘'
_NUMBERS = '⓪①②③④⑤⑥⑦⑧⑨⑩⓿❶❷❸❹❺❻❼❽❾❿'
# The characters from each code on. Thin, heavy and small forms of a sign share its plain character, and a picture
# with no plain character is left out.
_RUNS = {
    'symbol': {
        0x20: ' !∀#∃%&∋()∗+,−./0123456789:;<=>?≅ΑΒΧΔΕΦΓΗΙϑΚΛΜΝΟΠΘΡΣΤΥςΩΞΨΖ[∴]⊥_‾αβχδεφγηιϕκλμνοπθρστυϖωξψζ{|}∼',
        0xa0: '€ϒ′≤⁄∞ƒ♣♦♥♠↔←↑→↓°±″≥×∝∂•÷≠≡≈…⏐⎯↵ℵℑℜ℘⊗⊕∅∩∪⊃⊇⊄⊂⊆∈∉∠∇®©™∏√⋅¬∧∨⇔⇐⇑⇒⇓◊⟨®©™∑⎛⎜⎝⎡⎢⎣⎧⎨⎩⎪',
        0xf1: '⟩∫⌠⎮⌡⎞⎟⎠⎤⎥⎦⎫⎬⎭'},
    'wingdings': {
        0x20: ' ', 0x28: '☎', 0x2a: '✉', 0x45: '☜☞☝☟', 0x4a: '☺😐☹', 0x6c: '●❍■□□❑❒◆◆◆❖◆', 0x80: _NUMBERS,
        0x9e: '·•▪○○○◉◎❍▪☐', 0xab: '★', 0xd8: '➢', 0xdf: _ARROWS * 2 + '⇦⇨⇧⇩⬄⇳⬁⬀⬃⬂▫▫✗✓☒☑'},
    'wingdings 2': {0x20: ' ', 0x4f: '✗✓☒☑☒☒', 0x69: _NUMBERS, 0x95: '·•●●○○', 0x9f: '▪▪▪■☐'},
    'wingdings 3': {0x20: ' ', 0x21: _ARROWS, 0x31: '↔↕', 0x66: _ARROWS + '↔↕▲▼△▽◀▶◁▷', 0x7c: '◂▸▴', 0x80: '▾▲▼◀▶'},
    'webdings': {0x20: ' ', 0x33: '◂▸▴▾', 0x61: '✓', 0x63: '☐', 0x67: '■', 0x6e: '●', 0x72: '✗?'},
}
_FONTS = {font: {start + place: character for start, run in runs.items() for place, character in enumerate(run)}
          for font, runs in _RUNS.items()}
_MOVED = range(0xf000, 0xf100)
_MOVED_CODE = re.compile('[\uf020-\uf0ff]')
_PRIVATE = range(0xe000, 0xf900)
# Text cannot hold it, so the builder writes U+FFFD in its place and counts it.
_UNKNOWN = '\x00'


def symbol(font: str | None, code: int) -> str:
    """The character a font draws for a code."""
    characters = _FONTS.get((font or '').lower())
    own = code - _MOVED.start if code in _MOVED else code
    if characters is not None and own <= 0xff:
        return characters.get(own, _UNKNOWN)
    return chr(code) if 0x20 <= code <= 0x10ffff and code not in _PRIVATE else _UNKNOWN


def typed(text: str, font: Callable[[], str | None]) -> str:
    """Text as shown: codes someone typed in a symbol font as its characters. The font is asked for only then."""
    if not _MOVED_CODE.search(text) or (name := font() or '').lower() not in _FONTS:
        return text
    return _MOVED_CODE.sub(lambda match: symbol(name, ord(match[0])), text)
