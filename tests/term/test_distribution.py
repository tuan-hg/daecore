"""Distribution rows draw the progress cells themselves, so colour never arrives as text."""
from __future__ import annotations

import pytest

from daecore import term
from tests.term.shape import strip_ansi
from tests.term.streams import ColorTTY, Plain, Utf8Pipe

ROWS = [('Past week', 174), ('Older', 693)]


@pytest.fixture
def colour(monkeypatch):
    monkeypatch.setenv('FORCE_COLOR', '1')
    monkeypatch.delenv('NO_COLOR', raising=False)


@pytest.fixture
def no_colour(monkeypatch):
    monkeypatch.setenv('NO_COLOR', '1')
    monkeypatch.delenv('FORCE_COLOR', raising=False)


def _render(stream, rows=ROWS, total=1833, **kwargs) -> str:
    term.distribution('Age', rows, total=total, stream=stream, **kwargs)
    return stream.getvalue()


def test_a_colour_terminal_gets_escape_codes_never_their_text(colour):
    text = _render(ColorTTY())
    assert '\x1b[1m▮' in text and '\\x1b' not in text
    assert strip_ansi(text).splitlines() == [
        '', 'Age',
        '  Past week          ▮▯▯▯▯▯▯▯▯▯▯▯    9%  174',
        '  Older              ▮▮▮▮▮▯▯▯▯▯▯▯   38%  693',
    ]


def test_a_pipe_keeps_the_cells_without_any_escape_code(no_colour):
    text = _render(Utf8Pipe())
    assert '\x1b' not in text
    assert '  Past week          ▮▯▯▯▯▯▯▯▯▯▯▯    9%  174' in text.splitlines()


def test_a_legacy_encoding_draws_ascii_cells(no_colour):
    assert '  Past week          [#...........]    9%  174' in _render(Plain()).splitlines()


def test_every_part_under_one_percent_says_so_instead_of_zero_or_one(no_colour):
    parts = [0, 1, 5, 6, 9, 10, 969]
    lines = _render(Utf8Pipe(), rows=[(str(part), part) for part in parts], total=1000).splitlines()
    assert [line.split()[-2] for line in lines[2:]] == ['0%', '<1%', '<1%', '<1%', '<1%', '1%', '97%']


def test_no_parts_draw_nothing(no_colour):
    assert _render(Utf8Pipe(), rows=[]) == ''
