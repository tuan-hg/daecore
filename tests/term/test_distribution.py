"""Distribution rows draw the progress cells themselves, so colour never arrives as text."""
from __future__ import annotations

import pytest

from daecore import term
from tests.term.shape import strip_ansi
from tests.term.streams import ColorTTY, Plain, Utf8Pipe

ROWS = [('past week', 174), ('older', 693)]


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
    assert '\x1b[36m▮' in text and '\\x1b' not in text
    assert strip_ansi(text).splitlines() == [
        '', 'Age',
        '  past week  ▮▯▯▯▯▯▯▯▯▯▯▯    9%  174',
        '      older  ▮▮▮▮▮▯▯▯▯▯▯▯   38%  693',
    ]


def test_a_pipe_keeps_the_cells_without_any_escape_code(no_colour):
    text = _render(Utf8Pipe())
    assert '\x1b' not in text
    assert '  past week  ▮▯▯▯▯▯▯▯▯▯▯▯    9%  174' in text.splitlines()


def test_a_legacy_encoding_draws_ascii_cells(no_colour):
    assert '  past week  [#...........]    9%  174' in _render(Plain()).splitlines()


def test_a_part_under_one_percent_is_not_shown_as_zero(no_colour):
    lines = _render(Utf8Pipe(), rows=[('scripts', 1), ('agents', 999)], total=1000).splitlines()
    assert lines[2].endswith(' <1%    1') and lines[3].endswith('100%  999')


def test_no_parts_draw_nothing(no_colour):
    assert _render(Utf8Pipe(), rows=[]) == ''
