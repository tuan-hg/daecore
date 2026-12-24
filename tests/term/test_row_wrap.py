"""A row keeps its margin and the whole width on its first line; only the rest hangs."""
from __future__ import annotations

import pytest

from daecore import term
from tests.term.shape import terminal_screen
from tests.term.streams import ColorTTY


@pytest.fixture(autouse=True)
def _terminal(monkeypatch):
    monkeypatch.setenv('COLUMNS', '80')
    monkeypatch.setenv('FORCE_COLOR', '1')
    monkeypatch.delenv('NO_COLOR', raising=False)


def _screen(**kwargs) -> list[str]:
    stream = ColorTTY()
    term.step('warn', stream=stream, **kwargs)
    return [line.rstrip() for line in terminal_screen(stream.getvalue(), blank_rows=True) if line.strip()]


def test_a_row_that_fits_the_width_stays_one_line_with_its_margin():
    lines = _screen(label='5 citations to recheck', detail='4 with a changed source · 1 with a removed source')
    assert lines == ['  ▲ 5 citations to recheck — 4 with a changed source · 1 with a removed source']


def test_a_longer_row_keeps_its_margin_and_continues_two_columns_deeper():
    label = 'A retained index generation is waiting for a verified replacement before its diagnostic expiry'
    first, second = _screen(label=label)
    assert first.startswith('  ▲ A retained index generation') and len(first) <= 78
    assert second.startswith('      ') and not second.startswith('       ')
