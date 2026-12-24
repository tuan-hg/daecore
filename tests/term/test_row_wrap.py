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


@pytest.mark.parametrize('item', ['- ', '* ', '-   ', '  - '])
@pytest.mark.parametrize('columns', range(40, 45))
def test_a_wrapped_list_item_stays_inside_the_terminal_and_under_its_own_text(monkeypatch, item, columns):
    # Five widths, one word's length, so one of them fills a row to its last column.
    monkeypatch.setenv('COLUMNS', str(columns))
    text = ' '.join(['word'] * 30)
    stream = ColorTTY()
    term.excerpt(item + text, max_lines=20, inspect='daecore search --inspect mem_x', stream=stream)
    first, *rest = stream.getvalue().splitlines()
    assert first.startswith('    ' + item + 'word') and len(rest) > 2
    assert max(map(len, [first, *rest])) <= columns
    # A nested item keeps its own spacing, so a space at a wrap can start its next row.
    assert min(len(row) - len(row.lstrip()) for row in rest) == 4 + len(item)
    assert ' '.join([first.strip()[len(item.strip()):], *rest]).split() == text.split()
