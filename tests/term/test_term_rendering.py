"""term.py rendering primitives: tier degrade, semantic status vocabulary,
terminal-width clamping, and opt-in semantic value-color in panels.

term.py is the foundation for ~20 CLI commands + doctor + setup, so these pin
the refinement contract: a refresh must never crash over a glyph, a captured
line must never carry stray escapes, a box/bar must never overflow a narrow
terminal, and WARN must read distinctly from SKIP/INFO.
"""
from __future__ import annotations

import ast
import io
import os
import sys
import unittest
from contextlib import ExitStack
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / 'src'
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import pytest  # noqa: E402
from rich.cells import cell_len  # noqa: E402

from daecore import term  # noqa: E402
from tests._helpers.broken_stream import BROKEN_STREAM_ERRORS, BrokenStream  # noqa: E402
from tests.term.shape import redrawn  # noqa: E402


@BROKEN_STREAM_ERRORS
def test_a_dead_stderr_loses_the_note_while_a_dead_result_stream_still_fails(
    monkeypatch, stream_error,
):
    monkeypatch.setattr(sys, 'stderr', BrokenStream(stream_error))
    term.step('warn', 'workspace sources changed during refresh', detail='1 change', stream=sys.stderr)
    term.emit_line('daecore profile: embed_init.load 1.0ms', stream=sys.stderr)
    with pytest.raises(type(stream_error)):
        term.step('fail', 'result', stream=BrokenStream(stream_error))


@pytest.mark.parametrize('seconds, shown', [
    (0.04, '0.0s'), (9.94, '9.9s'), (9.96, '10s'), (23.4, '23s'), (59.4, '59s'), (59.97, '1m 00s'), (184.2, '3m 04s'),
])
def test_a_time_shows_a_tenth_only_below_ten_seconds_and_never_sixty_seconds(seconds, shown):
    assert term.fmt_secs(seconds) == shown


@pytest.mark.parametrize('milliseconds, shown', [
    (None, '?'), (12.4, '12 ms'), (999.6, '1.0s'), (59970, '1m 00s'), (3_599_800, '1h 00m'), (5_450_000, '1h 30m'),
])
def test_a_recorded_time_reads_like_every_other_time(milliseconds, shown):
    assert term.format_duration_ms_with_seconds(milliseconds) == shown


def test_rich_imports_are_confined_to_terminal_facade():
    """Command/domain modules must not bypass the shared rendering boundary."""
    package_root = SRC / 'daecore'
    violations = []
    for path in package_root.rglob('*.py'):
        if path.is_relative_to(package_root / 'term'):
            continue
        tree = ast.parse(path.read_text(encoding='utf-8'), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                modules = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom):
                modules = [node.module or '']
            else:
                continue
            if any(module == 'rich' or module.startswith('rich.') for module in modules):
                violations.append(f'{path.relative_to(package_root)}:{node.lineno}')
    assert violations == []


@pytest.mark.parametrize('kind', ['task', 'bar', 'lifecycle', 'child'])
def test_rich_live_renderers_never_replace_process_stdio(monkeypatch, kind):
    """Exercise each live route: renaming its constructor must not evade this guard."""
    from daecore.term import live_region
    from tests.term.streams import ColorTTY

    monkeypatch.setenv('FORCE_COLOR', '1')
    monkeypatch.delenv('NO_COLOR', raising=False)
    out, err = ColorTTY(), ColorTTY()
    monkeypatch.setattr(sys, 'stdout', out)
    monkeypatch.setattr(sys, 'stderr', err)
    with ExitStack() as stack:
        if kind == 'task':
            stack.enter_context(term.task('Working', stream=err))
        elif kind == 'bar':
            bar = stack.enter_context(term.Progress('Working', 10, stream=err))
            bar.update(1)
        else:
            flow = stack.enter_context(term.lifecycle('Operation', stream=err) if kind == 'lifecycle'
                                       else term.child_flow(stream=err))
            flow.stage('apply', 'Working')
        assert live_region._LIVE_RENDERERS[id(err)].is_started
        assert sys.stdout is out
        assert sys.stderr is err
    assert sys.stdout is out
    assert sys.stderr is err


class _ColorTTY(io.StringIO):
    """A UTF-8, color-capable TTY (glyphs + ANSI, with FORCE_COLOR)."""
    encoding = 'utf-8'

    def isatty(self) -> bool:
        return True


class _Plain(io.StringIO):
    """A captured/legacy stream: not a TTY, no UTF-8 -> ASCII, no color."""
    encoding = None

    def isatty(self) -> bool:
        return False


class TermWidthTests(unittest.TestCase):
    def test_columns_env_honored_and_floored(self):
        with mock.patch.dict(os.environ, {'COLUMNS': '50'}, clear=False):
            self.assertEqual(term.term_width(_Plain()), 50)
        with mock.patch.dict(os.environ, {'COLUMNS': '5'}, clear=False):
            self.assertGreaterEqual(term.term_width(_Plain()), 24)  # floored

    def test_default_when_unknown(self):
        with mock.patch.dict(os.environ, {}, clear=True), \
             mock.patch.object(os, 'get_terminal_size', side_effect=OSError):
            self.assertEqual(term.term_width(_Plain(), default=77), 77)


class StatusVocabTests(unittest.TestCase):
    def test_warn_is_distinct_from_skip_and_info(self):
        self.assertIn('warn', term.STATUS_MARKS)
        warn_glyph, warn_codes = term.STATUS_MARKS['warn']
        self.assertEqual(warn_codes, ('yellow',))
        skip_glyph, skip_codes = term.STATUS_MARKS['skip']
        self.assertEqual(skip_codes, ('dim',))           # muted, not a caution color
        self.assertNotEqual(warn_glyph, skip_glyph)
        self.assertNotEqual(term.STATUS_MARKS['info'][1], warn_codes)

    def test_warn_step_renders_amber_glyph(self):
        with mock.patch.dict(os.environ, {'FORCE_COLOR': '1', 'NO_COLOR': ''}, clear=False):
            s = _ColorTTY()
            term.step('warn', 'something degraded', stream=s)
            out = s.getvalue()
        self.assertIn('▲', out)
        self.assertIn('\x1b[33m', out)                   # yellow

    def test_warn_glyph_has_ascii_fallback(self):
        self.assertEqual(term.glyph('▲', _Plain()), '!')


class RenderedBlockTests(unittest.TestCase):
    def test_multiline_block_preserves_owned_hierarchy_without_header_chrome(self):
        s = _Plain()

        term.block('SECTION\n  finding\n\nNEXT\n  action', stream=s)

        self.assertEqual(s.getvalue(), 'SECTION\n  finding\n\nNEXT\n  action\n')

    def test_block_does_not_duplicate_an_existing_final_newline(self):
        s = _Plain()

        term.block('already complete\n', stream=s)

        self.assertEqual(s.getvalue(), 'already complete\n')


class PanelTests(unittest.TestCase):
    def test_value_color_applied_and_borderless(self):
        with mock.patch.dict(os.environ, {'FORCE_COLOR': '1', 'NO_COLOR': ''}, clear=False):
            s = _ColorTTY()
            term.panel(
                'daemon',
                [('state', 'running', ('green',)), ('bind', '127.0.0.1:7424')],
                stream=s,
            )
            out = s.getvalue()
        self.assertIn('\x1b[32m', out)                   # green value
        self.assertIn('running', out)
        for ch in '╭╮╰╯─│├┤':                            # the box border is retired
            self.assertNotIn(ch, out)

    def test_captured_degrade_no_escapes_flat_rows(self):
        s = _Plain()
        with mock.patch.dict(os.environ, {'NO_COLOR': '1'}, clear=False):
            term.panel('t', [('k', 'v')], stream=s)
            out = s.getvalue()
        self.assertNotIn('\x1b[', out)                   # no ANSI in a captured stream
        self.assertEqual(out.splitlines(), ['', 't', f"  {'k':<17}  v"])

    def test_the_titled_blocks_of_a_screen_share_one_label_column(self):
        def value_columns(columns, *blocks):
            with mock.patch.dict(os.environ, {'COLUMNS': str(columns), 'NO_COLOR': '1'}, clear=False):
                s = _ColorTTY()
                for title, label in blocks:
                    term.panel(title, [(label, 'value')], stream=s)
            return [line.index('value') for line in s.getvalue().splitlines() if 'value' in line]

        self.assertEqual(value_columns(100, ('Resources', 'RAM'), ('Memory use', 'Agent connections')), [21, 21])
        # A longer label moves only its own block, and a review page fits its column to its own labels.
        self.assertEqual(value_columns(100, ('Workspaces', 'a-workspace-of-25-letters'), ('Memory', 'Saved'), ('', 'Files')),
                         [29, 21, 9])
        # Without room for the shared column, a block keeps its own.
        self.assertEqual(value_columns(40, ('Resources', 'RAM')), [7])

    def test_a_block_can_line_up_with_the_names_of_the_others(self):
        for columns, expected in ((100, 29), (48, 7)):
            with mock.patch.dict(os.environ, {'COLUMNS': str(columns), 'NO_COLOR': '1'}, clear=False):
                s = _ColorTTY()
                term.panel('Workspaces', [('RAM', 'value')], aligned_with=('a-workspace-of-25-letters',), stream=s)
            self.assertEqual(s.getvalue().splitlines()[-1].index('value'), expected)

    def test_width_clamp_no_line_overflows(self):
        with mock.patch.dict(os.environ, {'COLUMNS': '30', 'NO_COLOR': '1'}, clear=False):
            s = _ColorTTY()
            term.panel(
                'title',
                [('a-very-long-label-name',
                  'a-very-long-value-that-would-overflow-this-narrow-terminal-badly')],
                stream=s,
            )
            out = s.getvalue()
        for line in out.splitlines():
            self.assertLessEqual(len(line), 30, f'line overflows 30 cols: {line!r}')


@pytest.mark.parametrize('width', [24, 44, 80])
@pytest.mark.parametrize('renderer', ['header', 'step', 'summary'])
def test_durable_rows_wrap_complete_styled_text_and_elapsed(monkeypatch, width, renderer):
    from rich.cells import cell_len

    monkeypatch.setenv('COLUMNS', str(width))
    monkeypatch.setenv('FORCE_COLOR', '1')
    monkeypatch.delenv('NO_COLOR', raising=False)
    text = '12 passed · 1 unavailable · diagnosis partial 界' + '界e\u0301' * 30
    stream = _ColorTTY()
    if renderer == 'header':
        term.header(text, subtitle='10.0s', stream=stream)
    elif renderer == 'step':
        term.step('warn', term.style(text, 'yellow', stream=stream), elapsed='10.0s', stream=stream)
    else:
        term.summary(text, elapsed='10.0s', ok=None, stream=stream)
    output = stream.getvalue()
    plain = term.ANSI_RE.sub('', output)
    assert '\x1b' not in plain  # no escape sequence was split across rows
    assert all(cell_len(line) <= width for line in plain.splitlines())
    assert ''.join(text.split()) in ''.join(plain.split())
    assert '10.0s' in plain


def test_piped_summary_remains_a_complete_single_row_at_narrow_width(monkeypatch):
    monkeypatch.setenv('COLUMNS', '24')
    monkeypatch.setenv('NO_COLOR', '1')
    stream = _Plain()
    text = '12 passed · 1 unavailable · diagnosis partial'
    term.summary(text, elapsed='10.0s', stream=stream)
    assert stream.getvalue().splitlines() == ['', f'+ {text} - 10.0s']


@pytest.mark.parametrize('suffix', ['', 'x' * 30])
def test_wrapped_diagnostic_fields_preserve_embedded_line_breaks(monkeypatch, suffix):
    monkeypatch.setenv('COLUMNS', '24')
    monkeypatch.setenv('NO_COLOR', '1')
    stream = _ColorTTY()
    term.panel('Update state', [('rollback', 'first\nsecond-' + suffix)], stream=stream)
    output = stream.getvalue()
    assert 'first\nsecond-' in output
    assert 'firstsecond' not in output
    assert output.count('x') == len(suffix)


class LifecycleRowWidthTests(unittest.TestCase):
    def test_long_update_stage_wraps_with_right_edge_slack(self):
        label = 'Installing runtime daecore-0.1.0+srcf65cf46f'
        detail = 'side-by-side install + atomic current-pointer flip'

        for width in (60, 80, 90, 100):
            with self.subTest(width=width), mock.patch.dict(
                os.environ,
                {'COLUMNS': str(width), 'FORCE_COLOR': '1', 'NO_COLOR': ''},
                clear=False,
            ):
                stream = _ColorTTY()
                with term.lifecycle('daecore update', stream=stream) as flow:
                    flow.stage('apply', label, detail=detail)
                    rows = redrawn(stream)

                    self.assertTrue(all(len(row) <= width - 2 for row in rows))
                    compact = ''.join(''.join(rows).split())
                    self.assertIn(''.join(label.split()), compact)
                    self.assertIn(''.join(detail.split()), compact)
                    flow.finish('complete')


class ProgressPlaceTests(unittest.TestCase):
    """Where the work is now has a row of its own beneath the bar, so it never moves the numbers."""

    def _rows(self, place, columns='80'):
        with mock.patch.dict(os.environ, {'COLUMNS': columns, 'FORCE_COLOR': '1', 'NO_COLOR': ''}, clear=False):
            stream = _ColorTTY()
            with term.Progress('ingesting', 100, stream=stream) as p:
                p.update(20)
                p.set_place('earlier.md')
                p.set_place(place)
                return redrawn(stream)

    def test_a_place_stands_beneath_the_bar_and_goes_when_it_is_cleared(self):
        rows = self._rows('docs/guide.md')
        self.assertIn('20/100', rows[-2])
        self.assertEqual(rows[-1], '    docs/guide.md')
        self.assertIn('20/100', self._rows('')[-1])

    def test_a_place_too_long_for_its_row_keeps_its_end(self):
        for folder in ('folder/', '資料/'):  # single and double width characters
            with self.subTest(folder=folder):
                row = self._rows(folder * 40 + 'guide.md', columns='40')[-1]
                self.assertRegex(row, r'^    ….*guide\.md$')
                self.assertIn(cell_len(row), (37, 38))

    def test_a_captured_place_never_prints(self):
        s = _Plain()
        p = term.Progress('ingesting', 100, stream=s)
        p.set_place('docs/guide.md')
        p.update(100)
        self.assertEqual(s.getvalue(), '')
        p.close()
        self.assertNotIn('guide', s.getvalue())
        self.assertEqual(len(s.getvalue().splitlines()), 1)


def test_a_compact_moment_takes_its_time_and_the_year_from_the_machine_calendar(monkeypatch):
    from datetime import UTC, datetime, timedelta, timezone

    from daecore import time_utils
    from daecore.local_zone import tzinfo_zone

    local = time_utils.LocalCalendar(tzinfo_zone(timezone(timedelta(hours=-5))))
    monkeypatch.setattr(time_utils, 'calendar', lambda: local)
    # Just after midnight UTC on New Year's Day is still the old year's evening here.
    monkeypatch.setattr(time_utils, 'utc_now', lambda: datetime(2027, 1, 1, 0, 30, tzinfo=UTC))
    assert term.format_when(datetime(2026, 12, 31, 3, 15, tzinfo=UTC)) == '30 Dec 22:15'
    assert term.format_when(datetime(2027, 1, 1, 0, 15, tzinfo=UTC).timestamp()) == '31 Dec 19:15'
    assert term.format_when(datetime(2025, 7, 1, 12, tzinfo=UTC)) == '1 Jul 2025 07:00'


if __name__ == '__main__':  # pragma: no cover
    unittest.main()
