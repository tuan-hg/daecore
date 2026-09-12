"""The live state row must always fit ONE physical terminal row.

A description sized without reserving the row's own chrome (`│` prefix,
spinner, inter-column spaces, elapsed clock) overflows the real width. The
terminal soft-wraps it, a one-row live region then erases only the row it
believes it drew, and every repaint lands on a NEW line — the spinner scrolls
the screen instead of animating in place.
"""
from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / 'src'
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from daecore import term  # noqa: E402

from .shape import strip_ansi, terminal_screen  # noqa: E402
from .streams import ColorTTY  # noqa: E402

# The real pair that broke: a long version string plus a long detail.
LABEL = 'Installing runtime daecore-0.2.0+src5f149813'
DETAIL = 'side-by-side install + atomic current-pointer flip'


class LiveRowWidthTests(unittest.TestCase):

    def test_child_without_animation_uses_the_live_safe_output_boundary(self):
        import importlib

        lifecycle = importlib.import_module('daecore.term.lifecycle')
        with mock.patch.dict(os.environ, {'NO_COLOR': '1'}), \
             mock.patch.object(lifecycle, '_emit_text', wraps=lifecycle._emit_text) as emit:
            stream = ColorTTY()
            with term.ChildFlow(stream=stream) as flow:
                flow.stage('apply', 'Preparing models')
            emit.assert_called_once_with(stream, '  Preparing models\n')

    def test_clipped_labels_keep_their_truncation_marker_before_loading_dots(self):
        with mock.patch.dict(os.environ, {'FORCE_COLOR': '1', 'NO_COLOR': ''}), \
             mock.patch.object(term, 'term_width', return_value=45):
            stream = ColorTTY()
            with term.ChildFlow(stream=stream) as flow:
                flow.stage('apply', LABEL, detail=DETAIL)
                progress, task_id = flow._rich
                column = next(column for column in progress.columns if type(column).__name__ == '_Desc')
                self.assertTrue(column.render(progress.tasks[task_id]).plain.endswith('…...'))

    def test_spinner_frames_do_not_repeat_terminal_size_probes(self):
        with mock.patch.dict(os.environ, {'FORCE_COLOR': '1', 'NO_COLOR': ''}), \
             mock.patch.object(term, 'term_width', return_value=60) as width:
            with term.task(LABEL, stream=ColorTTY()) as task:
                progress, task_id = task._rich
                column = next(column for column in progress.columns if type(column).__name__ == '_Desc')
                column.render(progress.tasks[task_id])
                before = width.call_count
                for _ in range(50):
                    column.render(progress.tasks[task_id])
                self.assertEqual(width.call_count, before)

    def test_loading_dots_precede_elapsed_time_without_repeating(self):
        label = 'Backing up memories and settings'
        with mock.patch.dict(os.environ, {'FORCE_COLOR': '1', 'NO_COLOR': ''}):
            for kind in ('child', 'task'):
                with self.subTest(kind=kind):
                    stream = ColorTTY()
                    context = term.ChildFlow(stream=stream) if kind == 'child' else term.task(label, stream=stream)
                    with context as active:
                        if kind == 'child':
                            active.stage('apply', label)
                        active._rich[0].refresh()
                        self.assertRegex(strip_ansi(stream.getvalue()), r'Backing up memories and settings\.{3} +\d')
                        self.assertNotIn('settings....', strip_ansi(stream.getvalue()))

    def test_child_flow_reserves_chrome_and_returns_the_row_after_a_bar(self):
        # Import before patching the facade: this module binds its width seam
        # at import, so importing it under a mock would leak that width later.
        from daecore.term import _console

        for width in (24, 60, 91):
            with self.subTest(width=width):
                stream = ColorTTY()
                with mock.patch.object(term, 'term_width', return_value=width), mock.patch.object(
                    _console, 'term_width', return_value=width,
                ), mock.patch.dict(
                    os.environ, {'FORCE_COLOR': '1', 'NO_COLOR': ''},
                ):
                    with term.ChildFlow(stream=stream) as flow:
                        flow.stage('apply', LABEL, detail=DETAIL)
                        progress, task_id = flow._rich
                        description = progress.tasks[task_id].description
                        chrome = 5 + len(term._fmt_secs(12 * 60 + 34)) + 1
                        self.assertLessEqual(len(description) + chrome, width)
                        with term.Progress('Embedding', 100, stream=stream) as bar:
                            bar.update(40)
                            self.assertIsNotNone(bar._rich)
                            self.assertIsNone(flow._rich)
                        flow.stage('verify', 'Checking stored data')
                        self.assertIsNotNone(flow._rich)
                self.assertNotIn('Success!', strip_ansi(stream.getvalue()))

    def _render(self, width: int) -> list[str]:
        s = ColorTTY()
        with mock.patch.object(term, 'term_width', return_value=width):
            with term.lifecycle('update', stream=s) as rail:
                rail.stage('apply', LABEL, detail=DETAIL)
        return terminal_screen(s.getvalue())

    def test_description_reserves_the_rows_own_chrome(self):
        """The budget must leave room for prefix, spinner, spaces and clock.

        The expectation is DERIVED from the row's parts, never read back from
        the reservation constant — asserting against the constant would pass
        for any value of it, including the one this test exists to reject.
        """
        # `│` + sep + spinner + sep + <description> + sep + clock, and the
        # console deliberately leaves the terminal's final cell unused.
        chrome = 1 + 1 + 1 + 1 + 1 + len(term._fmt_secs(12 * 60 + 34)) + 1
        for width in (24, 25, 60, 80, 91, 100, 120):
            with self.subTest(width=width):
                with mock.patch.object(term, 'term_width', return_value=width):
                    rail = term.lifecycle('update', stream=ColorTTY())
                    rail._active = ('apply', LABEL, DETAIL)
                    body = rail._display_text()
                self.assertLessEqual(
                    len(body) + chrome, width,
                    f'description overruns the row at width={width}',
                )

    def test_rendered_row_never_exceeds_the_terminal_width(self):
        """End to end: no emitted line may exceed the real column count."""
        for width in (24, 25, 60, 80, 91, 120):
            with self.subTest(width=width):
                for line in self._render(width):
                    self.assertLessEqual(
                        len(strip_ansi(line)), width,
                        f'row wraps at width={width}: {line!r}',
                    )

    def test_long_state_does_not_stack_repeated_spinner_rows(self):
        """The regression itself: one live state, not a column of frames."""
        screen = [ln for ln in self._render(91) if strip_ansi(ln).strip()]
        spinner_rows = [
            ln for ln in screen
            if any(g in ln for g in '⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏')
        ]
        self.assertLessEqual(
            len(spinner_rows), 1,
            f'live row repainted onto new lines: {spinner_rows}',
        )

    def test_chrome_reservation_covers_the_widest_clock(self):
        """`_fmt_secs` reaches "12m 34s"; the reservation must cover it."""
        widest = term._fmt_secs(12 * 60 + 34)
        self.assertEqual(widest, '12m 34s')
        # prefix(1) + sep(1) + spinner(1) + sep(1) + sep(1) + clock + final cell
        self.assertGreaterEqual(term._LIVE_ROW_CHROME, 5 + len(widest) + 1)


if __name__ == '__main__':
    unittest.main()
