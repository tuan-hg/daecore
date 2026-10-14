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

from rich.cells import cell_len  # noqa: E402

from daecore import term  # noqa: E402

from .shape import strip_ansi, terminal_screen  # noqa: E402
from .streams import ColorTTY  # noqa: E402

# The real pair that broke: a long version string plus a long detail.
LABEL = 'Installing runtime daecore-0.2.0+src5f149813'
DETAIL = 'side-by-side install + atomic current-pointer flip'


class LiveRowWidthTests(unittest.TestCase):

    def test_child_without_animation_uses_the_live_safe_output_boundary(self):
        stream = ColorTTY()
        with mock.patch.dict(os.environ, {'FORCE_COLOR': '1', 'NO_COLOR': ''}):
            with term.Progress('Outer work', 10, stream=stream) as bar:
                bar.update(1)
                with mock.patch.dict(os.environ, {'NO_COLOR': '1'}):
                    with term.ChildFlow(stream=stream) as flow:
                        flow.stage('apply', 'Preparing models')
                bar.update(2)
                visible = terminal_screen(stream.getvalue())
                self.assertEqual([line for line in visible if 'Preparing models' in line],
                                 ['  Preparing models'])

    def test_clipped_labels_keep_their_truncation_marker_before_loading_dots(self):
        with mock.patch.dict(os.environ, {'FORCE_COLOR': '1', 'NO_COLOR': ''}), \
             mock.patch.dict(os.environ, {'COLUMNS': '45'}):
            stream = ColorTTY()
            with term.ChildFlow(stream=stream) as flow:
                flow.stage('apply', LABEL, detail=DETAIL)
                progress, task_id = flow._rich
                column = next(column for column in progress.columns if type(column).__name__ == '_Desc')
                self.assertTrue(column.render(progress.tasks[task_id]).plain.endswith('…...'))

    def test_spinner_frames_do_not_repeat_terminal_size_probes(self):
        with mock.patch.dict(os.environ, {'FORCE_COLOR': '1', 'NO_COLOR': ''}), \
             mock.patch('daecore.term.capabilities.term_width', return_value=60) as width:
            with term.task(LABEL, stream=ColorTTY()) as task:
                progress, task_id = task._rich
                column = next(column for column in progress.columns if type(column).__name__ == '_Desc')
                column.render(progress.tasks[task_id])
                before = width.call_count
                self.assertGreater(before, 0)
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
        for width in (24, 60, 91):
            with self.subTest(width=width):
                stream = ColorTTY()
                with mock.patch.dict(
                    os.environ, {'FORCE_COLOR': '1', 'NO_COLOR': '', 'COLUMNS': str(width)},
                ):
                    with term.ChildFlow(stream=stream) as flow:
                        flow.stage('apply', LABEL, detail=DETAIL)
                        with term.Progress('Embedding', 100, stream=stream) as bar:
                            bar.update(40)
                            self.assertIsNotNone(bar._rich)
                            self.assertIsNone(flow._rich)
                        flow.stage('verify', 'Checking stored data')
                        self.assertIsNotNone(flow._rich)
                self.assertNotIn('Complete', strip_ansi(stream.getvalue()))

    def _render(self, width: int) -> list[str]:
        s = ColorTTY()
        with mock.patch.dict(os.environ, {'FORCE_COLOR': '1', 'NO_COLOR': '', 'COLUMNS': str(width)}):
            with term.lifecycle('update', stream=s) as rail:
                rail.stage('apply', LABEL, detail=DETAIL)
                self.assertIsNotNone(rail._rich, 'the live row must actually render')
        return terminal_screen(s.getvalue())

    def _live_frame(self, width: int) -> tuple[str, str]:
        """A settled rail row and the live row below it, mid-command."""
        stream = ColorTTY()
        with mock.patch.dict(os.environ, {'FORCE_COLOR': '1', 'NO_COLOR': '', 'COLUMNS': str(width)}):
            with term.lifecycle('Update Daecore', stream=stream) as flow:
                flow.stage('preflight', 'Preparing the update', settled='Update prepared')
                flow.stage('apply', 'Installing')
                term.step('info', 'Saving the previous index for recovery', stream=stream)
                screen = [strip_ansi(line).rstrip() for line in terminal_screen(stream.getvalue())]
        settled = next(line for line in screen if 'Update prepared' in line)
        live = next(line for line in screen if 'Saving the previous index' in line)
        return settled, live

    def test_live_timer_ends_in_the_finished_rows_column(self):
        """A wide terminal keeps the live row's elapsed time where finished rows end."""
        settled, live = self._live_frame(120)
        self.assertEqual(cell_len(settled), 79)
        self.assertEqual(cell_len(live), cell_len(settled))

    def test_live_row_leaves_two_cells_on_a_narrow_terminal(self):
        """One miscounted wide character still cannot reach the final column."""
        _settled, live = self._live_frame(60)
        self.assertLessEqual(cell_len(live), 58)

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
            if any(g in ln for g in '◐◓◑◒')
        ]
        self.assertLessEqual(
            len(spinner_rows), 1,
            f'live row repainted onto new lines: {spinner_rows}',
        )

if __name__ == '__main__':
    unittest.main()
