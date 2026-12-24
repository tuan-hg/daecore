"""Wrapped live regions preserve content and erase every owned physical row."""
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
from daecore.term import live_region  # noqa: E402

from .shape import redrawn, strip_ansi, terminal_screen  # noqa: E402
from .streams import ColorTTY  # noqa: E402

# The real pair that broke: a long version string plus a long detail.
LABEL = 'Installing runtime daecore-0.2.0+src5f149813'
DETAIL = 'side-by-side install + atomic current-pointer flip'


class LiveRowWidthTests(unittest.TestCase):

    def test_wrapped_labels_and_detail_keep_every_word(self):
        with mock.patch.dict(os.environ, {'FORCE_COLOR': '1', 'NO_COLOR': '', 'COLUMNS': '45'}):
            stream = ColorTTY()
            with term.ChildFlow(stream=stream) as flow:
                flow.stage('apply', LABEL, detail=DETAIL)
                rendered = '\n'.join(redrawn(stream))
                compact = ''.join(rendered.split())
                self.assertIn(''.join(LABEL.split()), compact)
                self.assertIn(''.join(DETAIL.split()), compact)
                self.assertNotIn('…', rendered)

    def test_elapsed_time_follows_the_in_progress_label(self):
        label = 'Backing up memories and settings'
        with mock.patch.dict(os.environ, {'FORCE_COLOR': '1', 'NO_COLOR': ''}):
            for kind in ('child', 'task'):
                with self.subTest(kind=kind):
                    stream = ColorTTY()
                    context = term.ChildFlow(stream=stream) if kind == 'child' else term.task(label, stream=stream)
                    with context as active:
                        if kind == 'child':
                            active.stage('apply', label)
                        self.assertRegex('\n'.join(redrawn(stream)), r'Backing up memories and settings\.\.\. · \d')

    def test_child_flow_keeps_one_row_through_a_bar_at_every_width(self):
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
                            rows = ' '.join(redrawn(stream))
                            self.assertIn('40%', rows)
                            self.assertNotIn('Installing', rows)
                        flow.stage('verify', 'Checking stored data')
                        self.assertIn('Checking', ' '.join(redrawn(stream)))
                self.assertNotIn('Complete', strip_ansi(stream.getvalue()))

    def _render(self, width: int) -> list[str]:
        s = ColorTTY()
        with mock.patch.dict(os.environ, {'FORCE_COLOR': '1', 'NO_COLOR': '', 'COLUMNS': str(width)}):
            with term.lifecycle('update', stream=s) as flow:
                flow.stage('apply', LABEL, detail=DETAIL)
                self.assertIn(id(s), live_region._LIVE_RENDERERS, 'the live row must actually render')
        return terminal_screen(s.getvalue())

    def _live_frame(self, width: int) -> tuple[str, str]:
        """A settled flow row and the live row below it, mid-command."""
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

    def test_live_and_completed_timers_stay_beside_the_operation(self):
        settled, live = self._live_frame(120)
        self.assertRegex(settled, r'Update prepared · \d')
        self.assertRegex(live, r'Saving the previous index for recovery\.\.\. · \d')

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
