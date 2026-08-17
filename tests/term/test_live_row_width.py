"""The live state row must always fit ONE physical terminal row.

A description sized without reserving the row's own chrome (`│` prefix,
spinner, inter-column spaces, elapsed clock) overflows the real width. The
terminal soft-wraps it, a one-row live region then erases only the row it
believes it drew, and every repaint lands on a NEW line — the spinner scrolls
the screen instead of animating in place.
"""
from __future__ import annotations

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
