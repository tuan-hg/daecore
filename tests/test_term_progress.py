"""Progress renderer — TTY in-place updates vs non-TTY milestone lines."""
from __future__ import annotations

import io
import os
import time
import unittest
from unittest import mock

from daecore.term import _ANSI_RE, _SPIN_UNICODE, Progress, _bar, _fmt_eta_coarse


class _Stream(io.StringIO):
    def __init__(self, tty: bool) -> None:
        super().__init__()
        self._tty = tty

    def isatty(self) -> bool:
        return self._tty


class _Utf8Tty(_Stream):
    """A UTF-8-capable interactive stream so the Unicode bar tier engages."""

    encoding = 'utf-8'

    def __init__(self) -> None:
        super().__init__(tty=True)


def _render_live_row(rp) -> str:
    """Render a live region's current row on a STANDALONE console.

    Printing through the region's own console entangles with its refresh
    loop (the capture picks up a stale cached frame alongside the print);
    a fresh console of the same width renders the row deterministically.
    """
    from rich.console import Console
    c = Console(file=io.StringIO(), force_terminal=True, width=rp.console.width,
                highlight=False, markup=False, emoji=False)
    with c.capture() as cap:
        c.print(rp.get_renderable())
    return cap.get()


class NonTtyTests(unittest.TestCase):
    def test_milestone_lines_are_sparse_and_newline_terminated(self):
        out = _Stream(tty=False)
        with Progress('embedding', 1000, stream=out, milestone_pct=25) as p:
            for i in range(1, 1001):
                p.update(i)
        text = out.getvalue()
        self.assertNotIn('\r', text)
        lines = [ln for ln in text.splitlines() if ln]
        # 25/50/75/100 milestones plus the close line.
        self.assertLessEqual(len(lines), 5)
        self.assertIn('embedding: 25% (250/1000)', text)
        self.assertIn('embedding: 1000/1000 in', text)

    def test_zero_total_renders_nothing(self):
        out = _Stream(tty=False)
        with Progress('embedding', 0, stream=out) as p:
            p.update(0)
        self.assertEqual(out.getvalue(), '')


class TtyTests(unittest.TestCase):
    def test_exception_in_context_renders_failure_not_ok(self):
        out = _Stream(tty=True)
        with mock.patch.dict(os.environ, {'NO_COLOR': '1'}, clear=False):
            with self.assertRaises(ValueError):
                with Progress('embedding', 4, stream=out, min_interval=0.0) as p:
                    p.update(2)
                    raise ValueError('boom')
        text = out.getvalue()
        self.assertIn('x embedding', text)      # ✗ -> 'x' on a plain stream
        self.assertIn('failed', text)
        self.assertNotIn('+ embedding', text)   # never a green ok line on failure

    def test_inplace_updates_use_carriage_return_and_final_newline(self):
        out = _Stream(tty=True)
        with mock.patch.dict(os.environ, {'NO_COLOR': '1'}, clear=False):
            with Progress('embedding', 4, stream=out, min_interval=0.0) as p:
                for i in range(1, 5):
                    p.update(i)
        text = out.getvalue()
        self.assertIn('\r', text)
        self.assertIn('[########################]', text)
        self.assertIn('100%', text)
        self.assertNotIn('4/4', text)
        self.assertNotIn('/s', text)
        self.assertTrue(text.endswith('\n'))
        # B′ register: the settled result line is quiet (no ok-glyph) — the
        # cleared bar is replaced by the indented step line.
        self.assertIn('\r  embedding', text)

    def test_done_never_exceeds_total(self):
        out = _Stream(tty=True)
        with mock.patch.dict(os.environ, {'NO_COLOR': '1'}, clear=False):
            p = Progress('x', 3, stream=out, min_interval=0.0)
            p.update(99)
            p.close()
        text = out.getvalue()
        self.assertIn('100%', text)
        self.assertIn('\r  x', text)  # B′: quiet settled line, no ok-glyph

    def test_update_after_close_is_ignored(self):
        out = _Stream(tty=True)
        p = Progress('x', 3, stream=out, min_interval=0.0)
        p.close()
        before = out.getvalue()
        p.update(2)
        self.assertEqual(out.getvalue(), before)

    def test_duplicate_visible_frames_are_not_rewritten(self):
        out = _Stream(tty=True)
        with mock.patch.dict(os.environ, {'NO_COLOR': '1'}, clear=False):
            p = Progress('embedding', 100, stream=out, min_interval=0.0)
            for _ in range(10):
                p.update(1)
        self.assertEqual(out.getvalue().count('  1%'), 1)

    def test_cursor_is_hidden_and_restored_only_on_color_utf8_tty(self):
        with mock.patch.dict(os.environ, {'FORCE_COLOR': '1'}, clear=False):
            os.environ.pop('NO_COLOR', None)
            out = _Utf8Tty()
            p = Progress('embedding', 4, stream=out, min_interval=0.0)
            p.update(1)
            p.close()
        text = out.getvalue()
        # The live region owns the cursor: hidden at least once, and every
        # hide is balanced by a restore so the terminal is never left blind.
        self.assertIn('\x1b[?25l', text)
        self.assertEqual(text.count('\x1b[?25l'), text.count('\x1b[?25h'))

        plain = _Stream(tty=True)
        with mock.patch.dict(os.environ, {'NO_COLOR': '1'}, clear=False):
            p = Progress('embedding', 4, stream=plain, min_interval=0.0)
            p.update(1)
            p.close()
        plain_text = plain.getvalue()
        self.assertNotIn('\x1b[?25l', plain_text)
        self.assertNotIn('\x1b[?25h', plain_text)

    def test_color_tty_close_clears_bar_and_renders_step_result(self):
        with mock.patch.dict(os.environ, {'FORCE_COLOR': '1'}, clear=False):
            os.environ.pop('NO_COLOR', None)
            out = _Utf8Tty()
            p = Progress('  classifying', 4, stream=out, min_interval=0.0)
            p.update(2)
            p.close()
        text = out.getvalue()
        clean = _ANSI_RE.sub('', text).replace('\x1b[?25l', '').replace('\x1b[?25h', '')
        # The transient bar left a settled result line. B′: the two-space
        # indent marks it (bar frames render '⠙ classifying' — one space);
        # no newline anchor, because Rich's non-SGR erase codes survive the
        # SGR-only strip and sit glued before the line.
        self.assertIn('  classifying', clean)
        self.assertNotIn('✓ classifying', clean)  # quiet success, no ok-glyph
        self.assertTrue(text.endswith('\n'))

    def test_color_tty_line_keeps_moving_while_percent_is_static(self):
        # Motion proof: drive a single update() (percent frozen) and let the
        # animation thread tick for a beat. More than one distinct spinner
        # glyph must reach the stream — that is what stops a stalled phase from
        # reading as "done". Loose tolerance (>1 glyph), never an exact count.
        with mock.patch.dict(os.environ, {'FORCE_COLOR': '1'}, clear=False):
            os.environ.pop('NO_COLOR', None)
            out = _Utf8Tty()
            p = Progress('embedding', 1000, stream=out, min_interval=0.0)
            p.update(620)          # percent fixed at 62% for the whole window
            time.sleep(0.35)       # ~3 anim ticks at the 0.1s cadence
            p.close()
        text = out.getvalue()
        seen = {g for g in _SPIN_UNICODE if g in text}
        self.assertGreater(
            len(seen), 1,
            f'expected the spinner to advance through >1 glyph, saw {seen!r}',
        )
        # The live region must be fully released after close().
        self.assertIsNone(p._rich)

    def test_live_row_shape_spin_label_bar_pct(self):
        # The animated row carries label + percent — never a raw count or a
        # rate. Rendered deterministically from the live region's renderable
        # on a standalone console (no refresh-tick race), shape-asserted
        # rather than byte-pinned.
        with mock.patch.dict(os.environ, {'FORCE_COLOR': '1'}, clear=False):
            os.environ.pop('NO_COLOR', None)
            out = _Utf8Tty()
            p = Progress('  classifying', 100, stream=out, min_interval=0.0)
            try:
                p.update(62)
                self.assertIsNotNone(p._rich)
                clean = _ANSI_RE.sub('', _render_live_row(p._rich[0]))
            finally:
                p.close()
        self.assertIn('classifying', clean)
        self.assertIn('62%', clean)
        self.assertNotIn('62/100', clean)   # no raw count
        self.assertNotIn('/s', clean)       # no rate


class EtaCoarseTests(unittest.TestCase):
    def test_suppresses_tiny_eta(self):
        self.assertEqual(_fmt_eta_coarse(4.9), '')

    def test_rounds_sub_minute_eta_to_nearest_five_seconds(self):
        self.assertEqual(_fmt_eta_coarse(30), '~30s')
        self.assertEqual(_fmt_eta_coarse(32), '~30s')
        self.assertEqual(_fmt_eta_coarse(33), '~35s')

    def test_formats_minute_and_hour_eta(self):
        self.assertEqual(_fmt_eta_coarse(90), '~2 min')
        self.assertEqual(_fmt_eta_coarse(3900), '~1h 5m')


class UnicodeBarTests(unittest.TestCase):
    def test_statusline_cells_on_utf8(self):
        # Statusline-matched binary cells: ▮ fill, ▯ remainder, no caps.
        plain = _ANSI_RE.sub('', _bar(1, 2, 10, stream=_Utf8Tty()))  # 50%
        self.assertEqual(plain, '▮▮▮▮▮▯▯▯▯▯')
        for retired in '▕▏█░':
            self.assertNotIn(retired, plain)

    def test_cells_clamp_at_empty_and_full(self):
        self.assertEqual(_ANSI_RE.sub('', _bar(0, 5, 4, stream=_Utf8Tty())), '▯▯▯▯')
        self.assertEqual(_ANSI_RE.sub('', _bar(5, 5, 4, stream=_Utf8Tty())), '▮▮▮▮')
        # Over-reporting never overflows the width.
        self.assertEqual(_ANSI_RE.sub('', _bar(99, 5, 4, stream=_Utf8Tty())), '▮▮▮▮')

    def test_ascii_fallback_is_plain_and_colorless(self):
        bar = _bar(1, 2, 10, stream=_Stream(tty=True))  # StringIO -> no UTF-8
        self.assertEqual(bar, '[#####.....]')

    def test_full_render_on_utf8_has_bar_and_color(self):
        # The color-TTY tier's composed row: a UTF-8 color stream yields a
        # drawn bar + color, and a full bar reads 100%. Rendered from the live
        # region's renderable on a standalone console so the assertion is
        # deterministic.
        with mock.patch.dict(os.environ, {'FORCE_COLOR': '1'}, clear=False):
            os.environ.pop('NO_COLOR', None)  # NO_COLOR short-circuits use_color first
            out = _Utf8Tty()
            p = Progress('embedding', 4, stream=out, min_interval=0.0)
            try:
                p.update(4)
                frame = _render_live_row(p._rich[0])
            finally:
                p.close()
        self.assertIn('\x1b[', frame)      # color applied on a capable stream
        self.assertIn('100%', _ANSI_RE.sub('', frame))


if __name__ == '__main__':
    unittest.main()
