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
        self.assertIn('+ embedding', text)

    def test_done_never_exceeds_total(self):
        out = _Stream(tty=True)
        with mock.patch.dict(os.environ, {'NO_COLOR': '1'}, clear=False):
            p = Progress('x', 3, stream=out, min_interval=0.0)
            p.update(99)
            p.close()
        text = out.getvalue()
        self.assertIn('100%', text)
        self.assertIn('+ x', text)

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
        self.assertEqual(text.count('\x1b[?25l'), 1)
        self.assertEqual(text.count('\x1b[?25h'), 1)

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
        self.assertIn('\r\x1b[K', text)
        self.assertIn('✓ classifying', clean)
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
        # The thread must be fully stopped after close().
        self.assertFalse(p._anim_thread.is_alive())

    def test_compose_live_line_is_deterministic_spin_label_bar_pct(self):
        # The animated frame is a pure function of (done/total, spinner glyph):
        # ``  <spin> label  ▕bar▏  62%`` — label stripped, no count, no rate.
        with mock.patch.dict(os.environ, {'FORCE_COLOR': '1'}, clear=False):
            os.environ.pop('NO_COLOR', None)
            out = _Utf8Tty()
            p = Progress('  classifying', 100, stream=out, min_interval=0.0)
            p._done = 62
            clean = _ANSI_RE.sub('', p._compose_live_line('⠹'))
        self.assertEqual(clean, '  ⠹ classifying  ▕██████████████▉░░░░░░░░░▏   62%')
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
    def test_block_glyphs_and_caps_on_utf8(self):
        plain = _ANSI_RE.sub('', _bar(1, 2, 10, stream=_Utf8Tty()))  # 50%
        self.assertTrue(plain.startswith('▕') and plain.endswith('▏'))
        self.assertIn('█', plain)
        self.assertIn('░', plain)
        self.assertEqual(len(plain), 12)  # 10 cells + 2 caps

    def test_eighth_cell_resolution(self):
        # ~5% of a single cell -> a partial leading block, not a full one.
        plain = _ANSI_RE.sub('', _bar(1, 20, 1, stream=_Utf8Tty()))
        self.assertNotIn('█', plain)
        self.assertTrue(any(g in plain for g in '▏▎▍▌▋▊▉'))

    def test_ascii_fallback_is_plain_and_colorless(self):
        bar = _bar(1, 2, 10, stream=_Stream(tty=True))  # StringIO -> no UTF-8
        self.assertEqual(bar, '[#####.....]')

    def test_full_render_on_utf8_has_blocks_and_color(self):
        # The color-TTY tier renders the live line from a background thread, so
        # the persistent frame is not deterministic from the main thread. Test
        # the pure frame composer directly instead: a UTF-8 color stream yields
        # block glyphs + color, and a full bar reads 100%.
        with mock.patch.dict(os.environ, {'FORCE_COLOR': '1'}, clear=False):
            os.environ.pop('NO_COLOR', None)  # NO_COLOR short-circuits use_color first
            out = _Utf8Tty()
            p = Progress('embedding', 4, stream=out, min_interval=0.0)
            p._done = 4
            frame = p._compose_live_line(_SPIN_UNICODE[0])
        self.assertIn('█', frame)          # block fill rendered
        self.assertIn('\x1b[', frame)      # color applied on a capable stream
        self.assertIn('100%', _ANSI_RE.sub('', frame))


if __name__ == '__main__':
    unittest.main()
