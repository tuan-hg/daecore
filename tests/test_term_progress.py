"""Progress renderer — TTY in-place updates vs non-TTY milestone lines."""
from __future__ import annotations

import io
import os
import unittest
from unittest import mock

from daecore.term import _ANSI_RE, Progress, _bar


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
    def test_inplace_updates_use_carriage_return_and_final_newline(self):
        out = _Stream(tty=True)
        with Progress('embedding', 4, stream=out, min_interval=0.0) as p:
            for i in range(1, 5):
                p.update(i)
        text = out.getvalue()
        self.assertIn('\r', text)
        # New live format: ASCII bar (StringIO has no UTF-8 encoding) + percent
        # + bare count, space-separated. Non-UTF8 stream stays color-free.
        self.assertIn('[########################]', text)
        self.assertIn('100%', text)
        self.assertIn('4/4', text)
        self.assertNotIn('\x1b[', text)  # no escape codes leak to a plain stream
        self.assertTrue(text.endswith('\n'))
        self.assertIn('embedding: 4/4 in', text)

    def test_done_never_exceeds_total(self):
        out = _Stream(tty=True)
        p = Progress('x', 3, stream=out, min_interval=0.0)
        p.update(99)
        p.close()
        self.assertIn('3/3', out.getvalue())

    def test_update_after_close_is_ignored(self):
        out = _Stream(tty=True)
        p = Progress('x', 3, stream=out, min_interval=0.0)
        p.close()
        before = out.getvalue()
        p.update(2)
        self.assertEqual(out.getvalue(), before)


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
        with mock.patch.dict(os.environ, {'FORCE_COLOR': '1'}, clear=False):
            os.environ.pop('NO_COLOR', None)  # NO_COLOR short-circuits use_color first
            out = _Utf8Tty()
            with Progress('embedding', 4, stream=out, min_interval=0.0) as p:
                for i in range(1, 5):
                    p.update(i)
            text = out.getvalue()
        self.assertIn('█', text)          # block fill rendered
        self.assertIn('\x1b[', text)      # color applied on a capable stream
        self.assertIn('100%', text)


if __name__ == '__main__':
    unittest.main()
