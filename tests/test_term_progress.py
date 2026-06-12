"""Progress renderer — TTY in-place updates vs non-TTY milestone lines."""
from __future__ import annotations

import io
import unittest

from daecore.term import Progress


class _Stream(io.StringIO):
    def __init__(self, tty: bool) -> None:
        super().__init__()
        self._tty = tty

    def isatty(self) -> bool:
        return self._tty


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
        self.assertIn('[########################] 100% (4/4)', text)
        self.assertTrue(text.endswith('\n'))
        self.assertIn('embedding: 4/4 in', text)

    def test_done_never_exceeds_total(self):
        out = _Stream(tty=True)
        p = Progress('x', 3, stream=out, min_interval=0.0)
        p.update(99)
        p.close()
        self.assertIn('(3/3)', out.getvalue())

    def test_update_after_close_is_ignored(self):
        out = _Stream(tty=True)
        p = Progress('x', 3, stream=out, min_interval=0.0)
        p.close()
        before = out.getvalue()
        p.update(2)
        self.assertEqual(out.getvalue(), before)


if __name__ == '__main__':
    unittest.main()
