"""S2 design-system additions: error-class primitives, prompt suite, brand
banner, block-scoped steps, the live-region guard, and the lazy-Rich pin.

Shape-asserted through ``shape()``/``assert_clean()`` — structure, not bytes.
"""
from __future__ import annotations

import io
import os
import subprocess
import sys
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / 'src'
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from daecore import term  # noqa: E402

from .shape import assert_clean, shape  # noqa: E402
from .streams import ColorTTY, Plain  # noqa: E402


class ErrorPrimitiveTests(unittest.TestCase):
    """§ 4.1 error classes render one status line + one dim next-action hint."""

    def test_precondition_names_the_prerequisite_verb(self):
        s = Plain()
        term.precondition('no rollback marker', 'update', stream=s)
        lines = shape(s.getvalue())
        self.assertEqual(lines[0], 'FAIL no rollback marker')
        self.assertIn("run 'daecore update' first", lines[1])
        assert_clean(s.getvalue(), tier='piped')

    def test_degraded_names_the_fix_command(self):
        s = Plain()
        term.degraded('index schema drift detected', stream=s)
        lines = shape(s.getvalue())
        self.assertEqual(lines[0], 'WARN index schema drift detected')
        self.assertIn("run 'daecore reconcile'", lines[1])
        assert_clean(s.getvalue(), tier='piped')

    def test_aborted_renders_dash_line_with_optional_note(self):
        s = Plain()
        term.aborted('partial index kept; re-run refresh', stream=s)
        joined = ' '.join(shape(s.getvalue()))
        self.assertIn('aborted', joined)
        self.assertIn('partial index kept', joined)
        bare = Plain()
        term.aborted(stream=bare)
        self.assertIn('aborted', ' '.join(shape(bare.getvalue())))

    def test_crash_frame_has_type_message_pointer_and_debug_hint(self):
        s = Plain()
        term.crash_frame(ValueError('boom'), log_pointer='~/.daecore/cli-crash.log', stream=s)
        text = s.getvalue()
        self.assertIn('ValueError', text)
        self.assertIn('boom', text)
        self.assertIn('cli-crash.log', text)
        self.assertIn('--debug', text)
        self.assertNotIn('Traceback', text)  # the frame is not a traceback
        assert_clean(text, tier='piped')

    def test_crash_frame_colors_only_on_capable_stream(self):
        with mock.patch.dict(os.environ, {'FORCE_COLOR': '1', 'NO_COLOR': ''}, clear=False):
            s = ColorTTY()
            term.crash_frame(RuntimeError('x'), stream=s)
        self.assertIn('\x1b[31', s.getvalue())  # red on the styled tier only


class PromptSuiteTests(unittest.TestCase):
    def test_typed_confirm_accepts_exact_phrase_only(self):
        s = Plain()
        ok = term.typed_confirm('purge the store?', 'delete my data',
                                stream=s, input_fn=lambda: 'delete my data')
        self.assertTrue(ok)
        self.assertIn('delete my data', s.getvalue())
        no = term.typed_confirm('purge the store?', 'delete my data',
                                stream=Plain(), input_fn=lambda: 'yes')
        self.assertFalse(no)

    def test_typed_confirm_refuses_non_interactive(self):
        class _NoTTY:
            def isatty(self):
                return False
        with mock.patch.object(sys, 'stdin', _NoTTY()):
            with self.assertRaises(RuntimeError):
                term.typed_confirm('sure?', 'yes really', stream=Plain())

    def test_ask_returns_default_on_empty_input(self):
        s = Plain()
        got = term.ask('workspace name?', default='daecore', stream=s, input_fn=lambda: '')
        self.assertEqual(got, 'daecore')
        self.assertIn('[daecore]', s.getvalue())

    def test_ask_non_interactive_takes_default_silently(self):
        class _NoTTY:
            def isatty(self):
                return False
        with mock.patch.object(sys, 'stdin', _NoTTY()):
            self.assertEqual(term.ask('name?', default='d', stream=Plain()), 'd')
            with self.assertRaises(RuntimeError):
                term.ask('name?', stream=Plain())

    def test_choose_by_number_and_by_value(self):
        opts = [('claude', 'Claude Code'), ('codex', 'Codex CLI')]
        got = term.choose('host?', opts, stream=Plain(), input_fn=lambda: '2')
        self.assertEqual(got, 'codex')
        got = term.choose('host?', opts, stream=Plain(), input_fn=lambda: 'claude')
        self.assertEqual(got, 'claude')

    def test_choose_reprompts_on_invalid_then_accepts(self):
        answers = iter(['nope', '99', '1'])
        s = Plain()
        got = term.choose('host?', ['claude', 'codex'], stream=s,
                          input_fn=lambda: next(answers))
        self.assertEqual(got, 'claude')
        # Two invalid attempts rendered two FAIL lines, then flow continued.
        self.assertEqual(s.getvalue().count('not a valid choice'), 2)
        assert_clean(s.getvalue(), tier='piped')

    def test_choose_empty_input_takes_default_and_non_interactive_default(self):
        got = term.choose('host?', ['claude', 'codex'], default='codex',
                          stream=Plain(), input_fn=lambda: '')
        self.assertEqual(got, 'codex')

        class _NoTTY:
            def isatty(self):
                return False
        with mock.patch.object(sys, 'stdin', _NoTTY()):
            got = term.choose('host?', ['claude', 'codex'], default='claude', stream=Plain())
            self.assertEqual(got, 'claude')
            with self.assertRaises(RuntimeError):
                term.choose('host?', ['claude', 'codex'], stream=Plain())

    def test_choose_validates_options_and_default(self):
        with self.assertRaises(ValueError):
            term.choose('x?', [], stream=Plain(), input_fn=lambda: '1')
        with self.assertRaises(ValueError):
            term.choose('x?', ['a'], default='zzz', stream=Plain(), input_fn=lambda: '1')


class BrandBannerTests(unittest.TestCase):
    def test_silent_on_captured_stream(self):
        s = Plain()
        term.brand_banner(stream=s)
        self.assertEqual(s.getvalue(), '')  # chrome never reaches pipes (C1)

    def test_tty_renders_wordmark_version_and_tagline(self):
        with mock.patch.dict(os.environ, {'FORCE_COLOR': '1', 'NO_COLOR': ''}, clear=False):
            s = ColorTTY()
            term.brand_banner(version='9.9.9', stream=s)
        text = s.getvalue()
        self.assertIn('D A E C ○ R E', text)   # tracked wordmark, ring-O
        self.assertIn('⣿', text)               # the memory-dots ramp
        self.assertIn('v9.9.9', text)
        self.assertIn('agent context layer', text)

    def test_monogram_weight_renders_the_exact_dc_mark(self):
        from daecore.term._brand import _MONOGRAM
        with mock.patch.dict(os.environ, {'FORCE_COLOR': '1', 'NO_COLOR': ''}, clear=False):
            s = ColorTTY()
            term.brand_banner(version='9.9.9', monogram=True, stream=s)
        text = s.getvalue()
        for row in _MONOGRAM:
            self.assertIn(row, text)       # pixel-exact rows, unaltered
        self.assertIn('D A E C ○ R E', text)

    def test_monogram_falls_back_to_ramp_off_utf8(self):
        class _AsciiTTY(io.StringIO):
            encoding = 'cp1252'

            def isatty(self):
                return True
        with mock.patch.dict(os.environ, {'NO_COLOR': '1'}, clear=False):
            s = _AsciiTTY()
            term.brand_banner(version='1.0.0', monogram=True, stream=s)
        text = s.getvalue()
        self.assertIn('.:+##', text)       # ramp fallback
        self.assertIn('D A E C O R E', text)
        self.assertNotIn('⣿', text)

    def test_never_raises_on_broken_stream(self):
        class _Broken:
            def isatty(self):
                raise OSError('gone')
        term.brand_banner(stream=_Broken())  # must not raise


class StepBlockTests(unittest.TestCase):
    def test_block_scoped_alignment_uses_longest_registered_label(self):
        s = Plain()
        with term.step_block('stop daemon', 'a much longer stage label', stream=s) as block:
            block.step('ok', 'stop daemon', detail='pid 4242')
            block.step('ok', 'a much longer stage label', detail='done')
        lines = s.getvalue().splitlines()
        # Both details start at the same column: labels padded to the block max.
        col0 = lines[0].index('pid 4242')
        col1 = lines[1].index('done')
        self.assertEqual(col0, col1)

    def test_unregistered_label_widens_forward(self):
        s = Plain()
        with term.step_block(stream=s, floor=4) as block:
            block.step('ok', 'ab', detail='x')
            block.step('ok', 'a-longer-late-label', detail='y')
        self.assertIn('a-longer-late-label', s.getvalue())


class LiveRegionGuardTests(unittest.TestCase):
    """R7: one live region per stream — a second downgrades, never raises."""

    def test_second_region_on_same_stream_downgrades(self):
        with mock.patch.dict(os.environ, {'FORCE_COLOR': '1', 'NO_COLOR': ''}, clear=False):
            s = ColorTTY()
            outer = term.Progress('outer', 10, stream=s)
            try:
                outer.update(1)
                self.assertIsNotNone(outer._rich)
                with term.task('inner', stream=s) as inner:
                    self.assertIsNone(inner._rich)  # downgraded to announce
                inner_p = term.Progress('inner-bar', 10, stream=s)
                inner_p.update(1)
                self.assertIsNone(inner_p._rich)    # downgraded to static tier
                inner_p.close()
            finally:
                outer.close()
        # After release, a new region may animate again.
        with mock.patch.dict(os.environ, {'FORCE_COLOR': '1', 'NO_COLOR': ''}, clear=False):
            p2 = term.Progress('again', 10, stream=s)
            p2.update(1)
            self.assertIsNotNone(p2._rich)
            p2.close()


class LazyRichTests(unittest.TestCase):
    """R6: the plain tier must never pay the Rich import tax (C5)."""

    def test_plain_tier_never_imports_rich(self):
        code = (
            'import io, sys\n'
            'from daecore import term\n'
            's = io.StringIO()\n'
            "term.header('t', stream=s)\n"
            "term.step('ok', 'x', detail='y', stream=s)\n"
            "term.panel('p', [('k', 'v')], stream=s)\n"
            "with term.task('w', stream=s):\n"
            '    pass\n'
            "p = term.Progress('b', 3, stream=s)\n"
            'p.update(1)\n'
            'p.close()\n'
            "assert 'rich' not in sys.modules, 'rich imported on the plain tier'\n"
        )
        env = dict(os.environ, PYTHONPATH=str(SRC), NO_COLOR='1')
        proc = subprocess.run([sys.executable, '-c', code], env=env,
                              capture_output=True, text=True)
        self.assertEqual(proc.returncode, 0, proc.stderr)


if __name__ == '__main__':  # pragma: no cover
    unittest.main()
