"""Progress renderer — TTY in-place updates vs non-TTY milestone lines."""
from __future__ import annotations

import io
import logging
import os
import time
import unittest
from contextlib import ExitStack, nullcontext
from types import SimpleNamespace
from unittest import mock

from daecore import term
from daecore.term import _ANSI_RE, Progress, _bar, _fmt_eta_coarse, live_region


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
                highlight=False, markup=False, emoji=False, _environ={})
    with c.capture() as cap:
        c.print(rp.get_renderable())
    return cap.get()


class NonTtyTests(unittest.TestCase):
    def test_captured_progress_prints_one_settled_row_with_its_count(self):
        out = _Stream(tty=False)
        with Progress('embedding', 1000, stream=out) as p:
            for i in range(1, 1001):
                p.update(i)
        text = out.getvalue()
        self.assertNotIn('\r', text)
        lines = [ln for ln in text.splitlines() if ln]
        # A log reads like the finished screen: no milestones, one row.
        self.assertEqual(len(lines), 1, lines)
        self.assertIn('embedding', lines[0])
        self.assertIn('1,000 / 1,000', lines[0])
        self.assertNotIn('%', lines[0])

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

    def test_plain_tty_prints_complete_snapshots_then_one_settled_row(self):
        # Without cursor control a wrapped row cannot be erased, so each 10%
        # step prints a complete snapshot and the result follows on its own row.
        out = _Stream(tty=True)
        with mock.patch.dict(os.environ, {'NO_COLOR': '1'}, clear=False), \
                mock.patch('daecore.term.progress.time.monotonic', return_value=100.0):
            with Progress('embedding', 4, stream=out, min_interval=0.0) as p:
                for i in range(1, 5):
                    p.update(i)
        self.assertEqual(out.getvalue().splitlines(), [
            '    embedding... - 0.0s elapsed  [######..................]  1 / 4 - 25%',
            '    embedding... - 0.0s elapsed  [############............]  2 / 4 - 50%',
            '    embedding... - 0.0s elapsed  [##################......]  3 / 4 - 75%',
            '    embedding... - 0.0s elapsed  [########################]  4 / 4 - 100%',
            '  embedding - 0.0s -- 4 / 4',  # B′: quiet settled row, no ok-glyph
        ])

    def test_done_never_exceeds_total(self):
        out = _Stream(tty=True)
        with mock.patch.dict(os.environ, {'NO_COLOR': '1'}, clear=False), \
                mock.patch('daecore.term.progress.time.monotonic', return_value=100.0):
            p = Progress('x', 3, stream=out, min_interval=0.0)
            p.update(99)
            p.close()
        self.assertEqual(out.getvalue().splitlines(), [
            '    x... - 0.0s elapsed  [########################]  3 / 3 - 100%',
            '  x - 0.0s -- 3 / 3',
        ])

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
        self.assertEqual(out.getvalue().count('1 / 100'), 1)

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

    def test_determinate_bar_does_not_repaint_a_spinner_while_progress_is_static(self):
        # A determinate surface moves only when durable work advances. Spinner
        # repaint belongs to indeterminate tasks and caused visible flicker on
        # long GPU batches.
        with mock.patch.dict(os.environ, {'FORCE_COLOR': '1'}, clear=False):
            os.environ.pop('NO_COLOR', None)
            out = _Utf8Tty()
            p = Progress('embedding', 1000, stream=out, min_interval=0.0)
            p.update(620)
            before = out.getvalue()
            time.sleep(0.35)
            during = out.getvalue()
            p.close()
        self.assertEqual(during, before)
        self.assertFalse({g for g in "⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏" if g in during})
        # The live region must be fully released after close().
        self.assertIsNone(p._rich)

    def test_keyboard_interrupt_settles_as_cancelled_not_failed(self):
        out = _Stream(tty=True)
        with mock.patch.dict(os.environ, {'NO_COLOR': '1'}, clear=False):
            with self.assertRaises(KeyboardInterrupt):
                with Progress('embedding', 4, stream=out, min_interval=0.0) as p:
                    p.update(2)
                    raise KeyboardInterrupt
        text = out.getvalue().lower()
        self.assertIn('cancelled', text)
        self.assertNotIn('failed', text)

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


class LiveLogBridgeTests(unittest.TestCase):
    """Stray log records must scroll above an active live region, never land
    raw on the animated row (raw writes leave a stale bar copy per repaint)."""

    def setUp(self):
        self._root = logging.getLogger()
        self._saved_handlers = self._root.handlers[:]
        self._root.handlers[:] = []  # simulate the CLI: nothing configured
        live_region._LIVE_STREAMS.clear()
        live_region._LIVE_RENDERERS.clear()
        live_region._detach_log_bridge()

    def tearDown(self):
        live_region._detach_log_bridge()
        live_region._LIVE_STREAMS.clear()
        live_region._LIVE_RENDERERS.clear()
        self._root.handlers[:] = self._saved_handlers

    def test_bridge_attaches_on_first_live_region_and_detaches_on_last(self):
        a, b = _Utf8Tty(), _Utf8Tty()
        self.assertTrue(live_region._acquire_live(a))
        self.assertIsNotNone(live_region._LOG_BRIDGE)
        self.assertIn(live_region._LOG_BRIDGE, self._root.handlers)
        self.assertTrue(live_region._acquire_live(b))
        live_region._release_live(a)
        self.assertIsNotNone(live_region._LOG_BRIDGE)  # b's region is still live
        live_region._release_live(b)
        self.assertIsNone(live_region._LOG_BRIDGE)
        self.assertEqual(self._root.handlers, [])

    def test_configured_logging_stack_keeps_ownership(self):
        sentinel = logging.NullHandler()
        self._root.addHandler(sentinel)
        stream = _Utf8Tty()
        try:
            live_region._acquire_live(stream)
            self.assertIsNone(live_region._LOG_BRIDGE)
        finally:
            live_region._release_live(stream)
            self._root.removeHandler(sentinel)

    def test_warning_prints_through_the_live_console_not_raw_stderr(self):
        captured = _Stream(tty=True)
        printed: list[str] = []

        class _FakeConsole:
            def print(self, message, **options):
                printed.append((message, options))

        with mock.patch('sys.stderr', captured):
            live_region._acquire_live(captured)
            live_region._LIVE_RENDERERS[id(captured)] = SimpleNamespace(console=_FakeConsole())
            try:
                logging.getLogger('daecore.parsers.auto').warning(
                    'shape-detection ABSTAIN for %s', 'x.md')
            finally:
                live_region._release_live(captured)
        self.assertEqual(printed, [('shape-detection ABSTAIN for x.md', {'markup': False, 'highlight': False})])
        self.assertEqual(captured.getvalue(), '')  # nothing hit the raw stream

    def test_fallback_matches_lastresort_when_no_console_is_live(self):
        captured = _Stream(tty=True)
        with mock.patch('sys.stderr', captured):
            live_region._acquire_live(captured)  # live slot held, console unavailable
            try:
                logging.getLogger('daecore.parsers.auto').warning('plain warning')
            finally:
                live_region._release_live(captured)
        self.assertEqual(captured.getvalue(), 'plain warning\n')

    def test_info_records_stay_dropped_like_lastresort(self):
        captured = _Stream(tty=True)
        lg = logging.getLogger('daecore.tests.bridge_info')
        lg.setLevel(logging.INFO)
        try:
            with mock.patch('sys.stderr', captured):
                live_region._acquire_live(captured)
                try:
                    lg.info('below the warning gate')
                finally:
                    live_region._release_live(captured)
        finally:
            lg.setLevel(logging.NOTSET)
        self.assertEqual(captured.getvalue(), '')

    def test_warning_during_live_bar_routes_through_the_bar_console(self):
        with mock.patch.dict(os.environ, {'FORCE_COLOR': '1'}, clear=False):
            os.environ.pop('NO_COLOR', None)
            out = _Utf8Tty()
            with mock.patch('sys.stderr', out):
                p = Progress('embedding', 100, stream=out, min_interval=0.0)
                try:
                    p.update(20)
                    self.assertIsNotNone(p._rich)
                    # The mechanism guarantee: the registered console IS the
                    # one hosting the live bar, so Rich scrolls the message
                    # above the row instead of a raw write landing on it.
                    self.assertIs(
                        live_region._LIVE_RENDERERS.get(id(out)), p._rich[0])
                    logging.getLogger('daecore.parsers.auto').warning(
                        'shape-detection ABSTAIN for r.md')
                finally:
                    p.close()
        self.assertIn('shape-detection ABSTAIN for r.md', out.getvalue())
        self.assertIsNone(live_region._LOG_BRIDGE)  # released with the region

    def test_update_child_bar_keeps_parser_warnings_out_of_the_live_row(self):
        out = _Utf8Tty()
        with mock.patch.dict(os.environ, {'FORCE_COLOR': '1'}, clear=False):
            os.environ.pop('NO_COLOR', None)
            with mock.patch('sys.stderr', out), term.ChildFlow(stream=out):
                with Progress('Preparing source files', 10, stream=out) as progress:
                    progress.update(1)
                    self.assertIsNotNone(progress._rich)
                    for _ in range(3):
                        self._tagged()
                    progress.update(2)
        self.assertNotIn('shape-detection ABSTAIN for x.md', out.getvalue())
        self.assertEqual(out.getvalue().count('shape-detection non-confident files: 3'), 1)

    def test_diagnostics_stay_above_every_progress_owner(self):
        from tests.term.shape import terminal_screen

        for owner in ('standalone', 'lifecycle', 'child'):
            with self.subTest(owner=owner), mock.patch.dict(
                os.environ, {'FORCE_COLOR': '1', 'NO_COLOR': ''},
            ):
                out = _Utf8Tty()
                with mock.patch('sys.stderr', out):
                    flow = (term.ChildFlow(stream=out) if owner == 'child' else
                            term.lifecycle('refresh', stream=out) if owner == 'lifecycle' else
                            nullcontext())
                    with flow, Progress('Preparing source files', 10, stream=out) as progress:
                        progress.update(1)
                        term.emit_line('important diagnostic', stream=out)
                        term.cancelled('saved state retained', stream=out)
                        term.crash_frame(ValueError('diagnostic failure'), log_pointer='diagnostic.log', stream=out)
                        progress.update(2)
                        visible = terminal_screen(out.getvalue())
                        self.assertEqual([line for line in visible if 'important diagnostic' in line],
                                         ['important diagnostic'])
                        text = '\n'.join(visible)
                        for message in ('Cancelled', 'saved state retained', 'diagnostic failure', 'log: diagnostic.log', 're-run with --debug'):
                            self.assertEqual(text.count(message), 1, text)

    def test_nested_indicators_do_not_write_through_the_outer_row(self):
        from tests.term.shape import terminal_screen

        for kind in ('task', 'bar'):
            with self.subTest(kind=kind), mock.patch.dict(
                os.environ, {'FORCE_COLOR': '1', 'NO_COLOR': ''},
            ):
                out = _Utf8Tty()
                with mock.patch('sys.stderr', out), Progress('outer work', 10, stream=out) as outer:
                    outer.update(1)
                    with ExitStack() as nested:
                        if kind == 'task':
                            nested.enter_context(term.task('nested work', stream=out))
                        else:
                            bar = nested.enter_context(Progress('nested work', 10, stream=out))
                            bar.update(1)
                            bar.set_note('detail')
                    # A nested indicator that cannot own the row renders its
                    # settled row above the outer one, never through it.
                    lines = [line for line in terminal_screen(out.getvalue()) if 'nested work' in line]
                    self.assertTrue(lines)
                    self.assertTrue(all('outer work' not in line for line in lines), lines)

    def test_inherited_output_can_pause_a_borrowed_bar(self):
        from tests.term.shape import terminal_screen

        out = _Utf8Tty()
        with mock.patch.dict(os.environ, {'FORCE_COLOR': '1', 'NO_COLOR': ''}), mock.patch('sys.stderr', out):
            with term.ChildFlow(stream=out), Progress('Preparing source files', 10, stream=out) as progress:
                progress.update(1)
                with term.suspend_live_output(stream=out):
                    out.write('subprocess diagnostic\n')
                progress.update(2)
                visible = terminal_screen(out.getvalue())
                self.assertEqual([line for line in visible if 'subprocess diagnostic' in line],
                                 ['subprocess diagnostic'])

    def test_nested_output_pause_and_confirmation_keep_the_bar_clear(self):
        from tests.term.shape import terminal_screen

        out = _Utf8Tty()
        with mock.patch.dict(os.environ, {'FORCE_COLOR': '1', 'NO_COLOR': ''}), mock.patch('sys.stderr', out):
            with Progress('outer work', 10, stream=out) as progress:
                progress.update(1)
                with term.suspend_live_output(stream=out):
                    with term.suspend_live_output(stream=out):
                        out.write('first child\n')
                    self.assertFalse(progress._rich[0].live.is_started)
                    out.write('second child\n')

                def answer():
                    out.write('yes\n')
                    return 'yes'

                self.assertTrue(term.confirm('Proceed?', stream=out, input_fn=answer))
                progress.update(2)
                lines = terminal_screen(out.getvalue())
                self.assertIn('first child', lines)
                self.assertIn('second child', lines)
                self.assertIn('Proceed? [y/N] yes', lines)

    def test_repaint_failure_does_not_replace_a_child_failure(self):
        out = _Utf8Tty()
        with mock.patch.dict(os.environ, {'FORCE_COLOR': '1', 'NO_COLOR': ''}), mock.patch('sys.stderr', out):
            with Progress('outer work', 10, stream=out) as progress:
                progress.update(1)
                with mock.patch.object(progress._rich[0], 'start', side_effect=RuntimeError('repaint failed')):
                    with self.assertRaisesRegex(ValueError, 'child failed'):
                        with term.suspend_live_output(stream=out):
                            raise ValueError('child failed')
        self.assertIsNone(live_region._LOG_BRIDGE)
        self.assertNotIn(id(out), live_region._LIVE_RENDERERS)

    def test_terminal_aliases_share_output_but_pipes_keep_their_diagnostics(self):
        from tests.term.shape import terminal_screen

        for tty in (True, False):
            with self.subTest(stderr_tty=tty), mock.patch.dict(
                os.environ, {'FORCE_COLOR': '1', 'NO_COLOR': ''},
            ):
                out, errors = _Utf8Tty(), _Stream(tty=tty)
                with mock.patch('sys.stdout', out), mock.patch('sys.stderr', errors):
                    with Progress('outer work', 10, stream=out) as progress:
                        progress.update(1)
                        term.emit_line('diagnostic', stream=errors)
                        self._tagged()
                        if tty:
                            self.assertFalse(live_region._acquire_live(errors))
                            self.assertIn('diagnostic', terminal_screen(out.getvalue()))
                        else:
                            self.assertEqual(errors.getvalue(), 'diagnostic\nshape-detection ABSTAIN for x.md\n')
                if tty:
                    self.assertIn('shape-detection non-confident files: 1', errors.getvalue())
                    self.assertNotIn('shape-detection ABSTAIN for x.md', out.getvalue())

    def _tagged(self, logger_name='daecore.parsers.auto'):
        """Emit one aggregation-tagged warning (the per-file mirror shape)."""
        logging.getLogger(logger_name).warning(
            'shape-detection ABSTAIN for x.md', extra={
                'live_aggregate': 'shape-detection non-confident files',
                'live_aggregate_hint': 'per-file detail via `daecore doctor`',
            })

    def test_tagged_records_collapse_to_one_summary_on_release(self):
        # A large corpus emits one warning per non-confident file; under a
        # live region those must NOT flood the transcript — they collapse to
        # a single count line when the last region releases.
        captured = _Stream(tty=True)
        printed: list[str] = []

        class _FakeConsole:
            def print(self, message, **options):
                printed.append((message, options))

        with mock.patch('sys.stderr', captured):
            live_region._acquire_live(captured)
            live_region._LIVE_RENDERERS[id(captured)] = SimpleNamespace(console=_FakeConsole())
            try:
                for _ in range(3):
                    self._tagged()
            finally:
                live_region._release_live(captured)
        self.assertEqual(printed, [])  # no per-file line rode the console
        self.assertEqual(
            captured.getvalue(),
            'shape-detection non-confident files: 3 '
            '-- per-file detail via `daecore doctor`\n',
        )

    def test_untagged_records_still_print_immediately(self):
        # Aggregation is opt-in per record: an unexpected warning must never
        # be folded into a count.
        captured = _Stream(tty=True)
        printed: list[str] = []

        class _FakeConsole:
            def print(self, message, **options):
                printed.append((message, options))

        with mock.patch('sys.stderr', captured):
            live_region._acquire_live(captured)
            live_region._LIVE_RENDERERS[id(captured)] = SimpleNamespace(console=_FakeConsole())
            try:
                self._tagged()
                logging.getLogger('daecore.other').warning('plain warning')
            finally:
                live_region._release_live(captured)
        self.assertEqual(printed, [('plain warning', {'markup': False, 'highlight': False})])
        self.assertIn('shape-detection non-confident files: 1', captured.getvalue())

    def test_summary_counts_reset_between_live_windows(self):
        captured = _Stream(tty=True)
        with mock.patch('sys.stderr', captured):
            live_region._acquire_live(captured)
            self._tagged()
            self._tagged()
            live_region._release_live(captured)
            live_region._acquire_live(captured)
            self._tagged()
            live_region._release_live(captured)
        text = captured.getvalue()
        self.assertIn('shape-detection non-confident files: 2', text)
        self.assertIn('shape-detection non-confident files: 1', text)
        self.assertNotIn(': 3', text)

    def test_tagged_records_without_a_live_region_keep_per_file_lines(self):
        # No live region -> no bridge -> lastResort semantics: CI/non-TTY
        # transcripts keep the full per-file detail verbatim.
        captured = _Stream(tty=True)
        with mock.patch('sys.stderr', captured):
            self._tagged()
        self.assertEqual(captured.getvalue(), 'shape-detection ABSTAIN for x.md\n')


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

    def test_eta_waits_for_stable_samples_and_counts_down_once_shown(self):
        now = [0.0]
        out = _Stream(tty=True)
        with mock.patch.dict(os.environ, {'NO_COLOR': '1'}, clear=False), \
                mock.patch('daecore.term.progress.time.monotonic',
                           side_effect=lambda: now[0]):
            p = Progress(
                'embedding', 1000, stream=out, min_interval=0.0,
                eta_min_elapsed=5.0, eta_min_updates=2,
            )
            now[0] = 1.0
            p.update(100)
            self.assertIsNone(p._eta_seconds)
            now[0] = 6.0
            p.update(200)
            # The first two lifetime projections disagree sharply, so showing
            # either one would be false precision.
            self.assertIsNone(p._eta_seconds)
            now[0] = 11.0
            p.update(300)
            first = p._eta_seconds
            self.assertIsNotNone(first)
            now[0] = 16.0
            p.update(400)
            self.assertLess(p._eta_seconds, first)
            p.close()

    def test_eta_hides_when_a_slowdown_invalidates_the_locked_finish(self):
        now = [0.0]
        out = _Stream(tty=True)
        with mock.patch.dict(os.environ, {'NO_COLOR': '1'}, clear=False), \
                mock.patch('daecore.term.progress.time.monotonic',
                           side_effect=lambda: now[0]):
            p = Progress(
                'embedding', 1000, stream=out, min_interval=0.0,
                eta_min_elapsed=1.0, eta_min_updates=2,
            )
            for elapsed, done in ((5.0, 100), (10.0, 200), (15.0, 300)):
                now[0] = elapsed
                p.update(done)
            self.assertIsNotNone(p._eta_seconds)

            # A severe sustained slowdown would require moving the displayed
            # finish later. Hiding the stale ETA is more honest than raising it
            # or continuing to count down toward a finish that is no longer
            # credible.
            now[0] = 45.0
            p.update(310)
            self.assertIsNone(p._eta_seconds)
            p.close()

    def test_eta_follows_a_speedup_down_instead_of_holding_a_stale_finish(self):
        # A run that accelerates mid-flight (vector reuse kicking in, models
        # warmed) must not keep counting down toward the early conservative
        # lock — that is how a bar reads "~20 min" at the moment the work
        # actually completes.
        now = [0.0]
        out = _Stream(tty=True)
        with mock.patch.dict(os.environ, {'NO_COLOR': '1'}, clear=False), \
                mock.patch('daecore.term.progress.time.monotonic',
                           side_effect=lambda: now[0]):
            p = Progress(
                'embedding', 1000, stream=out, min_interval=0.0,
                eta_min_elapsed=1.0, eta_min_updates=2,
            )
            # Slow, consistent start locks a distant finish (~50s total).
            for elapsed, done in ((5.0, 100), (10.0, 200), (15.0, 300)):
                now[0] = elapsed
                p.update(done)
            locked = p._eta_seconds
            self.assertIsNotNone(locked)

            # A dramatic speedup: most of the remaining work lands at 16s.
            now[0] = 16.0
            p.update(980)
            self.assertIsNotNone(p._eta_seconds)
            self.assertLess(p._eta_seconds, locked)
            self.assertLess(p._eta_seconds, 5.0)
            p.close()

    def test_eta_returns_after_an_overrun_instead_of_vanishing_for_the_run(self):
        # The locked finish only ever ratchets DOWN while elapsed only grows,
        # so an overrun used to extinguish the ETA permanently: the bar ran to
        # 100% with no estimate at all. An overrun now retires the spent lock
        # and re-measures instead.
        now = [0.0]
        out = _Stream(tty=True)
        with mock.patch.dict(os.environ, {'NO_COLOR': '1'}, clear=False), \
                mock.patch('daecore.term.progress.time.monotonic',
                           side_effect=lambda: now[0]):
            p = Progress(
                'embedding', 1000, stream=out, min_interval=0.0,
                eta_min_elapsed=1.0, eta_min_updates=2,
            )
            for elapsed, done in ((5.0, 100), (10.0, 200), (15.0, 300)):
                now[0] = elapsed
                p.update(done)
            self.assertIsNotNone(p._eta_seconds)  # ~50s finish locked

            # A hard slowdown first hides the promise, then outlives it.
            for elapsed, done in ((30.0, 330), (60.0, 360)):
                now[0] = elapsed
                p.update(done)
            self.assertIsNone(p._eta_seconds)
            self.assertEqual(p._eta_epochs, 1)  # spent lock retired, not frozen

            # Steady work at the new rate earns a fresh promise.
            for elapsed, done in ((90.0, 390), (120.0, 420), (150.0, 450)):
                now[0] = elapsed
                p.update(done)
            self.assertIsNotNone(p._eta_seconds)
            p.close()

    def test_a_new_promise_waits_for_the_settling_window_after_a_rebaseline(self):
        # The bound on re-lock churn: under sustained collapse every new lock
        # is also overrun, so the settling window is what keeps the ETA from
        # strobing on and off.
        now = [0.0]
        out = _Stream(tty=True)
        with mock.patch.dict(os.environ, {'NO_COLOR': '1'}, clear=False), \
                mock.patch('daecore.term.progress.time.monotonic',
                           side_effect=lambda: now[0]):
            p = Progress(
                'embedding', 1000, stream=out, min_interval=0.0,
                eta_min_elapsed=20.0, eta_min_updates=1,
            )
            for elapsed, done in ((20.0, 100), (40.0, 200)):
                now[0] = elapsed
                p.update(done)
            self.assertIsNotNone(p._eta_seconds)

            now[0] = 210.0  # outlives the ~200s finish
            p.update(210)
            self.assertEqual(p._eta_epochs, 1)

            # Inside the new epoch's settling window: still silent, however
            # many updates arrive.
            for elapsed, done in ((215.0, 250), (220.0, 290), (225.0, 330)):
                now[0] = elapsed
                p.update(done)
                self.assertIsNone(p._eta_seconds)

            now[0] = 235.0  # 25s of epoch elapsed — past the 20s window
            p.update(410)
            self.assertIsNotNone(p._eta_seconds)
            p.close()

    def test_rebaseline_measures_the_new_regime_not_the_lifetime_average(self):
        # The explicit boundary call (classify -> embed on one shared bar).
        now = [0.0]
        out = _Stream(tty=True)
        with mock.patch.dict(os.environ, {'NO_COLOR': '1'}, clear=False), \
                mock.patch('daecore.term.progress.time.monotonic',
                           side_effect=lambda: now[0]):
            p = Progress(
                'ingesting sources', 1000, stream=out, min_interval=0.0,
                eta_min_elapsed=1.0, eta_min_updates=2,
            )
            # Segment one is fast: 500 units in 10s.
            for elapsed, done in ((2.0, 100), (4.0, 200), (10.0, 500)):
                now[0] = elapsed
                p.update(done)
            p.rebaseline_eta()
            self.assertIsNone(p._eta_seconds)

            # Segment two runs an order of magnitude slower: 5 units/s.
            for elapsed, done in ((16.0, 530), (22.0, 560), (28.0, 590)):
                now[0] = elapsed
                p.update(done)
            # 410 units left at 5/s is ~82s. The lifetime average would have
            # promised ~19s and expired long before the work finished.
            self.assertIsNotNone(p._eta_seconds)
            self.assertGreater(p._eta_seconds, 60.0)
            p.close()

    def test_eta_can_be_disabled_for_non_uniform_work_units(self):
        now = [0.0]
        out = _Stream(tty=True)
        with mock.patch.dict(os.environ, {'NO_COLOR': '1'}, clear=False), \
                mock.patch('daecore.term.progress.time.monotonic',
                           side_effect=lambda: now[0]):
            p = Progress(
                'preparing source files', 100, stream=out, min_interval=0.0,
                eta_min_elapsed=0.0, eta_min_updates=1, show_eta=False,
            )
            for elapsed, done in ((10.0, 10), (20.0, 20), (30.0, 30)):
                now[0] = elapsed
                p.update(done)
            self.assertIsNone(p._eta_seconds)
            self.assertNotIn('~', out.getvalue())
            p.close()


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
