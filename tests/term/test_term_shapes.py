"""Design-system additions: error-class primitives, prompt suite, brand
banner, block-scoped steps, the live-region guard, and the lazy-Rich pin.

Shape-asserted through ``shape()``/``assert_clean()`` — structure, not bytes.
"""
from __future__ import annotations

import inspect
import io
import os
import re
import subprocess
import sys
import time
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / 'src'
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from daecore import term  # noqa: E402
from daecore.term import progress as term_progress  # noqa: E402

from .shape import assert_clean, closing_verdicts, shape, strip_ansi, terminal_screen  # noqa: E402
from .streams import ColorTTY, Plain, PlainTTY  # noqa: E402


class ErrorPrimitiveTests(unittest.TestCase):
    """Error classes render one status line + one dim next-action hint."""

    def test_precondition_names_the_prerequisite_verb(self):
        s = Plain()
        term.precondition('no rollback marker', 'update', stream=s)
        lines = shape(s.getvalue())
        self.assertEqual(lines[0], 'FAIL no rollback marker')
        self.assertIn('fix: daecore update', lines[1])
        assert_clean(s.getvalue(), tier='piped')

    def test_degraded_names_the_fix_command(self):
        s = Plain()
        term.degraded('index schema drift detected', stream=s)
        lines = shape(s.getvalue())
        self.assertEqual(lines[0], 'WARN index schema drift detected')
        self.assertIn('fix: daecore refresh --all', lines[1])
        assert_clean(s.getvalue(), tier='piped')

    def test_cancelled_is_one_result_line_with_what_survived_beside_it(self):
        s = Plain()
        term.cancelled('partial index kept; re-run refresh', stream=s)
        # Captured ASCII output: the dash mark, the word and the note.
        self.assertEqual(s.getvalue(), '\n- Cancelled -- partial index kept; re-run refresh\n')
        bare = Plain()
        with term.command_timing():
            term.cancelled(stream=bare)
        self.assertRegex(bare.getvalue(), r'^\n- Cancelled - \d+\.\ds\n$')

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

    def test_choose_lists_single_letters_without_numbers(self):
        s = Plain()
        got = term.choose('Move it?', [('y', 'Yes'), ('s', 'No, keep both'), ('n', 'Cancel')], default='n',
                          stream=s, input_fn=lambda: 's')
        self.assertEqual(got, 's')
        self.assertEqual(s.getvalue().splitlines(), [
            'Move it?', '  y  Yes', '  s  No, keep both', '  n  Cancel', 'Choose [y/s/N]: '])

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


class BrandPanelTests(unittest.TestCase):
    ROWS = [('Service', 'Online')]

    def _tty_lines(self, release='v9.9.9') -> list[str]:
        with mock.patch.dict(os.environ, {'FORCE_COLOR': '1', 'NO_COLOR': ''}, clear=False):
            s = ColorTTY()
            self.assertTrue(term.brand_panel(release, self.ROWS, stream=s))
        return [line.rstrip() for line in strip_ansi(s.getvalue()).splitlines() if line.strip()]

    def test_captured_stream_receives_the_version_and_rows_alone(self):
        s = Plain()
        self.assertFalse(term.brand_panel('v9.9.9', self.ROWS, stream=s))
        self.assertEqual(s.getvalue(), '\n  v9.9.9\n\n  Service  Online\n')  # the logo never reaches pipes

    def test_the_name_and_version_stand_level_with_the_centre_of_the_logo(self):
        lines = self._tty_lines()
        at = next(index for index, line in enumerate(lines) if 'Daecore' in line)
        logo, below = lines[:2 * at + 1], lines[2 * at + 1:]
        self.assertTrue(all(row[2:].split('   ')[0] and set(row[2:].split('   ')[0]) <= set(map(chr, range(0x2800, 0x2900)))
                            for row in logo), logo)
        self.assertEqual({len(row[2:].split('   ')[0]) for row in logo}, {10})
        self.assertEqual([row.partition('   ')[2] for row in logo if '   ' in row], ['Daecore v9.9.9'])
        self.assertEqual(below, ['  Service  Online'])  # as many logo rows above the name as below it

    def test_a_label_too_wide_for_the_logo_row_follows_beneath_the_logo(self):
        with mock.patch.dict(os.environ, {'COLUMNS': '40'}, clear=False):
            fits, wide = self._tty_lines(), self._tty_lines('v10.10.10 → v10.10.11')
        self.assertTrue(all(len(line) <= 38 for line in (*fits, *wide)), wide)
        self.assertNotIn('  Daecore v9.9.9', fits)
        self.assertEqual(wide[-2:], ['  Daecore v10.10.10 → v10.10.11', '  Service  Online'])

    def test_logo_falls_back_to_the_plain_name_off_utf8(self):
        class _AsciiTTY(io.StringIO):
            encoding = 'cp1252'

            def isatty(self):
                return True
        with mock.patch.dict(os.environ, {'NO_COLOR': '1'}, clear=False):
            s = _AsciiTTY()
            self.assertTrue(term.brand_panel('v9.9.9', self.ROWS, stream=s))
        self.assertEqual(s.getvalue(), '\n  Daecore v9.9.9\n\n  Service  Online\n')

    def test_a_stream_that_cannot_answer_isatty_receives_the_version_and_rows_alone(self):
        class _Unknown(io.StringIO):
            def isatty(self):
                raise OSError('gone')
        s = _Unknown()
        self.assertFalse(term.brand_panel('v9.9.9', self.ROWS, stream=s))  # must not raise
        self.assertEqual(s.getvalue(), '\n  v9.9.9\n\n  Service  Online\n')


class StepShapeTests(unittest.TestCase):
    """B′ register: success is quiet, anomalies carry the glyph, elapsed pins
    at the row edge, and the verdict holds the one success mark."""

    def test_ok_step_renders_no_glyph(self):
        s = Plain()
        term.step('ok', 'installed runtime', elapsed='2.0s', stream=s)
        line = s.getvalue().rstrip('\n')
        self.assertTrue(line.startswith('  installed runtime'), repr(line))
        self.assertNotIn('+', line)          # no ok-mark on any tier
        self.assertTrue(line.endswith('2.0s'), repr(line))
        assert_clean(s.getvalue(), tier='piped')

    def test_ok_step_detail_joins_as_reason(self):
        s = Plain()
        term.step('ok', 'installed runtime', detail='deps unchanged', stream=s)
        self.assertIn('installed runtime -- deps unchanged', s.getvalue())

    def test_fail_step_carries_glyph_and_reason(self):
        s = Plain()
        term.step('fail', 'install runtime', detail='pip exited 1', stream=s)
        lines = shape(s.getvalue())
        self.assertEqual(lines[0], 'FAIL install runtime -- pip exited 1')

    def test_header_is_flat_title_with_right_aligned_context(self):
        s = Plain()
        term.header('daecore update', '0.1.0 to 0.2.0', stream=s)
        line = s.getvalue().strip('\n')
        self.assertTrue(line.startswith('daecore update'), repr(line))
        self.assertTrue(line.rstrip().endswith('0.1.0 to 0.2.0'), repr(line))
        assert_clean(s.getvalue(), tier='piped')

    def test_section_is_a_plain_bold_title_like_a_panel(self):
        # Rows beneath a section are indented, so the unindented title separates
        # the group without a mark or rule that could read as another row.
        with mock.patch.dict(os.environ, {'FORCE_COLOR': '1', 'NO_COLOR': ''}, clear=False):
            s = ColorTTY()
            term.section('Index & retrieval', stream=s)
        self.assertEqual(s.getvalue(), '\n\x1b[1mIndex & retrieval\x1b[0m\n')
        piped = Plain()
        term.section('Index & retrieval', stream=piped)
        self.assertEqual(piped.getvalue(), '\nIndex & retrieval\n')
        assert_clean(piped.getvalue(), tier='piped')

    def test_a_panel_value_of_several_lines_lists_them_in_the_value_column(self):
        # A review names each folder it reads, one per line, under the label that names them.
        rows = [('Source', 'Claude Code'), ('Folders', (r'C:\work\one\memory', r'C:\work\two\memory'))]
        piped = Plain()
        term.panel('', rows, stream=piped)
        self.assertEqual(piped.getvalue().splitlines()[1:], [
            '   Source  Claude Code', r'  Folders  C:\work\one\memory', r'           C:\work\two\memory'])
        with mock.patch.dict(os.environ, {'COLUMNS': '30', 'NO_COLOR': '1'}, clear=False):
            narrow = PlainTTY()
            term.panel('', rows, stream=narrow)
        # Too narrow for the value column, each line stacks beneath the label.
        self.assertEqual(narrow.getvalue().splitlines()[3:], [
            '  Folders', r'    C:\work\one\memory', r'    C:\work\two\memory'])

    def test_a_verdict_wears_its_colour_only_when_the_command_worked_or_failed(self):
        with mock.patch.dict(os.environ, {'FORCE_COLOR': '1', 'NO_COLOR': ''}, clear=False):
            for ok, line in ((True, '\x1b[32m✓\x1b[0m \x1b[32mUpdated\x1b[0m'),
                             (False, '\x1b[1;31m✗\x1b[0m \x1b[1;31mUpdated\x1b[0m'),
                             (None, '\x1b[33m▲\x1b[0m \x1b[1mUpdated\x1b[0m')):
                s = ColorTTY()
                term.summary('Updated', elapsed='4s', ok=ok, stream=s)
                self.assertEqual(s.getvalue(), f'\n{line}\x1b[2m · 4s\x1b[0m\n')

    def test_summary_verdict_keeps_the_one_success_glyph(self):
        s = Plain()
        term.summary('updated to 1.2.3', elapsed='2m 04s', ok=True, stream=s)
        lines = shape(s.getvalue())
        self.assertEqual(len(lines), 1)
        self.assertTrue(lines[0].startswith('OK updated to 1.2.3'), lines[0])
        self.assertIn('<ELAPSED>', lines[0])

    def test_backticked_commands_turn_bold_instead_of_keeping_backticks(self):
        text = 'disabled · run `daecore enable` when ready'
        with mock.patch.dict(os.environ, {'FORCE_COLOR': '1', 'NO_COLOR': ''}, clear=False):
            colour = ColorTTY()
            term.panel('', [('Daecore', text)], stream=colour)
            term.step('warn', 'Sync paused', detail='run `daecore sync` to catch up', stream=colour)
            term.next_steps(['Then run `daecore doctor`'], stream=colour)
        self.assertNotIn('`', colour.getvalue())
        for command in ('daecore enable', 'daecore sync', 'daecore doctor'):
            self.assertIn(term.style(command, 'bold', stream=colour), colour.getvalue())
        self.assertIn('disabled · run daecore enable when ready', strip_ansi(colour.getvalue()))
        # Without colour the backticks are the command's only mark, so they stay.
        plain = Plain()
        term.panel('', [('Daecore', text)], stream=plain)
        self.assertIn(text, plain.getvalue())

    def test_fix_hint_names_the_exact_command(self):
        s = Plain()
        term.fix_hint('daecore setup --refresh-templates', stream=s)
        self.assertIn('fix: daecore setup --refresh-templates', s.getvalue())
        assert_clean(s.getvalue(), tier='piped')

    def test_every_status_glyph_has_an_ascii_stand_in(self):
        # `glyph()` falls back to the character itself, so a mark missing from
        # the stand-in map silently leaks a multi-byte character onto a legacy
        # console instead of degrading. `■` (the Cancelled verdict) once did.
        from daecore.term.capabilities import _ASCII
        from daecore.term.rendering import STATUS_MARKS, VERDICT_MARKS

        used = {ch for ch, _ in VERDICT_MARKS.values()}
        used |= {ch for ch, _ in STATUS_MARKS.values()}
        missing = {ch for ch in used if ord(ch) > 127 and ch not in _ASCII}
        self.assertEqual(missing, set())

    def test_dead_compatibility_surface_is_removed(self):
        self.assertNotIn('label_width', inspect.signature(term.step).parameters)
        self.assertNotIn('border_styles', inspect.signature(term.panel).parameters)
        self.assertFalse(hasattr(term, 'step_block'))


class LiveRegionGuardTests(unittest.TestCase):
    """One live region per stream — a second downgrades, never raises."""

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


class LifecycleSingleRegionTests(unittest.TestCase):
    def _color_env(self):
        return mock.patch.dict(
            os.environ,
            {'FORCE_COLOR': '1', 'NO_COLOR': ''},
            clear=False,
        )

    def test_routine_stages_morph_while_receipts_and_anomalies_persist(self):
        with self._color_env():
            s = ColorTTY()
            with term.lifecycle('daecore update', stream=s) as flow:
                flow.stage('resolved', 'Resolve update plan')
                flow.stage('preflight', 'Acquire update lock')
                flow.stage('approval', 'Approval', detail='--yes')
                flow.stage('apply', 'Installing runtime')
                term.step('ok', 'runtime installed', stream=s)
                active = '\n'.join(terminal_screen(s.getvalue()))
                self.assertIn('runtime installed', active)
                term.step('warn', 'runtime restart deferred', stream=s)
                flow.stage('verify', 'Verify runtime')
                flow.finish('complete', detail='runtime current')

        visible = '\n'.join(terminal_screen(s.getvalue()))
        self.assertIn('daecore update', visible)
        self.assertIn('Approval — --yes', visible)
        self.assertIn('runtime restart deferred', visible)
        self.assertEqual(closing_verdicts(visible), ['Complete — Runtime current'])
        self.assertNotIn('Resolve update plan', visible)
        self.assertNotIn('Acquire update lock', visible)
        self.assertNotIn('Installing runtime', visible)
        self.assertNotIn('runtime installed', visible)
        self.assertNotIn('Verify runtime', visible)

    def test_a_bar_borrowing_the_flow_row_keeps_the_label_column(self):
        # A measurable bar takes the flow's live row for the longest stage of
        # the command; its label stays in the column the loader's label used,
        # so the screen does not jump when the bar appears.
        with self._color_env():
            s = ColorTTY()
            with term.lifecycle('Index refresh', stream=s) as flow:
                flow.stage('apply', 'Rebuild index')
                with term.Progress('ingesting sources', 100, stream=s) as bar:
                    bar.update(61)
                    live = '\n'.join(terminal_screen(s.getvalue()))
                flow.finish('complete')
        row = next(
            (ln for ln in live.splitlines() if 'ingesting sources' in ln), None,
        )
        self.assertIsNotNone(row, live)
        self.assertTrue(row.startswith('    ingesting sources... · '), repr(row))

    def test_a_measured_loader_shows_its_bytes_as_the_bar_then_returns_to_the_loader(self):
        # A download or copy with a known size takes its own row's place as the bar,
        # sizes written once in the total's unit, and the loader returns for the work after it.
        with self._color_env():
            s = ColorTTY()
            with term.lifecycle('Update', stream=s) as flow:
                flow.stage('apply', 'Preparing models')
                with term.task('Preparing reranker', stream=s) as task:
                    task.measure(380 << 20, 500 << 20, unit='bytes')
                    measuring = '\n'.join(terminal_screen(s.getvalue()))
                    task.measure(500 << 20, 500 << 20, unit='bytes')
                    task.set_note('Checking files and running a model test')
                    flow._rich[0].refresh()
                    checking = '\n'.join(terminal_screen(s.getvalue()))
                flow.finish('complete')
        self.assertIn('Preparing reranker... · ', measuring)
        self.assertIn('380/500 MiB · 76%', measuring)
        self.assertNotIn('MiB', checking)
        self.assertIn('Checking files and running a model test', checking)

    def test_a_running_count_shows_its_heading_count_and_place_on_the_flow_row(self):
        # Work whose total is unknown keeps the loader and counts up, under a heading that names
        # what it works on, with the folder it is in after the count.
        with self._color_env():
            s = ColorTTY()
            with term.lifecycle('Refreshing every workspace', stream=s) as flow:
                flow.stage('apply', 'Updating the index')
                with term.Progress('Finding files', None, tally='found', heading=('Handbook', 'workspace 1 of 2'),
                                   settle=False, stream=s) as bar:
                    bar.update(184)
                    bar.set_place('docs/cli/')
                    bar._rich[0].refresh()
                    live = '\n'.join(terminal_screen(s.getvalue()))
                flow.finish('complete')
            finished = '\n'.join(terminal_screen(s.getvalue()))
        heading = next((line for line in live.splitlines() if 'Handbook' in line), '')
        row = next((line for line in live.splitlines() if 'Finding files' in line), '')
        self.assertEqual(heading, '  Handbook · workspace 1 of 2')
        self.assertRegex(row, r'^ \S\S Finding files\.\.\. · \d+\.\ds · 184 found  docs/cli/$')
        self.assertNotIn('Finding files', finished)

    def test_a_file_that_starts_right_after_another_is_named_while_it_runs(self):
        # A repaint that just ran must not swallow the next file's name: a slow file would otherwise
        # stay unnamed until it finished.
        class Immediate:
            def __init__(self, _wait, function):
                self.function = function
                self.daemon = False

            def start(self):
                self.function()

            def cancel(self):
                pass

        with self._color_env(), mock.patch.object(term_progress.threading, 'Timer', Immediate):
            s = ColorTTY()
            with term.lifecycle('Refreshing every workspace', stream=s) as flow:
                flow.stage('apply', 'Updating the index')
                with term.Progress('Indexing files', 4, settle=False, stream=s) as bar:
                    bar.update(1)
                    bar.set_place('docs/fast.md')
                    bar.set_place('docs/slow.pdf')
                    screen = '\n'.join(terminal_screen(s.getvalue()))
                flow.finish('complete')
        self.assertIn('docs/slow.pdf', screen)

    def test_a_bar_names_its_place_without_a_plain_snapshot_per_file(self):
        # A plain terminal keeps sparse snapshots: a new file name alone never prints one.
        s = PlainTTY()
        with mock.patch.object(term_progress, 'appear_at', lambda started: started):
            with term.Progress('Indexing files', 100, heading=('Handbook', 'workspace 1 of 2'), stream=s,
                               min_interval=0.0) as bar:
                bar.update(50)
                for index in range(20):
                    bar.set_place(f'docs/{index}.md')
                bar.update(51)  # the same tenth of the work
        snapshots = [line for line in s.getvalue().splitlines() if 'Indexing files...' in line]
        self.assertEqual(len(snapshots), 1, s.getvalue())
        self.assertRegex(strip_ansi(s.getvalue()), r'Handbook \S workspace 1 of 2')  # the dot is ASCII on this stream

    def test_a_quiet_bar_leaves_no_row_on_success_but_reports_failure(self):
        s = Plain()
        with term.Progress('Looking for changes', 4, settle=False, stream=s) as bar:
            bar.update(4)
        self.assertEqual(s.getvalue(), '')
        with self.assertRaises(RuntimeError):
            with term.Progress('Looking for changes', 4, settle=False, stream=s) as bar:
                raise RuntimeError('disk gone')
        self.assertIn('Looking for changes', s.getvalue())
        self.assertIn('failed', s.getvalue())

    def test_a_measured_loader_outside_a_flow_states_the_size_as_its_note(self):
        # Without a flow there is no row to lend, so the size reads beside the loader.
        with self._color_env():
            s = ColorTTY()
            with term.task('Copying', stream=s) as task:
                task.measure(3 << 30, 6 << 30, unit='bytes')
                screen = '\n'.join(terminal_screen(s.getvalue()))
        self.assertIn('Copying... · ', screen)
        self.assertIn('3.0/6.0 GiB', screen)

    def test_captured_lifecycle_matches_the_finished_screen_and_buffers_approval(self):
        s = Plain()
        with mock.patch.object(time, 'monotonic', return_value=100.0):
            with term.lifecycle('daecore update', stream=s) as flow:
                flow.stage('resolved', 'Resolve update plan')
                flow.stage('approval', 'Approval', detail='--yes')
                flow.stage('apply', 'Installing runtime')
                term.step('ok', 'runtime installed', stream=s)
                term.step('info', 'runtime receipt recorded', stream=s)
                flow.stage('verify', 'Verify runtime')
                flow.finish('complete', detail='runtime current')

        # Captured output draws the finished screen without color or routine
        # stages: the title, the receipts, then the marked verdict and its note
        # (ASCII marks on this stream).
        self.assertEqual(
            [re.sub(' {2,}', '  ', line) for line in s.getvalue().splitlines()],
            [
                'daecore update',
                '  - Approval -- --yes',
                '',
                '+ Complete - 0.0s',
                '  Runtime current',
            ],
        )

    def test_granted_approval_receipt_replaces_prospective_prompt_detail(self):
        s = Plain()
        with term.lifecycle('daecore mutate', stream=s) as flow:
            flow.stage('approval', 'Typed confirmation', detail='exact phrase required')
            flow.approval_granted(detail='typed confirmation matched')
            flow.stage('apply', 'Apply frozen plan')
            flow.finish('complete', detail='mutation verified')

        rendered = s.getvalue()
        self.assertIn('  - Typed confirmation -- typed confirmation matched', rendered)
        self.assertNotIn('exact phrase required', rendered)

    def test_granted_approval_persists_when_stale_plan_fails_before_apply(self):
        s = Plain()
        with term.lifecycle('daecore mutate', stream=s) as flow:
            flow.stage('approval', 'Approval', detail='interactive confirmation')
            flow.approval_granted(detail='interactive approval granted')
            flow.finish('failed', detail='approved plan became stale; nothing changed')

        rendered = s.getvalue()
        self.assertIn('  - Approval -- interactive approval granted', rendered)
        self.assertEqual(closing_verdicts(rendered),
                         ['Failed — Approved plan became stale; nothing changed'])

    def test_explicit_receipt_persists_while_routine_info_remains_transient(self):
        s = Plain()
        with mock.patch.object(time, 'monotonic', return_value=100.0):
            with term.lifecycle('daecore setup', stream=s) as flow:
                flow.stage('apply', 'Apply install plan')
                term.step('info', 'routine event', stream=s)
                term.step(
                    'info',
                    'approval recorded',
                    detail='--yes',
                    persistent=True,
                    stream=s,
                )
                flow.finish('ready', detail='tools verified')

        rendered = s.getvalue()
        self.assertNotIn('routine event', rendered)
        self.assertIn('approval recorded -- --yes', rendered)
        self.assertEqual(closing_verdicts(rendered), ['Ready — Tools verified'])

    def test_refused_approval_never_becomes_an_approval_receipt(self):
        s = Plain()
        with mock.patch.object(time, 'monotonic', return_value=100.0):
            with term.lifecycle('daecore uninstall', stream=s) as flow:
                flow.stage('preflight', 'Validate uninstall plan')
                flow.stage('approval', 'Destructive intent', detail='interactive')
                flow.finish('interrupted', detail='approval not granted')

        rendered = s.getvalue()
        self.assertNotIn('approval:', rendered)
        self.assertNotIn('Destructive intent', rendered)
        self.assertEqual(closing_verdicts(rendered), ['Cancelled — Approval not granted'])

    def test_nested_task_uses_lifecycle_loader_without_success_rows(self):
        with self._color_env():
            s = ColorTTY()
            with term.lifecycle('daecore setup', stream=s) as flow:
                flow.stage('apply', 'Prepare runtime')
                with term.task('Warming runtime models', stream=s):
                    active = '\n'.join(terminal_screen(s.getvalue()))
                    self.assertIn('Warming runtime models', active)
                flow.stage('verify', 'Verify runtime')
                flow.finish('ready')

        visible = '\n'.join(terminal_screen(s.getvalue()))
        self.assertNotIn('Warming runtime models', visible)
        self.assertNotIn('Prepare runtime', visible)
        self.assertNotIn('Verify runtime', visible)
        self.assertIn('Ready', visible)

    def test_nested_task_failure_persists(self):
        s = Plain()
        with term.lifecycle('daecore setup', stream=s) as flow:
            flow.stage('apply', 'Prepare runtime')
            with term.task('Warming runtime models', stream=s) as task:
                task.stop('fail', detail='model download failed')
            flow.finish('failed')

        rendered = s.getvalue()
        self.assertRegex(rendered, r'Warming runtime models - [\d.]+s -- model download failed')
        self.assertNotIn('Prepare runtime', rendered)

    def test_nested_progress_borrows_row_and_suppresses_milestones(self):
        s = Plain()
        with mock.patch.object(time, 'monotonic', return_value=100.0):
            with term.lifecycle('daecore refresh', stream=s) as flow:
                flow.stage('apply', 'Build index')
                with term.Progress('Embedding files', 10, stream=s) as progress:
                    progress.update(5)
                    progress.update(10)
                flow.stage('verify', 'Verify generation')
                flow.finish('complete')

        rendered = s.getvalue()
        self.assertNotIn('Embedding files', rendered)
        self.assertNotIn('Build index', rendered)
        self.assertNotIn('Verify generation', rendered)
        self.assertEqual(rendered.count('Complete'), 1)

    def test_nested_progress_failure_persists(self):
        s = Plain()
        with term.lifecycle('daecore refresh', stream=s) as flow:
            flow.stage('apply', 'Build index')
            progress = term.Progress('Embedding files', 10, stream=s)
            with progress:
                progress.update(3)
                progress.close('fail')
            flow.finish('failed')

        rendered = s.getvalue()
        self.assertRegex(rendered, r'Embedding files - [\d.]+s -- failed')
        self.assertNotIn('Embedding files: 30%', rendered)

    def test_nested_progress_bar_is_visible_only_while_work_is_active(self):
        with self._color_env():
            s = ColorTTY()
            with term.lifecycle('daecore refresh', stream=s) as flow:
                flow.stage('apply', 'Build index')
                with term.Progress('Embedding files', 10, stream=s) as progress:
                    progress.update(5)
                    active = '\n'.join(terminal_screen(s.getvalue()))
                    self.assertIn('Embedding files', active)
                    self.assertIn('50%', active)
                flow.finish('complete')

        visible = '\n'.join(terminal_screen(s.getvalue()))
        self.assertNotIn('Embedding files', visible)
        self.assertIn('Complete', visible)

    def test_connected_child_flow_suppresses_routine_captured_rows(self):
        s = Plain()
        flow = term.child_flow(stream=s)
        flow.stage('resolved', 'Resolve child plan')
        flow.stage('apply', 'Apply child plan', detail='one target')
        flow.finish('complete')

        self.assertEqual(s.getvalue(), '')

    def test_connected_child_flow_keeps_one_loader_row_on_tty(self):
        with self._color_env():
            s = ColorTTY()
            flow = term.child_flow(stream=s)
            flow.stage('resolved', 'Resolve child plan')
            first = '\n'.join(terminal_screen(s.getvalue()))
            self.assertIn('Resolve child plan', first)

            flow.stage('apply', 'Apply child plan', detail='one target')
            second = '\n'.join(terminal_screen(s.getvalue()))
            self.assertIn('Apply child plan', second)
            self.assertNotIn('Resolve child plan', second)

            flow.finish('complete')

        self.assertNotIn('Apply child plan', '\n'.join(terminal_screen(s.getvalue())))

    def test_connected_child_flow_releases_output_boundary_on_exception(self):
        s = Plain()
        with self.assertRaisesRegex(RuntimeError, 'child failed'):
            with term.child_flow(stream=s) as flow:
                flow.stage('apply', 'Apply child plan')
                raise RuntimeError('child failed')

        term.step('info', 'parent output restored', stream=s)
        self.assertIn('parent output restored', s.getvalue())


class LazyRichTests(unittest.TestCase):
    """The plain tier must never pay the Rich import tax."""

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


class ExcerptTests(unittest.TestCase):
    """Search card bodies: prose reflows; fields and structure keep their rows."""

    def test_fields_keep_their_rows_and_soft_wrapped_prose_joins(self):
        s = Plain()
        text = ('Decision: use one loader\nReason: every screen shares\nthe same row\n'
                '**Why:** fewer moving parts\n\nPlain prose that was\nwrapped by its author.\n- a list item')
        term.excerpt(text, max_lines=10, inspect='daecore search --inspect mem_x', stream=s)
        self.assertEqual(s.getvalue().splitlines(), [
            '    Decision: use one loader',
            '    Reason: every screen shares the same row',
            '    **Why:** fewer moving parts',
            '',
            '    Plain prose that was wrapped by its author.',
            '    - a list item',
        ])

    def test_empty_excerpt_prints_nothing(self):
        s = Plain()
        term.excerpt('', max_lines=6, inspect='daecore search --inspect mem_x', stream=s)
        self.assertEqual(s.getvalue(), '')

    def test_a_stream_without_isatty_reads_as_captured(self):
        class Bare:
            encoding = 'utf-8'

            def __init__(self):
                self.parts = []

            def write(self, text):
                self.parts.append(text)

            def flush(self):
                pass

        s = Bare()
        term.excerpt('one\ntwo', max_lines=6, inspect='daecore search --inspect mem_x', stream=s)
        self.assertEqual(''.join(s.parts), '    one two\n')


if __name__ == '__main__':  # pragma: no cover
    unittest.main()
