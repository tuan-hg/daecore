"""An update names its six steps in order, on one row that the command and its worker share."""
from __future__ import annotations

import json
import re
import subprocess
import sys
import time
from contextlib import contextmanager
from pathlib import Path

import pytest

from daecore import term
from daecore.daemon.update import progress
from daecore.relay_support.environment import child_environment
from daecore.subprocesses import no_window_kwargs
from tests.term.shape import strip_ansi, terminal_screen
from tests.term.streams import ColorTTY, Utf8Pipe


@contextmanager
def _updating(monkeypatch, width: int = 100):
    """An update that has begun on a terminal this wide."""
    out = ColorTTY()
    with monkeypatch.context() as patch:
        for name, value in (('NO_COLOR', ''), ('FORCE_COLOR', '1'), ('COLUMNS', str(width))):
            patch.setenv(name, value)
        patch.setattr(sys, 'stdout', out)
        with (term.lifecycle('Updating from C:/source', stream=out, started=time.monotonic() - 60) as flow,
              progress.numbered(flow)):
            yield out, flow


def _rows(out) -> list[str]:
    return [strip_ansi(row).rstrip() for row in terminal_screen(out.getvalue())]


def test_each_finished_step_stays_with_its_time_and_the_running_one_says_its_place(monkeypatch):
    with _updating(monkeypatch) as (out, flow):
        progress.show(progress.CHECK)
        progress.show(progress.PAUSE, 'waiting for running work to finish')
        progress.show(progress.SAVE, 'memories and settings')
        progress.show(progress.SAVE, 'search index')
        *done, running = _rows(out)[1:]
        assert [re.sub(r'· [\d.]+s', '· <t>', row) for row in done] == ['    Installation checked · <t>', '    Daecore paused · <t>']
        # The same step with other work is still one row, with one clock.
        assert re.fullmatch(r'.{4}Saving a recovery copy\.\.\. · \d+s · step 3 of 6 — search index', running)
        flow.finish('complete')
        assert re.fullmatch(r'    Recovery copy saved · [\d.]+s', _rows(out)[-2])


@pytest.mark.parametrize('width, shown', [
    (80, ' · step 3 of 6 — memories and settings'), (60, ' — memories and settings')])
def test_a_narrow_row_gives_up_the_place_before_the_work(monkeypatch, width, shown):
    with _updating(monkeypatch, width) as (out, _flow):
        progress.show(progress.SAVE, 'memories and settings')
        assert _rows(out)[-1].endswith(shown) and ('step' in shown) == ('step' in _rows(out)[-1])


def test_a_bar_inside_a_step_keeps_the_place_when_it_ends(monkeypatch):
    with _updating(monkeypatch) as (out, _flow):
        progress.show(progress.PREPARE, 'search index')
        with term.Progress('Indexing files', 40, stream=out) as bar:
            bar.update(12)
            assert 'Indexing files' in _rows(out)[-1] and 'step' not in _rows(out)[-1]
        assert 'Preparing the new version' in _rows(out)[-1] and 'step 4 of 6 — search index' in _rows(out)[-1]


def test_a_failed_step_is_told_once_with_its_time_and_never_called_done(monkeypatch):
    with _updating(monkeypatch) as (out, flow):
        monkeypatch.setattr('daecore.observability.crash_log.write_crash_log', lambda *_args: None)
        progress.show(progress.PREPARE, 'models')
        progress.show(progress.TEST, 'running a real search')
        progress.show_failure(RuntimeError('the search did not answer'))
        progress.show(progress.RESTORE)
        flow.finish('failed', title='Update failed')
        shown = _rows(out)
        [failed] = [row for row in shown if row.startswith('  ✗')]
        assert re.fullmatch(r'  ✗ Testing the new version · [\d.]+s — the search did not answer', failed)
        assert not any('New version tested' in row for row in shown)
        # Restoring is no numbered step, and a failed update does not call its last work finished.
        assert shown[-1].startswith('✗ Update failed') and 'step' not in '\n'.join(shown)


def test_warnings_wait_and_stand_directly_above_the_result(monkeypatch):
    with _updating(monkeypatch) as (out, flow):
        progress.show(progress.PREPARE)
        progress.warn('Document reader', 'reading PDF files is paused', 'daecore doctor')
        assert not any('▲' in row for row in _rows(out))
        flow.complete_stage()
        progress.tell_warnings()
        flow.finish('complete', title='Updated')
        shown = [strip_ansi(row).rstrip() for row in terminal_screen(out.getvalue(), blank_rows=True)]
        warned = next(at for at, row in enumerate(shown) if '▲ Document reader — reading PDF files is paused' in row)
        assert shown[warned - 1] == '' and 'fix: daecore doctor' in shown[warned + 1]
        assert [row for row in shown[warned + 2:] if row][0].startswith('✓ Updated')


def test_an_update_that_is_undone_counts_no_further_and_drops_what_the_new_version_warned_about(monkeypatch):
    monkeypatch.setattr('daecore.observability.crash_log.write_crash_log', lambda *_args: None)
    with _updating(monkeypatch) as (out, flow):
        progress.show(progress.TEST)
        progress.warn('Document reader', 'the new reader is paused')
        progress.show_failure(RuntimeError('the search did not answer'))
        progress.show(progress.RESTORE)
        progress.warn('Document reader', 'the old reader is paused')
        progress.show(progress.RESTART)
        assert 'step' not in _rows(out)[-1] and 'Restarting Daecore' in _rows(out)[-1]
        with progress.lent() as lease:
            assert 'step' not in json.loads(lease.handoff['DAECORE_SCREEN'])
        progress.tell_warnings()
        flow.finish('failed')
        shown = '\n'.join(_rows(out))
        assert 'the old reader is paused' in shown and 'the new reader' not in shown
        assert 'Previous version restored' in shown and 'Daecore restarted' not in shown


@pytest.mark.parametrize(('changes', 'prepared', 'tested'), [
    ('version', 'New version prepared', 'New version tested'),
    ('installation', 'New installation prepared', 'New installation tested'),
    ('data', 'Stored data updated', 'Installation tested'),
])
def test_the_words_fit_what_the_update_changes(monkeypatch, changes, prepared, tested):
    with _updating(monkeypatch) as (out, flow):
        progress.changes(changes)
        progress.show(progress.PREPARE)
        progress.now('search index')
        assert _rows(out)[-1].endswith('· step 4 of 6 — search index')
        with progress.lent() as lease:
            assert json.loads(lease.handoff['DAECORE_SCREEN'])['changes'] == changes
        progress.show(progress.TEST)
        flow.finish('complete')
        shown = [row.split(' ·')[0].strip() for row in _rows(out)]
        assert shown[1:3] == [prepared, tested]


def test_a_step_that_has_its_row_gets_no_second_one(monkeypatch):
    # The GPU is timed while the installation is checked, and the check goes on afterwards.
    with _updating(monkeypatch) as (out, flow):
        progress.show(progress.CHECK)
        flow.stage('apply', 'Timing the GPU against the CPU')
        progress.show(progress.CHECK, 'the device for searches')
        progress.show(progress.PAUSE)
        flow.stage('apply', 'Something else')
        with progress.lent() as lease:
            assert json.loads(lease.handoff['DAECORE_SCREEN'])['begun'] == ['Checking the installation', 'Pausing Daecore']
        flow.finish('complete')
        shown = '\n'.join(_rows(out))
        assert shown.count('Installation checked') == 1 and shown.count('Daecore paused') == 1


def test_a_failure_of_the_command_stands_on_the_step_it_stopped(monkeypatch):
    out, err = Utf8Pipe(), Utf8Pipe()
    monkeypatch.setattr(sys, 'stdout', out)
    monkeypatch.setattr(sys, 'stderr', err)
    with term.lifecycle('Updating', stream=out) as flow, progress.numbered(flow):
        progress.show(progress.PAUSE)
        progress.fail('it did not answer', 'daecore disable')
        progress.fail('the files are gone', otherwise=progress.FINISH)
        flow.finish('failed')
    paused, fix, unfinished = err.getvalue().splitlines()
    assert re.fullmatch(r'  ✗ Pausing Daecore · [\d.]+s — it did not answer', paused) and fix == '    fix: daecore disable'
    assert unfinished == '  ✗ Finishing the installation — the files are gone' and 'paused' not in out.getvalue()


def test_a_change_of_device_inside_setup_has_no_new_version_and_no_numbers(monkeypatch):
    out = Utf8Pipe()
    monkeypatch.setattr(sys, 'stdout', out)
    progress.show(progress.PREPARE, 'models')
    progress.now('nothing to add to')
    assert 'Preparing the new installation — models' in out.getvalue()
    assert 'version' not in out.getvalue() and 'step' not in out.getvalue() and 'nothing' not in out.getvalue()


class _Worker:
    """A worker that takes three looks to start, and the file it shares with the command."""

    def __init__(self, lease, out) -> None:
        self.handed = json.loads(lease.handoff['DAECORE_SCREEN'])
        self.row, self.out, self.looks = Path(self.handed['row']), out, []

    def poll(self):
        self.looks.append(_rows(self.out)[-1])
        if len(self.looks) == 3:
            self.row.touch()
        return None


def test_the_row_stays_until_the_worker_can_draw_it(monkeypatch):
    began = time.time() - 4
    with _updating(monkeypatch) as (out, flow):
        progress.show(progress.CHECK, 'your computer', began=began)
        with progress.lent() as lease:
            worker = _Worker(lease, out)
            assert (worker.handed['step'], worker.handed['began']) == ('Checking the installation', began)
            with lease.drawn_by(worker):
                assert len(worker.looks) == 3 and all('Checking the installation' in row for row in worker.looks)
                # The worker draws once this row is gone, and the file that said so with it.
                assert _rows(out)[-1] == 'Updating from C:/source' and not worker.row.exists()
                worker.row.write_text(json.dumps({
                    'changes': 'version', 'begun': ['Checking the installation', 'a step of another release'],
                    'step': 'Restarting Daecore', 'began': time.time() - 30,
                    'warnings': [{'label': 'Document reader', 'detail': 'paused', 'unknown': 1}]}), encoding='utf-8')
            assert re.search(r'Restarting Daecore\.\.\. · 30s · step 6 of 6', _rows(out)[-1])
        assert flow.stage_label == 'Restarting Daecore'


_LEFT = {'changes': 'version', 'begun': [], 'step': 'Restarting Daecore', 'began': 0, 'warnings': []}


@pytest.mark.parametrize('left', ['', '{', '[]', json.dumps({**_LEFT, 'warnings': 3}), json.dumps({**_LEFT, 'began': 'soon'}),
                                  json.dumps({**_LEFT, 'step': 'a step of another release'})])
def test_a_worker_that_left_nothing_readable_costs_only_its_step(monkeypatch, left):
    with _updating(monkeypatch) as (out, flow):
        with progress.lent() as lease:
            worker = _Worker(lease, out)
            with lease.drawn_by(worker):
                worker.row.write_text(left, encoding='utf-8')
        assert flow.stage_label is None
        progress.tell_warnings()
        assert not any('▲' in row for row in _rows(out))


_COMMAND = '''
import subprocess, sys, time
from daecore import term
from daecore.daemon.update import progress
from daecore.relay_support.environment import child_environment
with term.lifecycle('Updating', stream=sys.stdout) as flow, progress.numbered(flow):
    progress.show(progress.CHECK)
    time.sleep(1.2)
    with progress.lent() as screen, subprocess.Popen(
            [sys.executable, '-X', 'utf8', '-u', '-c', sys.argv[1]], env=child_environment(handoff=screen.handoff),
            stdout=sys.stdout, stderr=sys.stderr) as worker, screen.drawn_by(worker):
        assert worker.wait() == 0
    progress.now('updating agent connections')
    flow.complete_stage()
    progress.tell_warnings()
    flow.finish('complete', title='Updated')
'''
_WORKER = '''
import sys
from daecore.daemon.update import progress
from daecore.relay_support.environment import capture_handoffs
capture_handoffs()  # as every entry point of the program does
with progress.worker_screen(sys.stderr):
    progress.show(progress.CHECK)
    progress.warn('Document reader', 'reading PDF files is paused')
    progress.show(progress.PAUSE)
    progress.show(progress.RESTART, 'waiting until it answers')
'''


def test_two_processes_leave_one_list_of_steps(monkeypatch):
    environment = {**child_environment(), 'PYTHONPATH': str(term.__path__[0]) + '/../..'}
    ran = subprocess.run([sys.executable, '-X', 'utf8', '-u', '-c', _COMMAND, _WORKER], env=environment, text=True,
                         encoding='utf-8', stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=60, check=False,
                         **no_window_kwargs())
    assert ran.returncode == 0, ran.stdout
    title, checked, paused, restarted, blank, warned, _space, updated = ran.stdout.splitlines()
    assert title == 'Updating' and blank == ''
    # The command checked for over a second before the worker went on with the same step.
    assert float(re.fullmatch(r'    Installation checked · ([\d.]+)s', checked)[1]) >= 1.2
    assert paused.startswith('    Daecore paused ·') and restarted.startswith('    Daecore restarted ·')
    assert warned == '  ▲ Document reader — reading PDF files is paused' and updated.startswith('✓ Updated ·')
