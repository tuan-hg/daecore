"""The shared loader waits a second before it shows, then follows the work in place."""
from __future__ import annotations

import threading
import time
from contextlib import nullcontext
from types import SimpleNamespace

import pytest

from daecore import term
from daecore.term import loader, progress
from tests.term.shape import strip_ansi, terminal_screen
from tests.term.streams import ColorTTY, Plain, PlainTTY


def _wait_for(seen) -> None:
    """Poll for output a hold's timer writes; the hold runs on real time."""
    deadline = time.monotonic() + 5
    while not seen() and time.monotonic() < deadline:
        time.sleep(0.02)
    assert seen()


@pytest.fixture
def clock(monkeypatch):
    """Production's one-second hold on a clock the test moves by hand."""
    monkeypatch.setattr(loader, 'DELAY', 1.0)
    monkeypatch.setenv('FORCE_COLOR', '1')
    monkeypatch.delenv('NO_COLOR', raising=False)
    now = [100.0]
    monkeypatch.setattr(time, 'monotonic', lambda: now[0])
    return now


def test_a_wait_shows_nothing_for_its_first_second_then_the_loader(clock):
    stream = ColorTTY()
    with term.task('Checking sources', stream=stream) as active:
        clock[0] += 0.9
        active._rich[0].refresh()
        assert 'Checking sources' not in strip_ansi(stream.getvalue())
        clock[0] += 0.1
        active._rich[0].refresh()
        row = terminal_screen(stream.getvalue())[-1]
    assert row == f' {loader.frame(0.0, stream)} Checking sources... · 1.0s elapsed'


def test_work_that_ends_within_a_second_shows_only_its_result(clock):
    stream = ColorTTY()
    with term.task('Checking sources', stream=stream) as active:
        clock[0] += 0.4
        active._rich[0].refresh()
    assert 'Checking sources...' not in strip_ansi(stream.getvalue())
    assert terminal_screen(stream.getvalue()) == ['  Checking sources · 0.4s']


def test_a_bar_draws_after_a_second_without_waiting_for_its_next_update(clock):
    stream = ColorTTY()
    with term.Progress('Embedding texts', 10, stream=stream) as bar:
        bar.update(3)
        clock[0] += 0.9
        bar._rich[0].refresh()
        assert 'Embedding' not in strip_ansi(stream.getvalue())
        clock[0] += 0.1  # a slow batch: no update arrives, yet the bar appears
        bar._rich[0].refresh()
        row = terminal_screen(stream.getvalue())[-1]
    # Its time counts from the start of the work, not from when it appeared.
    assert row.startswith('    Embedding texts... · 1.0s elapsed  ')


def test_a_slow_first_batch_shows_its_bar_once_the_hold_ends(monkeypatch):
    monkeypatch.setattr(loader, 'DELAY', 0.2)
    monkeypatch.setenv('FORCE_COLOR', '1')
    monkeypatch.delenv('NO_COLOR', raising=False)
    stream = ColorTTY()
    with term.Progress('Embedding texts', 10, stream=stream) as bar:
        bar.update(3)
        assert 'Embedding' not in strip_ansi(stream.getvalue())
        # No further update arrives; the bar appears on its own.
        deadline = time.monotonic() + 5
        while 'Embedding' not in strip_ansi(stream.getvalue()) and time.monotonic() < deadline:
            time.sleep(0.02)
        assert terminal_screen(stream.getvalue())[-1].startswith('    Embedding texts... · ')


def test_a_slow_first_batch_shows_its_bar_when_the_reveal_timer_wakes_early(monkeypatch):
    # A timer can wake before the monotonic clock reaches its target; here it wakes 0.1 s early.
    real_timer = threading.Timer
    monkeypatch.setattr(progress, 'threading', SimpleNamespace(
        Timer=lambda delay, function: real_timer(max(0.0, delay - 0.1), function)))
    monkeypatch.setattr(loader, 'DELAY', 0.2)
    monkeypatch.setenv('FORCE_COLOR', '1')
    monkeypatch.delenv('NO_COLOR', raising=False)
    stream = ColorTTY()
    with term.Progress('Embedding texts', 10, stream=stream) as bar:
        bar.update(3)
        _wait_for(lambda: 'Embedding' in strip_ansi(stream.getvalue()))
        assert terminal_screen(stream.getvalue())[-1].startswith('    Embedding texts... · ')


def test_a_bar_that_ends_within_a_second_shows_only_its_result(clock):
    stream = ColorTTY()
    with term.Progress('Embedding texts', 4, stream=stream) as bar:
        for done in range(1, 5):
            bar.update(done)
        clock[0] += 0.5
    assert 'Embedding texts...' not in strip_ansi(stream.getvalue())


def test_a_plain_bar_borrows_the_flow_without_a_second_loader_or_result(monkeypatch):
    monkeypatch.setenv('NO_COLOR', '1')
    monkeypatch.setattr(loader, 'DELAY', 0)
    stream = PlainTTY()
    with term.lifecycle('Adding memories', stream=stream) as flow:
        with term.Progress('Embedding texts', 3, stream=stream) as bar:
            bar.update(1)
            assert '1 / 3' in stream.getvalue().splitlines()[-1]
        with term.loading('Verifying', flow=flow):
            assert 'Verifying...' in stream.getvalue().splitlines()[-1]
        flow.finish('complete', title='Memories added')
    assert stream.getvalue().count('Embedding texts') == 1
    assert stream.getvalue().count('Memories added') == 1


def test_after_a_flows_first_second_each_new_stage_shows_at_once(clock):
    stream = ColorTTY()
    with term.lifecycle('Refreshing the index', stream=stream) as flow:
        flow.stage('apply', 'Building the index')
        flow._rich[0].refresh()
        assert 'Building' not in strip_ansi(stream.getvalue())
        clock[0] += 1.5
        flow.stage('verify', 'Verifying the index')
        flow._rich[0].refresh()
        assert terminal_screen(stream.getvalue())[-1].endswith('Verifying the index... · 0.0s elapsed')
        flow.finish('complete')


def test_without_animation_quick_work_shows_only_its_result(monkeypatch):
    # Far beyond the work, so the test never races the hold's timer.
    monkeypatch.setattr(loader, 'DELAY', 30.0)
    stream = PlainTTY()
    with term.task('Checking sources', stream=stream):
        pass
    assert 'Checking sources...' not in stream.getvalue()
    for wait in ('step', 'report'):
        stream = PlainTTY()
        with term.child_flow(stream=stream) if wait == 'step' else term.waiting('Reading status', stream=stream) as row:
            row.stage('apply', 'Reading status')
        assert stream.getvalue() == ''
    stream = PlainTTY()
    with term.Progress('Embedding texts', 4, stream=stream, min_interval=0) as bar:
        for done in range(1, 5):
            bar.update(done)
    assert 'Embedding texts...' not in stream.getvalue()


def test_without_animation_a_wait_prints_its_label_once_its_first_second_ends(monkeypatch):
    # The real second, so nothing can show before the first check.
    monkeypatch.setattr(loader, 'DELAY', 1.0)
    stream = PlainTTY()
    with term.task('Checking sources', stream=stream):
        assert stream.getvalue() == ''
        _wait_for(lambda: 'Checking sources...' in stream.getvalue())
    # The text starts in the live row's column, level with marked rows' text.
    assert stream.getvalue().splitlines()[0] == '    Checking sources...'


# Each step's hold reads the delay when the step begins, so a test gives a step
# that must not show a delay it can never reach, and one that must a short one.
_NEVER, _SOON = 30.0, 0.1


def test_without_animation_each_step_that_passes_its_first_second_gets_one_line(monkeypatch):
    stream = PlainTTY()
    monkeypatch.setattr(loader, 'DELAY', _NEVER)
    with term.waiting('Searching', stream=stream) as wait:
        # Moved on within its first second: the first step never shows.
        monkeypatch.setattr(loader, 'DELAY', _SOON)
        wait.stage('apply', 'Starting Daecore')
        _wait_for(lambda: 'Starting Daecore...' in stream.getvalue())
        # A repeated step adds nothing; the next one shows once it passes its own second.
        wait.stage('apply', 'Starting Daecore')
        wait.stage('apply', 'Searching')
        _wait_for(lambda: 'Searching...' in stream.getvalue())
    assert stream.getvalue() == '    Starting Daecore...\n    Searching...\n'
    # A step that ends within its own second shows nothing, however long the wait has run.
    stream = PlainTTY()
    monkeypatch.setattr(loader, 'DELAY', _SOON)
    with term.waiting('Starting Daecore', stream=stream) as wait:
        _wait_for(lambda: 'Starting Daecore...' in stream.getvalue())
        monkeypatch.setattr(loader, 'DELAY', _NEVER)
        wait.stage('apply', 'Searching')
    assert stream.getvalue() == '    Starting Daecore...\n'


def test_without_animation_a_titled_flow_gives_each_slow_step_one_line(monkeypatch):
    monkeypatch.setenv('NO_COLOR', '1')
    stream = PlainTTY()
    monkeypatch.setattr(loader, 'DELAY', _NEVER)
    with term.lifecycle('Updating Daecore', stream=stream) as flow:
        flow.stage('apply', 'Stopping Daecore')
        monkeypatch.setattr(loader, 'DELAY', _SOON)
        flow.stage('apply', 'Installing the new version')
        _wait_for(lambda: 'Installing the new version...' in stream.getvalue())
        monkeypatch.setattr(loader, 'DELAY', _NEVER)
        with term.task('Checking the new version', stream=stream):
            pass
        # A routine event is not work in progress, so it never gets a line,
        # even with no hold at all.
        monkeypatch.setattr(loader, 'DELAY', 0.0)
        term.step('ok', 'Daecore stopped', stream=stream)
        flow.finish('complete')
    lines = stream.getvalue().splitlines()
    # The quick steps leave nothing, and the slow one's line is not repeated
    # when the flow returns to it after the quick task.
    assert lines[:2] == ['Updating Daecore', '    Installing the new version...']
    assert stream.getvalue().count('...') == 1
    assert 'Daecore stopped' not in stream.getvalue()


def test_a_colour_terminal_whose_screen_is_taken_prints_no_step_lines(monkeypatch):
    """A titled flow under another live region, as inside setup's page, keeps quiet."""
    monkeypatch.setenv('FORCE_COLOR', '1')
    monkeypatch.delenv('NO_COLOR', raising=False)
    stream = ColorTTY()
    with term.Progress('Outer work', 10, stream=stream) as bar:
        bar.update(1)
        with term.lifecycle('Inner flow', stream=stream) as flow:
            flow.stage('apply', 'Inner step')
            flow.finish('complete')
    assert 'Inner step' not in strip_ansi(stream.getvalue())


@pytest.mark.parametrize('owner', ['flow', 'wait'])
def test_without_animation_no_line_lands_inside_output_that_pauses_the_work(monkeypatch, owner):
    """A child process's output, or a prompt waiting for an answer, stays intact."""
    monkeypatch.setattr(loader, 'DELAY', _SOON)
    stream = PlainTTY()
    with (term.lifecycle('Updating Daecore', stream=stream) if owner == 'flow'
          else term.waiting('Installing', stream=stream)) as row:
        if owner == 'flow':
            row.stage('apply', 'Installing')
        with term.suspend_live_output(stream=stream):
            stream.write('BEGIN\n')
            time.sleep(4 * _SOON)
            stream.write('END\n')
        # Once the work resumes, the step gets a fresh second and its line.
        _wait_for(lambda: 'Installing...' in stream.getvalue())
        if owner == 'flow':
            row.finish('complete')
    lines = stream.getvalue().splitlines()
    assert lines[lines.index('BEGIN'):lines.index('END') + 2] == ['BEGIN', 'END', '    Installing...']


@pytest.mark.parametrize('stream_type', [PlainTTY, ColorTTY])
def test_a_finished_flow_never_shows_its_steps_again(monkeypatch, stream_type):
    """A wait whose work finished its own flow cannot bring that flow's rows back."""
    monkeypatch.setattr(loader, 'DELAY', _SOON)
    monkeypatch.setenv('FORCE_COLOR', '1')
    monkeypatch.delenv('NO_COLOR', raising=False)
    stream = stream_type()
    child = term.child_flow(stream=stream)
    child.stage('apply', 'Child step')
    with term.waiting('Waiting', stream=stream) as wait:
        child.finish('complete')
        stream.write('RESULT\n')
        wait.stage('apply', 'After finish')
        time.sleep(4 * _SOON)
    time.sleep(4 * _SOON)
    assert strip_ansi(stream.getvalue()).split('RESULT\n')[-1] == ''
    assert child._rich is None and not child._owns_live


def test_without_animation_a_held_line_shows_its_steps_newest_detail(monkeypatch):
    # The real second, so the new detail always arrives before the line is due.
    monkeypatch.setattr(loader, 'DELAY', 1.0)
    monkeypatch.setenv('NO_COLOR', '1')
    stream = PlainTTY()
    with term.waiting('Downloading', stream=stream) as wait:
        wait.stage('apply', 'Downloading', detail='the embedding model')
        _wait_for(lambda: 'Downloading...' in stream.getvalue())
    assert stream.getvalue() == '    Downloading... -- the embedding model\n'


def test_a_wait_inside_a_flow_is_one_of_its_steps_and_ends_with_the_wait(clock):
    stream = ColorTTY()
    with term.lifecycle('Updating Daecore', stream=stream) as flow:
        flow.stage('apply', 'Parent work')
        clock[0] += 1.5
        with term.waiting('Reading status', stream=stream):
            flow._rich[0].refresh()
            assert terminal_screen(stream.getvalue())[-1].endswith('Reading status... · 0.0s elapsed')
        flow._rich[0].refresh()
        assert terminal_screen(stream.getvalue())[-1].endswith('Parent work... · 0.0s elapsed')
        flow.finish('complete')


def test_a_child_repeating_its_step_keeps_the_parents_time(clock):
    stream = ColorTTY()
    with term.lifecycle('Syncing sources', stream=stream) as flow:
        child = term.child_flow(stream=stream)
        child.stage('apply', 'Searching')
        clock[0] += 1.5
        child.stage('apply', 'Searching')
        flow._rich[0].refresh()
        assert terminal_screen(stream.getvalue())[-1].endswith('Searching... · 1.5s elapsed')
        child.finish('complete')
        flow.finish('complete')


@pytest.mark.parametrize('owner', ['task', 'wait', 'bar'])
def test_an_interrupted_start_never_leaves_a_line_behind(monkeypatch, owner):
    """Ctrl-C can arrive just after a hold's timer starts; its owner still ends it."""
    monkeypatch.setattr(loader, 'DELAY', 0.1)
    start = threading.Timer.start

    def start_then_interrupt(timer):
        start(timer)
        raise KeyboardInterrupt

    monkeypatch.setattr(threading.Timer, 'start', start_then_interrupt)
    stream = PlainTTY()
    with pytest.raises(KeyboardInterrupt):
        if owner == 'task':
            with term.task('Checking sources', stream=stream):
                pass
        elif owner == 'wait':
            with term.waiting('Checking sources', stream=stream):
                pass
        else:
            with term.Progress('Checking sources', 10, stream=stream) as bar:
                bar.update(1)
    time.sleep(0.4)
    assert 'Checking sources...' not in stream.getvalue()


def test_without_animation_a_bar_holds_its_early_frames_then_shows_the_latest(monkeypatch):
    # The real second, so nothing can show before the first check.
    monkeypatch.setattr(loader, 'DELAY', 1.0)
    stream = PlainTTY()
    with term.Progress('Embedding texts', 10, stream=stream, min_interval=0) as bar:
        bar.update(3)
        bar.update(4)
        assert stream.getvalue() == ''
        # No further update arrives; the latest frame shows once the hold ends.
        _wait_for(lambda: 'Embedding texts...' in stream.getvalue())
        assert stream.getvalue().count('Embedding texts...') == 1 and '4 / 10' in stream.getvalue()


@pytest.mark.parametrize('ending', [None, RuntimeError, KeyboardInterrupt], ids=['done', 'failed', 'ctrl-c'])
def test_a_report_wait_leaves_no_row_whatever_ends_it(clock, ending):
    stream = ColorTTY()
    with pytest.raises(ending) if ending else nullcontext():
        with term.waiting('Reading status', stream=stream) as wait:
            clock[0] += 1.5
            wait._flow._rich[0].refresh()
            assert terminal_screen(stream.getvalue())[-1].endswith('Reading status... · 1.5s elapsed')
            if ending:
                raise ending
    assert 'Reading status' not in ''.join(terminal_screen(stream.getvalue()))


@pytest.mark.parametrize(('label', 'shown'), [
    ('Searching', 'Searching...'),
    ('Searching...', 'Searching...'),
    ('Searching…', 'Searching…'),
    ('Searching  ', 'Searching...'),
    ('', ''),
])
def test_work_in_progress_ends_in_three_dots_exactly_once(label, shown):
    assert loader.working(label) == shown


@pytest.mark.parametrize('stream', [ColorTTY(), Plain()], ids=['unicode', 'ascii'])
def test_four_frames_cycle_with_the_text_level_with_marked_rows(stream):
    frames = [loader.frame(index * loader.FRAME_SECONDS, stream) for index in range(5)]
    assert len(set(frames[:4])) == 4 and frames[4] == frames[0]
    if stream.encoding == 'utf-8':
        assert all(len(f) == 2 and all('⠀' <= ch <= '⣿' for ch in f) for f in frames)
    else:
        assert all(len(f) == 1 and f.isascii() for f in frames)
    # A marked row reads `  ✓ text`: the text starts in the same column.
    assert len(loader.lead(stream)) + len(frames[0]) + 1 == loader.LABEL_COLUMN == 4
