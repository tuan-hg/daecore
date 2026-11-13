"""The shared loader waits a second before it shows, then follows the work in place."""
from __future__ import annotations

import time
from contextlib import nullcontext

import pytest

from daecore import term
from daecore.term import loader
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


def test_a_bar_that_ends_within_a_second_shows_only_its_result(clock):
    stream = ColorTTY()
    with term.Progress('Embedding texts', 4, stream=stream) as bar:
        for done in range(1, 5):
            bar.update(done)
        clock[0] += 0.5
    assert 'Embedding texts...' not in strip_ansi(stream.getvalue())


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
    monkeypatch.setattr(loader, 'DELAY', 0.2)
    stream = PlainTTY()
    with term.task('Checking sources', stream=stream):
        assert stream.getvalue() == ''
        _wait_for(lambda: 'Checking sources...' in stream.getvalue())
    assert stream.getvalue().splitlines()[0] == '  Checking sources...'


def test_without_animation_a_report_wait_names_each_step_it_reaches_and_leaves_no_row(monkeypatch):
    monkeypatch.setattr(loader, 'DELAY', 0.2)
    stream = PlainTTY()
    with term.waiting('Searching', stream=stream) as wait:
        # Moved on within the first second: the first label never shows.
        wait.stage('apply', 'Starting Daecore')
        _wait_for(lambda: 'Starting Daecore...' in stream.getvalue())
        # After it, each new step shows at once; a repeated one adds nothing.
        wait.stage('apply', 'Searching')
        wait.stage('apply', 'Searching')
        assert stream.getvalue() == '  Starting Daecore...\n  Searching...\n'
    assert stream.getvalue() == '  Starting Daecore...\n  Searching...\n'


def test_without_animation_a_bar_holds_its_early_frames_then_shows_the_latest(monkeypatch):
    monkeypatch.setattr(loader, 'DELAY', 0.2)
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
            wait._rich[0].refresh()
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
