"""Approved live layout: complete text, nearby timing and one owned region."""
import io
import re
import time

import pytest
from rich.cells import cell_len
from rich.console import Console

from daecore import term
from tests.term.shape import strip_ansi, terminal_screen
from tests.term.streams import ColorTTY


@pytest.mark.parametrize('width', [24, 40, 80, 140])
def test_progress_keeps_label_counts_time_and_note(monkeypatch, width):
    monkeypatch.setenv('NO_COLOR', '1')
    monkeypatch.setenv('COLUMNS', str(width))
    clock = [0.0]
    monkeypatch.setattr(time, 'monotonic', lambda: clock[0])
    label = 'Embedding source documents and saved memories'
    note = 'Waiting for memory to become available'
    stream = ColorTTY()
    with term.Progress(label, 9876, stream=stream, min_interval=0) as progress:
        progress.set_note(note)
        for elapsed, done in [(14, 300), (29, 617), (42, 900), (58, 1234)]:
            clock[0] = elapsed
            stream.seek(0)
            stream.truncate()
            progress.update(done)
        frame = stream.getvalue()
    assert all(cell_len(row) <= width - 2 for row in frame.splitlines())
    compact = ''.join(frame.split())
    for text in (label, note, '1,234/9,876', '12%', '58.0s', 'left'):
        assert ''.join(text.split()) in compact
    assert frame.index('58.0s') < frame.index('1,234')


def test_a_bar_without_counts_shows_only_its_percentage(monkeypatch):
    monkeypatch.setenv('NO_COLOR', '1')
    monkeypatch.setenv('COLUMNS', '100')
    stream = ColorTTY()
    with term.Progress('Analyzing', 200, stream=stream, counts=False, show_eta=False) as progress:
        progress.update(80)
    frame, settled = stream.getvalue().splitlines()
    assert frame.lstrip().startswith('Analyzing...')
    assert frame.rstrip().endswith('  40%')
    # Neither the bar nor its settled row shows the units behind the percentage.
    assert '/' not in frame and '200' not in settled


def test_a_bar_that_takes_over_a_loaders_wait_keeps_its_time(monkeypatch):
    monkeypatch.setenv('NO_COLOR', '1')
    clock = [50.0]
    monkeypatch.setattr(time, 'monotonic', lambda: clock[0])
    stream = ColorTTY()
    with term.Progress('Analyzing', 10, stream=stream, started=45.0) as progress:
        progress.update(5)
    assert '5.0s' in stream.getvalue().splitlines()[0]


def test_live_details_wrap_and_disappear_after_stage_change(monkeypatch):
    monkeypatch.setenv('FORCE_COLOR', '1')
    monkeypatch.delenv('NO_COLOR', raising=False)
    monkeypatch.setenv('COLUMNS', '40')
    stream = ColorTTY()
    with term.lifecycle('Update', stream=stream) as flow:
        flow.stage('verify', 'Verifying the new version, models and stored data',
                   detail='Checking the selected runtime and saved memories')
        renderer = flow._rich[0]
        captured = io.StringIO()
        Console(file=captured, width=renderer.console.width).print(renderer.get_renderable())
        plain = strip_ansi(captured.getvalue())
        assert 'stored data' in plain
        assert 'saved memories' in plain
        assert re.search(r'· \d+\.\ds', plain), plain  # the timer stays beside the work
        flow.stage('verify', 'Finishing')
        screen = '\n'.join(terminal_screen(stream.getvalue()))
        assert 'stored data' not in screen
        assert 'saved memories' not in screen
        assert screen.count('Finishing') == 1
        flow.finish('complete')
    assert 'Finishing' not in '\n'.join(terminal_screen(stream.getvalue()))


def test_wide_live_row_uses_available_width(monkeypatch):
    monkeypatch.setenv('FORCE_COLOR', '1')
    monkeypatch.delenv('NO_COLOR', raising=False)
    monkeypatch.setenv('COLUMNS', '140')
    with term.task('Checking the selected runtime and saved memories', stream=ColorTTY()) as task:
        assert task._rich[0].console.width == 138


def test_tall_live_details_remain_once_in_scrollback_then_resume(monkeypatch):
    monkeypatch.setenv('FORCE_COLOR', '1')
    monkeypatch.delenv('NO_COLOR', raising=False)
    monkeypatch.setenv('COLUMNS', '40')
    monkeypatch.setenv('LINES', '5')
    stream = ColorTTY()
    detail = ' '.join(f'file-{index:02}' for index in range(40))
    with term.lifecycle('Update', stream=stream) as flow:
        flow.stage('verify', 'Checking files', detail=detail)
        for _ in range(5):
            flow._rich[0].refresh()
        screen = '\n'.join(terminal_screen(stream.getvalue()))
        assert screen.count('file-00') == 1
        assert screen.count('file-39') == 1
        flow.stage('verify', 'Finishing')
        flow.finish('complete')
    screen = '\n'.join(terminal_screen(stream.getvalue()))
    assert screen.count('file-00') == 1
    assert 'Finishing' not in screen


def test_progress_taller_than_the_viewport_reaches_scrollback_in_coarse_steps(monkeypatch):
    monkeypatch.setenv('FORCE_COLOR', '1')
    monkeypatch.delenv('NO_COLOR', raising=False)
    monkeypatch.setenv('COLUMNS', '40')
    monkeypatch.setenv('LINES', '2')
    stream = ColorTTY()
    with term.Progress('Embedding source documents and saved memories', 1000, stream=stream,
                       min_interval=0) as progress:
        for done in range(1, 1001):
            progress.update(done)
    frames = strip_ansi(stream.getvalue()).count('/1,000 ')
    assert 2 <= frames <= 11  # one per 10% step, never one per update


def test_plain_terminal_progress_is_sparse_and_has_no_cursor_controls(monkeypatch):
    monkeypatch.setenv('NO_COLOR', '1')
    stream = ColorTTY()
    with term.Progress('Embedding', 1000, stream=stream, min_interval=0) as progress:
        for done in range(1, 1001):
            progress.update(done)
    assert '\x1b' not in stream.getvalue()
    assert stream.getvalue().count('Embedding') == 12  # 0..100%, then the receipt


@pytest.mark.parametrize('kind', ['step', 'summary', 'lifecycle'])
def test_completed_time_follows_operation_before_detail(monkeypatch, kind):
    monkeypatch.setenv('NO_COLOR', '1')
    monkeypatch.setenv('COLUMNS', '140')
    stream = ColorTTY()
    if kind == 'step':
        term.step('ok', 'Updated', elapsed='4m 03s', detail='Memory preserved', stream=stream)
    elif kind == 'summary':
        term.summary('Updated', elapsed='4m 03s', stream=stream)
    else:
        with term.lifecycle(None, stream=stream) as flow:
            flow.finish('complete', title='Updated', detail='Memory preserved')
    plain = strip_ansi(stream.getvalue())
    assert 'Updated · ' in plain
    if kind != 'summary':
        assert plain.index('s') < plain.index('Memory preserved')


def test_summary_survives_an_unavailable_terminal_probe():
    class Stream(io.StringIO):
        def isatty(self):
            raise OSError('terminal handle unavailable')

    stream = Stream()
    term.summary('Updated', elapsed='4m 03s', stream=stream)
    assert 'Updated - 4m 03s' in stream.getvalue()


def test_progress_without_a_terminal_reaches_an_observer():
    seen = []
    with term.observe_progress(lambda event: seen.append((event.label, event.done, event.total, event.note))):
        with term.task('Planning sources', stream=io.StringIO()) as loader:
            loader.set_note('3 planned')
        with term.Progress('Embedding texts', 4, stream=io.StringIO()) as bar:
            bar.update(2)
            bar.set_note('2 reused')
    with term.Progress('Embedding texts', 4, stream=io.StringIO()) as bar:
        bar.update(4)

    assert seen == [
        ('Planning sources', None, None, ''), ('Planning sources', None, None, '3 planned'),
        ('Embedding texts', 2, 4, ''), ('Embedding texts', 2, 4, '2 reused'),
    ]


def test_a_failing_progress_observer_never_reaches_the_work():
    def broken(*_update):
        raise RuntimeError('observer fault')

    with term.observe_progress(broken), term.Progress('Embedding texts', 1, stream=io.StringIO()) as bar:
        bar.update(1)
        bar.set_note('done')
