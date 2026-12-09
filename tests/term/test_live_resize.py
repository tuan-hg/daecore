"""Resize an already-running display; initial-width snapshots cannot prove this."""
import io
import os
import time
from contextlib import ExitStack

import pytest
from rich.cells import cell_len
from rich.console import Console

from daecore import term
from tests.term.shape import strip_ansi, terminal_screen
from tests.term.streams import ColorTTY


@pytest.mark.parametrize('kind', ['task', 'lifecycle', 'child', 'bar'])
def test_live_region_wraps_and_recovers_one_row(monkeypatch, kind):
    monkeypatch.setenv('FORCE_COLOR', '1')
    monkeypatch.delenv('NO_COLOR', raising=False)
    monkeypatch.setenv('COLUMNS', '120')
    now = time.monotonic()
    monkeypatch.setattr(time, 'monotonic', lambda: now)
    stream = ColorTTY()
    label = 'Preparing source documents and saved memories'
    with ExitStack() as stack:
        if kind == 'bar':
            active = stack.enter_context(term.Progress(label, 100, stream=stream))
            active.update(42)
        elif kind == 'task':
            active = stack.enter_context(term.task(label, stream=stream))
        else:
            active = stack.enter_context(term.lifecycle('Update', stream=stream) if kind == 'lifecycle'
                                         else term.child_flow(stream=stream))
            active.stage('apply', label)
        renderer = active._rich[0]
        for width in (60, 24, 80, 120):
            monkeypatch.setenv('COLUMNS', str(width))
            now += 1
            renderable = renderer.get_renderable()
            capture = io.StringIO()
            Console(file=capture, width=renderer.console.width, force_terminal=False).print(renderable)
            rows = strip_ansi(capture.getvalue()).splitlines()
            assert all(cell_len(row) <= width - 2 for row in rows), rows
            compact = ''.join(''.join(rows).split())
            assert ''.join(label.split()) in compact
            if kind == 'bar':
                assert '42%' in '\n'.join(rows)
            if width == 120:
                assert label in rows[0]
                assert len(rows) == 1


@pytest.mark.parametrize('plain', [False, True])
def test_width_probes_are_bounded_between_progress_updates(monkeypatch, plain):
    from daecore.term import capabilities

    monkeypatch.setenv('FORCE_COLOR', '1')
    monkeypatch.setenv('NO_COLOR', '1' if plain else '')
    now = time.monotonic()
    monkeypatch.setattr(time, 'monotonic', lambda: now)
    calls = []
    original = capabilities.term_width

    def measure(stream):
        calls.append(now)
        return original(stream)

    monkeypatch.setattr(capabilities, 'term_width', measure)
    with term.Progress('Copying', 100, stream=ColorTTY()) as bar:
        bar.update(1)
        before = len(calls)
        for done in range(2, 52):
            bar.update(done)
        assert len(calls) == before
        now += 0.25
        bar.update(52)
        assert len(calls) == before + 1


@pytest.mark.parametrize(('encoding', 'label'), [
    ('utf-8', 'Preparing source documents and saved memories'),
    ('cp437', 'Preparing source documents and saved memories'),
    ('utf-8', '東京資料更新中'),
    ('utf-8', 'e\u0301' * 24),
])
def test_plain_tty_resize_preserves_every_field_without_cursor_controls(monkeypatch, encoding, label):
    monkeypatch.setenv('NO_COLOR', '1')
    monkeypatch.setenv('COLUMNS', '120')
    now = time.monotonic()
    monkeypatch.setattr(time, 'monotonic', lambda: now)

    class PlainTTY(io.StringIO):
        def isatty(self):
            return True

    PlainTTY.encoding = encoding
    stream = PlainTTY()
    with term.Progress(label, 100, stream=stream, min_interval=0) as bar:
        bar.update(1)
        for width in (60, 24, 80, 120):
            now += 1
            monkeypatch.setenv('COLUMNS', str(width))
            start = len(stream.getvalue())
            bar.update(42)
            frame = stream.getvalue()[start:]
            assert frame
            assert '\x1b[' not in frame
            assert max(map(cell_len, frame.splitlines())) <= width - 2
            assert '42%' in frame
            assert ''.join(label.split()) in ''.join(frame.split())
            assert '42/100' in frame
        assert '42%' in '\n'.join(terminal_screen(stream.getvalue()))


def test_spinner_column_and_frames_do_not_bypass_width_probe_limit(monkeypatch):
    monkeypatch.setenv('FORCE_COLOR', '1')
    monkeypatch.delenv('NO_COLOR', raising=False)
    # Either variable answers its dimension from the environment, with no measurement to count.
    monkeypatch.delenv('COLUMNS', raising=False)
    monkeypatch.delenv('LINES', raising=False)
    now = time.monotonic()
    monkeypatch.setattr(time, 'monotonic', lambda: now)
    calls = []

    def size(*args):
        calls.append(args)
        return os.terminal_size((80, 24))

    monkeypatch.setattr(os, 'get_terminal_size', size)
    with term.task('Working', stream=ColorTTY()) as task:
        renderer, task_id = task._rich
        column = renderer.columns[0]
        before = len(calls)
        for _ in range(50):
            column.render(renderer.tasks[task_id])
            renderer.refresh()
        assert len(calls) == before
        now += 0.25
        renderer.refresh()
        assert len(calls) == before + 2  # one width and one height measurement
