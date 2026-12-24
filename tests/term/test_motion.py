"""While work runs, something on the screen moves at least once a second, and no step's clock goes back."""
from __future__ import annotations

import re
import time
from contextlib import contextmanager

import pytest

from daecore import term
from daecore.term import loader
from tests._helpers.watching import wait_for
from tests.term.shape import redrawn, terminal_screen
from tests.term.streams import ColorTTY

MIB = 1 << 20


@pytest.fixture
def screen(monkeypatch):
    for name, value in (('FORCE_COLOR', '1'), ('NO_COLOR', ''), ('COLUMNS', '100')):
        monkeypatch.setenv(name, value)
    return ColorTTY()


@contextmanager
def _wait(stream):
    with term.waiting('Reading status', stream=stream) as flow:
        yield lambda turn: flow.stage('apply', 'Reading status', detail=f'part {turn}')


@contextmanager
def _step(stream):
    with term.lifecycle('Restarting Daecore', stream=stream) as flow:
        flow.stage('apply', 'Stopping Daecore')
        yield lambda turn: flow.stage('apply', 'Stopping Daecore', detail=f'try {turn}')
        flow.finish('complete')


@contextmanager
def _bar(stream):
    with term.Progress('Indexing files', 40, stream=stream) as bar:
        yield lambda turn: bar.update(12 + turn)


@contextmanager
def _count_without_total(stream):
    with term.Progress('Finding files', None, tally='found', stream=stream) as bar:
        yield lambda turn: bar.update(3 + turn)


@contextmanager
def _download(stream):
    with term.task('Downloading the reranker', stream=stream) as task:
        yield lambda turn: task.measure((100 + turn) * MIB, 293 * MIB, unit='bytes', remote=True)


@contextmanager
def _lost_connection(stream):
    with term.task('Downloading the reranker', stream=stream) as task:
        yield lambda _turn: task.measure(100 * MIB, 293 * MIB, unit='bytes', remote=True,
                                         note='no connection, trying again')


WORK = {'a wait': _wait, 'a step': _step, 'a bar': _bar, 'a count without a total': _count_without_total,
        'a download': _download, 'a lost connection': _lost_connection}


def _seconds(row: str) -> int:
    """The row's own clock, such as ``1m 04s``, which follows its label."""
    minutes, seconds = re.search(r'\.\.\. · (?:(\d+)m )?(\d+)s', row).groups()
    return int(minutes or 0) * 60 + int(seconds)


@pytest.mark.parametrize('kind', WORK)
def test_no_row_stands_still_for_a_second_and_its_clock_only_goes_forward(monkeypatch, screen, kind):
    now = [time.monotonic()]
    monkeypatch.setattr(time, 'monotonic', lambda: now[0])
    frames = []
    with WORK[kind](screen) as report:
        report(0)
        now[0] += 2  # Quick work shows nothing in its first second.
        for quarter in range(4 * 70):
            # News comes every 13 seconds, so most seconds pass without any.
            if quarter and quarter % 52 == 0:
                report(quarter // 52)
            frames.append(' '.join(redrawn(screen)))
            now[0] += 0.25
    assert not [frame for frame, a_second_later in zip(frames, frames[4:], strict=False) if frame == a_second_later]
    clocks = [_seconds(frame) for frame in frames]
    assert clocks == sorted(clocks) and clocks[-1] - clocks[0] == 69


def test_a_row_moves_when_its_work_reports_nothing(monkeypatch, screen):
    """The screen redraws on its own: this work reports once and then stays silent."""
    monkeypatch.setattr(loader, 'DELAY', 0)
    with term.Progress('Indexing files', 40, stream=screen) as bar:
        bar.update(12)
        seen = set()

        def moved():
            seen.update(terminal_screen(screen.getvalue()))
            return len(seen) > 3

        assert wait_for(moved)
