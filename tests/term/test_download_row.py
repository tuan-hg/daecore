"""A download's row keeps one clock through its parts, and says why its bar does not move."""
from __future__ import annotations

import time

import pytest

from daecore import term
from tests.term.shape import redrawn, strip_ansi
from tests.term.streams import ColorTTY, PlainTTY, Utf8Pipe

MIB = 1 << 20


@pytest.fixture
def clock(monkeypatch):
    """The time a row reads, moved by hand."""
    now = [1000.0]  # From a whole second, so that no added second is lost to rounding.
    monkeypatch.setattr(time, 'monotonic', lambda: now[0])

    def pass_(seconds):
        now[0] += seconds

    return pass_


@pytest.fixture
def screen(monkeypatch):
    monkeypatch.setenv('FORCE_COLOR', '1')
    monkeypatch.setenv('NO_COLOR', '')
    monkeypatch.setenv('COLUMNS', '100')
    return ColorTTY()


def _row(stream) -> str:
    return ' '.join(redrawn(stream))


def test_the_parts_of_one_step_share_its_clock(clock, screen):
    with term.task('Testing the reranker', stream=screen) as task:
        clock(2)
        task.become('Downloading the reranker', 'connecting')
        assert 'Downloading the reranker... · 2s — connecting' in _row(screen)
        clock(3)
        task.measure(100 * MIB, 293 * MIB, unit='bytes')
        clock(20)
        assert 'Downloading the reranker... · 25s' in _row(screen)
        task.become('Testing the reranker')
        clock(4)
        assert 'Testing the reranker... · 29s' in _row(screen)
        assert '293 MiB' not in _row(screen)


def test_a_bar_that_stops_says_why_in_place_of_its_share(clock, screen):
    with term.task('Downloading the embedding model', stream=screen) as task:
        task.measure(100 * MIB, 200 * MIB, unit='bytes', remote=True)
        clock(1)
        assert '100/200 MiB ·  50%' in _row(screen)
        for cause in ('no connection', 'the server is busy'):
            task.measure(100 * MIB, 200 * MIB, unit='bytes', remote=True, note=cause)
            # It takes the room of the share and the time left, so the row does not grow.
            assert redrawn(screen)[0].endswith(f'100/200 MiB · {cause}')
        task.measure(120 * MIB, 200 * MIB, unit='bytes', remote=True)
        clock(1)
        assert '120/200 MiB ·  60%' in _row(screen)


def test_a_silent_download_counts_its_silence_until_the_next_byte(clock, screen):
    with term.task('Downloading', stream=screen) as task:
        clock(60)
        task.measure(100 * MIB, 200 * MIB, unit='bytes', remote=True)
        clock(9)
        # Neither the wait before the first byte nor nine quiet seconds count as silence.
        assert '50%' in _row(screen)
        clock(5)
        assert '100/200 MiB · no data for 14s' in _row(screen)
        task.measure(101 * MIB, 200 * MIB, unit='bytes', remote=True)
        clock(1)
        assert 'no data' not in _row(screen) and '50%' in _row(screen)


def test_work_on_this_device_never_claims_that_no_data_arrives(clock, screen):
    with term.task('Copying', stream=screen) as task:
        task.measure(100 * MIB, 200 * MIB, unit='bytes')
        clock(60)
        assert 'no data' not in _row(screen) and '50%' in _row(screen)


def test_the_time_left_counts_only_what_arrived_in_this_run(clock, screen):
    """Three quarters were here from an earlier run and the first byte took 30 seconds. Neither says how fast the
    last quarter goes: 5 MiB in 10 seconds leave 170 seconds for the other 95 MiB, less what has passed."""
    with term.task('Downloading', stream=screen) as task:
        clock(30)
        for done in range(300, 306):
            task.measure(done * MIB, 400 * MIB, unit='bytes', remote=True)
            clock(2)
        assert '~3 min left' in _row(screen)


def test_only_a_lasting_result_gets_a_row_inside_a_command(clock):
    stream = Utf8Pipe()
    with term.lifecycle('Updating', stream=stream) as flow:
        with term.task('Testing the reranker', stream=stream) as task:
            task.stop(label='Reranker ready')
        with term.task('Testing the embedding model', stream=stream) as task:
            clock(30)
            task.stop(label='Embedding model ready', detail='433 MiB downloaded', lasting=True)
        flow.finish('complete')
    assert 'Embedding model ready · 30s — 433 MiB downloaded' in stream.getvalue()
    assert 'Reranker' not in stream.getvalue()


def test_a_terminal_that_cannot_redraw_gets_a_line_for_each_part(monkeypatch):
    monkeypatch.setenv('NO_COLOR', '1')
    monkeypatch.setattr('daecore.term.loader.DELAY', 0.05)
    stream = PlainTTY()
    with term.task('Testing the reranker', stream=stream) as task:
        task.become('Downloading the reranker', 'connecting')
        _until(lambda: 'Downloading the reranker' in stream.getvalue())
        task.become('Testing the reranker')
        _until(lambda: 'Testing the reranker' in strip_ansi(stream.getvalue()).partition('Downloading')[2])


def _until(done) -> None:
    deadline = time.perf_counter() + 5
    while not done():
        assert time.perf_counter() < deadline
        time.sleep(0.01)
