"""A second process's running row reaches the screen of the process that started it, and only that screen."""
from __future__ import annotations

import io
import os
import subprocess
import sys
import threading
import time
from types import SimpleNamespace

import pytest

from daecore import term
from daecore.relay_support.environment import PROGRESS_HANDOFF
from daecore.setup.bootstrap.transcript import Transcript
from daecore.subprocesses import no_window_kwargs, run_captured
from daecore.term.events import ProgressEvent
from daecore.term.relay import MARK, RelayDisplay, decode, encode
from daecore.term.running import Running


@pytest.mark.parametrize('event', [
    None,
    ProgressEvent('Saving a recovery copy', note='search index'),
    ProgressEvent('Indexing memories', 12, 40, place='notes/a.md', heading=('Memory', None), left=9.5),
    ProgressEvent('Downloading', 3 << 20, 9 << 20, unit='bytes', remote=True),
    ProgressEvent('Running the checks', 5, 27, tally='checks', filled=9.25, place='Search index'),
    ProgressEvent('Finding files', 7, tally='found'),
])
def test_what_the_row_shows_survives_the_way(event):
    line = encode(event)
    assert line.startswith(MARK) and line.count('\n') == 1
    assert decode(line.removeprefix(MARK)) == event


@pytest.mark.parametrize('line', ['', '{', '[]', '{"done":1}', '{"label":3}', '{"label":"x","done":"many"}'])
def test_a_damaged_line_is_refused(line):
    with pytest.raises(ValueError):
        decode(line)


def test_a_line_from_another_release_keeps_what_this_one_knows():
    assert decode('{"label":"Indexing","speed":"fast","done":1,"total":2}') == ProgressEvent('Indexing', 1, 2)


def test_a_line_cannot_carry_terminal_codes_to_the_screen():
    assert '\x1b' not in decode('{"label":"\\u001b[2JIndexing","note":"\\u001b]0;x\\u0007"}').label


def test_counts_are_thinned_but_the_last_one_always_arrives(monkeypatch):
    now, later = [100.0], []
    monkeypatch.setattr(time, 'monotonic', lambda: now[0])
    monkeypatch.setattr(threading, 'Timer', lambda _seconds, call: SimpleNamespace(start=lambda: later.append(call)))
    sent = io.StringIO()
    display = RelayDisplay(sent)
    running = Running(ProgressEvent('Indexing', 0, 2000))

    def said():
        return [decode(line) for line in sent.getvalue().split(MARK)[1:]]

    display.show(running)
    for done in range(1, 1006):
        now[0] += .001
        running.update(ProgressEvent('Indexing', done, 2000))
        display.changed()
    assert 9 <= len(said()) <= 12 and said()[-1].done < 1005
    later.pop()()
    assert said()[-1].done == 1005
    # A new place goes at once, and a row that ends says so once.
    running.update(ProgressEvent('Indexing', 1005, 2000, place='notes/b.md'))
    display.changed()
    assert said()[-1].place == 'notes/b.md'
    display.close()
    display.close()
    assert said()[-2:] == [ProgressEvent('Indexing', 1005, 2000, place='notes/b.md'), None]


WORK = '''
import sys, time
from daecore import term
from daecore.relay_support.environment import capture_handoffs
capture_handoffs()  # as every entry point of the program does
print('answer')
with term.ChildFlow(stream=sys.stderr) as flow:
    flow.stage('apply', 'Saving a recovery copy', detail='search index')
    with term.Progress('Indexing memories', 40, stream=sys.stderr) as bar:
        bar.update(12)
        time.sleep(.4)  # The count stands still, and still arrives.
    print('  a message for people', file=sys.stderr)
    {ending}
'''


def _child(ending: str = 'pass') -> list[str]:
    return [sys.executable, '-X', 'utf8', '-c', WORK.format(ending=ending)]


@pytest.fixture
def screen(monkeypatch):
    """Setup's transcript with a flow that a real child process reports to, and every row that flow showed."""
    transcript = Transcript()
    shown = []
    with transcript.process_output(), term.lifecycle('Installing', stream=transcript) as flow:
        def draw(event):
            flow.show_elsewhere(event)
            shown.append(flow.nested[-1].event if flow.nested else None)

        transcript.on_progress = draw
        yield transcript, flow, shown


def test_a_child_that_is_asked_shows_its_steps_on_this_screen(screen):
    transcript, flow, shown = screen
    done = run_captured(_child(), screen=transcript, timeout=60)
    transcript.settle()
    assert (done.returncode, done.stdout.strip(), done.stderr) == (0, 'answer', '')
    assert ProgressEvent('Saving a recovery copy', note='search index') in shown
    assert any(event is not None and (event.label, event.done, event.total) == ('Indexing memories', 12, 40) for event in shown)
    # Its row is gone with it, its message stays, and no marked line is left among the messages.
    assert flow.nested == ()
    assert [line.strip() for line in transcript.snapshot() if line] == ['Installing', 'a message for people']


def test_a_child_that_dies_leaves_its_last_step_until_the_next_one_starts(screen):
    transcript, flow, _shown = screen
    done = run_captured(_child('import os; os._exit(3)'), screen=transcript, timeout=60)
    transcript.settle()
    assert done.returncode == 3
    assert flow.nested[-1].event.label == 'Saving a recovery copy'
    flow.show_elsewhere(None)
    assert flow.nested == ()


def test_a_child_that_is_not_asked_writes_nothing_but_its_messages():
    done = run_captured(_child(), timeout=60)
    assert (done.stdout.strip(), done.stderr.strip()) == ('answer', 'a message for people')


def test_a_second_child_is_not_asked_by_the_first():
    """The setting names one screen. A helper that the child starts has its own output, which nobody draws."""
    script = ("import subprocess, sys; from daecore.relay_support.environment import child_environment; "
              f"print({PROGRESS_HANDOFF!r} in child_environment())")
    done = subprocess.run([sys.executable, '-X', 'utf8', '-c', script], capture_output=True, text=True, timeout=60,
                          env={**os.environ, PROGRESS_HANDOFF: '1'}, check=True, **no_window_kwargs())
    assert done.stdout.strip() == 'False'


def test_a_damaged_line_costs_only_itself():
    transcript = Transcript()
    heard = []
    transcript.on_progress = heard.append
    transcript.write(f'before\n{MARK}{{"label":\n{encode(ProgressEvent("Indexing"))}half a message {MARK}null\nafter\n')
    assert heard == [ProgressEvent('Indexing'), None]
    assert [line.strip() for line in transcript.snapshot()] == ['before', 'half a message', 'after']


def test_a_screen_that_fails_never_costs_a_message():
    def gone(_event):
        raise OSError('the terminal is gone')

    transcript = Transcript(gone)
    transcript.write(encode(ProgressEvent('Indexing')) + 'after\n')
    assert [line.strip() for line in transcript.snapshot()] == ['after']
