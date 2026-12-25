"""The install screen and the launcher's loader draw as ``daecore.term`` does, without it.

Both run before a release's renderer exists: the install screen in the handover file, on
whichever Python a launcher has, and the loader in the launcher itself. Each keeps its own
copy of the terminal package's look; these tests keep the copies equal to it.
"""
from __future__ import annotations

import ast
import importlib.util
import json
import os
import re
import sys
import time
from itertools import product
from pathlib import Path

import pytest

import _daecore_entry as launcher
from daecore import term
from daecore.term import capabilities, formatting, loader, rendering
from tests.term.streams import ColorTTY, Plain, PlainTTY, Utf8Pipe

# The handover file runs by path on a launcher's Python, so it is loaded the same way here.
_SPEC = importlib.util.spec_from_file_location(
    'install_screen_under_test', Path(rendering.__file__).parents[1] / '_handover.py')
install = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(install)

_TIME = re.compile(r'\d+m \d{2}s|\d+(?:\.\d)?s')


def _timed(text: str, elapsed: str, stream) -> str:
    """A time beside its words, dim after a dot, from the terminal package's public pieces."""
    return text + capabilities.style(f' {capabilities.glyph("·", stream)} {elapsed}', 'dim', stream=stream)


def _shipped(module, name: str):
    """A constant as the module's source sets it; the test suite shortens some for speed."""
    tree = ast.parse(Path(module.__file__).read_text(encoding='utf-8'))
    return next(ast.literal_eval(node.value) for node in tree.body
                if isinstance(node, ast.Assign) and any(getattr(t, 'id', None) == name for t in node.targets))


@pytest.fixture
def frozen(monkeypatch):
    """The install code's clock, set by the test."""
    clock = {'now': 1000.0}
    monkeypatch.setattr(install.time, 'time', lambda: clock['now'])
    return clock


@pytest.fixture(params=['colour', 'pipe', 'legacy'])
def stream(request, monkeypatch):
    monkeypatch.delenv('NO_COLOR', raising=False)
    if request.param == 'colour':
        monkeypatch.setenv('FORCE_COLOR', '1')
        return ColorTTY()
    monkeypatch.delenv('FORCE_COLOR', raising=False)
    return Utf8Pipe() if request.param == 'pipe' else Plain()


def test_the_copies_keep_the_terminal_packages_timing_frames_and_words():
    delay = _shipped(loader, 'DELAY')
    assert (install.DELAY, install.FRAME_SECONDS, install.LABEL_COLUMN) == (
        delay, loader.FRAME_SECONDS, loader.LABEL_COLUMN)
    assert (launcher.Loader.DELAY, launcher.Loader.FRAME_SECONDS) == (delay, loader.FRAME_SECONDS)
    assert install._FRAMES == launcher.Loader.FRAMES == loader._DIAMOND
    assert install._ASCII.items() <= capabilities._ASCII.items()
    assert install._CODES.items() <= capabilities._CODES.items()
    for seconds in (0.04, 4.25, 9.94, 9.96, 23.4, 59.97, 64.4, 3600.0):
        assert install.fmt_secs(seconds) == formatting.fmt_secs(seconds)
        assert install.fmt_clock(seconds) == formatting.fmt_clock(seconds)
    for value in ('0.3.1', 'v0.3.1'):
        assert install.version(value) == formatting.version(value)


def test_the_title_and_a_settled_row_match_the_terminal_package(stream, frozen):
    screen = install.Screen(stream)
    screen.title('Updating to v0.3.1')
    screen._step = ('Installing', frozen['now'])
    frozen['now'] += 64.4
    screen.done('Installed')

    expected = type(stream)()
    expected.write(capabilities.style('Updating to v0.3.1', 'bold', stream=expected) + '\n')
    term.step('ok', 'Installed', elapsed='1m 04s', persistent=True, stream=expected)
    assert stream.getvalue() == expected.getvalue()


@pytest.mark.parametrize('columns', [44, 120], ids=['reason-beneath', 'reason-beside'])
def test_a_problem_and_its_verdict_match_the_terminal_package(stream, frozen, monkeypatch, columns):
    monkeypatch.setenv('COLUMNS', str(columns))
    monkeypatch.setattr(install, '_width', lambda _stream: columns - 2)
    screen = install.Screen(Plain(), errors=stream, titled=True)
    screen._step = ('Installing', frozen['now'] + 3)
    frozen['now'] += 12.0
    screen.failed({'mode': 'update', 'argv': ['update']}, 'error: no route', server='pypi.org')

    expected = type(stream)()
    term.step('fail', 'New version not downloaded', elapsed='9.0s', detail='pypi.org could not be reached',
              fix='check the internet connection, then run `daecore update`', stream=expected)
    verdict = _timed(rendering.verdict_line('failed', 'Update failed', expected), '12s', expected)
    expected.write(f'\n{verdict}\n  {capabilities.style("Nothing changed", "dim", stream=expected)}\n')
    assert stream.getvalue() == expected.getvalue()


def test_the_launcher_tells_a_failure_as_the_install_screen_does(stream, frozen):
    """The launcher never imports the package, so it keeps a copy of the words and of the row."""
    reasons = ((_REFUSED, None), ('uv is missing', 'reinstall the Daecore command'),
               ('error: No solution found\nhint: try a pre-release', None))
    for (mode, argv), (reason, fix) in product((('update', ['update', '--source', 'C:/my tree']), ('provision', ['setup'])),
                                               reasons):
        theirs, ours = type(stream)(), type(stream)()
        screen = install.Screen(Plain(), errors=theirs)
        screen._step = ('Checking for updates', frozen['now'])
        frozen['now'] += 3.2
        screen.failed({'mode': mode, 'argv': argv}, reason, server=install.unreachable_server(reason), fix=fix)
        ours.write(launcher.staging_failure(mode, argv, (reason, fix), seconds=3.2, stream=ours))
        assert ours.getvalue() == theirs.getvalue()


def _set_width(monkeypatch, stream, columns: int) -> None:
    """A terminal this wide, for the terminal package and for the launcher, which asks the system."""
    monkeypatch.setenv('COLUMNS', str(columns))
    monkeypatch.setattr(os, 'get_terminal_size', lambda *_fd: os.terminal_size((columns, 24)))
    stream.fileno = lambda: 1


@pytest.mark.parametrize('columns', [44, 72, 120])
@pytest.mark.parametrize(('kind', 'detail', 'fix'), [
    ('info', 'removed once this command exits; if it stays, run `uv tool uninstall daecore`', None),
    ('warn', None, 'uv tool uninstall daecore'),
    ('fail', 'its files are in use', 'close any program using it, then run `daecore uninstall` again'),
    ('fail', 'its files are in use', 'daecore uninstall'),
])
def test_the_launcher_draws_a_row_as_the_terminal_package_does(stream, monkeypatch, columns, kind, detail, fix):
    _set_width(monkeypatch, stream, columns)
    stream.write(launcher.result_row(kind, 'Program files remain', detail, stream=stream, fix=fix))

    expected = type(stream)()
    term.step(kind, 'Program files remain', detail=detail, persistent=True, fix=fix, stream=expected)
    assert stream.getvalue() == expected.getvalue()


@pytest.mark.parametrize('columns', [44, 120])
@pytest.mark.parametrize(('removed', 'purge', 'status', 'title', 'detail'), [
    (True, False, 'complete', 'Removed from this device', 'only your encrypted memory remains in this folder'),
    (True, True, 'complete', 'Removed from this device', 'Daecore home and memory removed'),
    (False, False, 'failed', 'Uninstall did not finish',
     'everything else was removed; your encrypted memory is still in this folder'),
    (False, True, 'failed', 'Uninstall did not finish', 'everything else was removed'),
])
def test_the_launcher_ends_an_uninstall_as_a_flow_ends(
        stream, monkeypatch, columns, removed, purge, status, title, detail):
    from daecore.term.verdicts import Verdict

    _set_width(monkeypatch, stream, columns)
    stream.write(launcher.uninstall_verdict(removed, purge=purge, seconds=64.4, stream=stream))

    expected = type(stream)()
    verdict = Verdict(status, '1m 04s', title=title, detail=detail)
    expected.write('\n'.join(['', *verdict.lines(expected, beside=False)]) + '\n')
    assert stream.getvalue() == expected.getvalue()


# What uv 0.13 prints for a closed port, for a name that does not exist and for a Python it cannot download.
_REFUSED = '''Using Python 3.14.10 environment at: venv
error: Request failed after 1 retry in 5.3s
  cause: Failed to fetch: http://127.0.0.1:9/simple/onnxruntime/
  cause: error sending request for url (http://127.0.0.1:9/simple/onnxruntime/)
  cause: client error (Connect)
  cause: tcp connect error
  cause: No connection could be made because the target machine actively refused it. (os error 10061)
'''
_NO_SUCH_NAME = '''error: Request failed after 1 retry in 1.3s
  cause: Failed to fetch: https://nonexistent.invalid/simple/onnxruntime/
  cause: error sending request for url (https://nonexistent.invalid/simple/onnxruntime/)
  cause: client error (Connect)
  cause: dns error
  cause: No such host is known. (os error 11001)
'''
_NO_PYTHON = '''error: Failed to install cpython-3.13.1-windows-x86_64-none
  cause: Request failed after 1 retry in 5.1s
  cause: Failed to download `http://127.0.0.1:9/20250115/cpython-3.13.1.tar.gz`
  cause: error sending request for url (http://127.0.0.1:9/20250115/cpython-3.13.1.tar.gz)
'''


@pytest.mark.parametrize(('output', 'server'), [
    (_REFUSED, '127.0.0.1'),
    (_NO_SUCH_NAME, 'nonexistent.invalid'),
    (_NO_PYTHON, '127.0.0.1'),
    # An index address can carry a password, which never reaches the screen.
    ('error: Failed to fetch: `https://me:secret@index.example/simple/x/`\n  Caused by: operation timed out', 'index.example'),
    ('  × Failed to download `x`\n  ├─▶ Failed to fetch: `https://files.pythonhosted.org/x.whl`\n  ╰─▶ connection reset',
     'files.pythonhosted.org'),
    ('error: operation timed out', 'the package index'),
    # A server that answered, whatever it answered, was reached.
    ('error: HTTP status client error (404 Not Found) for url (https://pypi.org/simple/x/)', None),
    ('error: No solution found when resolving dependencies', None),
    ('warning: error sending request for url (https://mirror.example/simple/)\nerror: Hash mismatch for `x`', None),
    ('', None),
])
def test_a_lost_connection_is_told_from_what_uv_prints(output, server):
    assert install.unreachable_server(output) == launcher.unreachable_server(output) == server


def test_cancelling_reads_as_every_other_cancelled_command(stream, frozen):
    install.Screen(Plain(), errors=stream).cancelled('nothing changed')
    expected = type(stream)()
    with term.command_timing():
        term.cancelled('nothing changed', stream=expected)
    assert _TIME.sub('<t>', stream.getvalue()) == _TIME.sub('<t>', expected.getvalue())

    late = launcher.Loader('Checking for updates', stream=Plain())
    assert _TIME.sub('<t>', late.cancel_line('nothing changed', stream)) == _TIME.sub('<t>', expected.getvalue())


def test_the_loader_row_matches_the_terminal_package(monkeypatch, frozen):
    monkeypatch.setenv('FORCE_COLOR', '1')
    monkeypatch.delenv('NO_COLOR', raising=False)
    stream = ColorTTY()
    started = frozen['now']
    screen = install.Screen(stream, started=started)
    screen._step = ('Installing v0.3.1', started)
    gate = launcher.Loader('Checking for updates', stream=stream)
    gate.started = started

    for elapsed in (1.0, 1.2, 9.96, 41.25, 59.97, 64.4):
        now = started + elapsed
        for label, row in (('Installing v0.3.1', screen._row(now)), ('Checking for updates', gate._row(now))):
            body = _timed(loader.working(label), formatting.fmt_clock(elapsed), stream)
            frame = capabilities.style(loader.frame(elapsed - _shipped(loader, 'DELAY'), stream), 'bold', stream=stream)
            assert row == loader.lead(stream) + frame + ' ' + body


def _wait_for(predicate, seconds: float = 2.0) -> bool:
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.01)
    return predicate()


def test_a_pipe_gets_the_rows_that_stay_and_no_loader(monkeypatch):
    monkeypatch.setattr(install, 'DELAY', 0.0)
    stream = Utf8Pipe()
    screen = install.Screen(stream)
    screen.title('Setting up home')
    screen.work('Installing v0.3.0')
    time.sleep(0.05)
    screen.done('Installed v0.3.0')
    assert re.fullmatch(r'Setting up home\n    Installed v0\.3\.0 · \d+\.\ds\n', stream.getvalue())


def test_a_terminal_without_animation_gets_one_line_for_a_step_past_its_first_second(monkeypatch):
    monkeypatch.setattr(install, 'DELAY', 0.05)
    stream = PlainTTY()
    screen = install.Screen(stream)
    screen.work('Installing v0.3.0')
    assert _wait_for(lambda: stream.getvalue() == '    Installing v0.3.0...\n')
    screen.work('Checking quickly')
    screen.clear()
    time.sleep(0.1)
    assert stream.getvalue() == '    Installing v0.3.0...\n', 'a step that ends sooner leaves no line'


def test_a_colour_terminal_animates_one_row_and_clears_it(monkeypatch):
    monkeypatch.setenv('FORCE_COLOR', '1')
    monkeypatch.delenv('NO_COLOR', raising=False)
    monkeypatch.setattr(install, 'DELAY', 0.0)
    stream = ColorTTY()
    screen = install.Screen(stream)
    screen.work('Installing v0.3.1')
    assert _wait_for(lambda: stream.getvalue().count('\r') >= 2)
    screen.clear()
    drawn = stream.getvalue()
    assert drawn.startswith('\r') and drawn.endswith('\r\x1b[K') and 'Installing v0.3.1...' in drawn
    assert '\n' not in drawn, 'the loader repaints one row in place'


def test_the_launchers_step_keeps_its_clock_and_its_line_across_the_handover(monkeypatch, frozen):
    monkeypatch.setattr(install, 'DELAY', 0.0)
    stream = PlainTTY()
    gate = launcher.Loader('Checking for updates', stream=stream)
    gate.started, gate.written = frozen['now'] - 5, True
    state = json.loads(json.dumps(gate.state()))

    screen = install.Screen.resume(state)
    screen.stream = stream
    screen.plain_tty = True
    screen.work('Checking for updates')
    time.sleep(0.05)
    assert stream.getvalue() == '', 'the launcher already wrote this step\'s line'
    assert screen._step == ('Checking for updates', frozen['now'] - 5)
    screen.work('Installing v0.3.1')
    assert screen._step[1] == frozen['now'], 'a new step starts its own clock'
    screen.clear()


def test_the_handovers_step_keeps_its_clock_and_its_line_in_the_install_stage(monkeypatch, frozen):
    """First run shows Installing from the handover on; the install stage continues that row."""
    monkeypatch.setattr(install, 'DELAY', 0.0)
    monkeypatch.setenv('NO_COLOR', '1')
    stream = PlainTTY()
    handover = install.Screen(stream, started=frozen['now'] - 10)
    handover.title('Setting up home')
    handover.work('Installing')
    assert _wait_for(lambda: stream.getvalue() == 'Setting up home\n    Installing...\n')
    state = json.loads(json.dumps(handover.state()))
    handover.clear()

    frozen['now'] += 4
    stage = install.Screen.resume(state)
    stage.stream = stream
    stage.plain_tty = True
    stage.title('Setting up home')
    stage.work('Installing')
    time.sleep(0.05)
    stage.done('Installed')
    assert re.fullmatch(r'Setting up home\n    Installing\.\.\.\n    Installed (·|-) 4\.0s\n', stream.getvalue()), \
        'one title, one line for the step, and its time from the handover on'


class _NarrowTTY(ColorTTY):
    def fileno(self) -> int:
        return 1


def test_a_narrow_terminal_gets_the_loader_row_cut_to_fit(monkeypatch, frozen):
    """A row the terminal wraps cannot be repainted in place: its first part would stay behind."""
    monkeypatch.setenv('FORCE_COLOR', '1')
    monkeypatch.delenv('NO_COLOR', raising=False)
    monkeypatch.setattr(install.os, 'get_terminal_size', lambda _descriptor: install.os.terminal_size((30, 24)))
    stream = _NarrowTTY()
    started = frozen['now']
    screen = install.Screen(stream, started=started)
    screen._step = ('Checking for updates', started)
    gate = launcher.Loader('Checking for updates', stream=stream)
    gate.started = started
    now = started + 64.4
    assert gate._row(now) == screen._row(now)
    assert len(gate._row(now)) <= 28


def test_the_launcher_loader_shows_nothing_on_a_pipe_and_one_line_without_animation(monkeypatch):
    monkeypatch.delenv('FORCE_COLOR', raising=False)
    monkeypatch.setattr(launcher.Loader, 'DELAY', 0.02)
    piped = Utf8Pipe()
    with launcher.Loader('Checking for updates', stream=piped) as gate:
        time.sleep(0.08)
    assert piped.getvalue() == '' and gate.state()['written'] is False

    plain = PlainTTY()
    with launcher.Loader('Checking for updates', stream=plain) as gate:
        assert _wait_for(lambda: plain.getvalue() != '')
    assert plain.getvalue() == '    Checking for updates...\n' and gate.state()['written'] is True


def test_the_launcher_loader_clears_its_row_when_the_install_code_takes_over(monkeypatch):
    monkeypatch.setenv('FORCE_COLOR', '1')
    monkeypatch.delenv('NO_COLOR', raising=False)
    monkeypatch.setattr(launcher.Loader, 'DELAY', 0.0)
    stream = ColorTTY()
    with launcher.Loader('Checking for updates', stream=stream):
        assert _wait_for(lambda: 'Checking for updates...' in stream.getvalue())
    assert stream.getvalue().endswith('\r\x1b[K') and '\n' not in stream.getvalue()


def test_the_new_versions_first_titled_flow_continues_the_install_screen(capsys):
    started = term.continue_screen(json.dumps({'started': time.time() - 5}))
    assert started is not None and time.monotonic() - started == pytest.approx(5, abs=1)
    try:
        with term.lifecycle('Updating to v0.3.1', stream=sys.stderr):
            pass
        with term.lifecycle('Updating to v0.3.1', stream=sys.stdout) as flow:
            assert time.monotonic() - flow._t0 == pytest.approx(5, abs=1)
        with term.lifecycle('A later flow', stream=sys.stdout):
            pass
    finally:
        term.continue_screen(None)
    captured = capsys.readouterr()
    assert 'Updating to v0.3.1' in captured.err, 'only stdout continues the install screen'
    assert 'Updating to v0.3.1' not in captured.out and 'A later flow' in captured.out


@pytest.mark.parametrize('handoff', [None, '', 'not json', '{}', '{"started": "soon"}', 'future', 'days old'])
def test_an_unreadable_handoff_opens_a_new_screen(handoff, capsys):
    offsets = {'future': 600, 'days old': -3 * 86400}
    if handoff in offsets:
        handoff = json.dumps({'started': time.time() + offsets[handoff]})
    assert term.continue_screen(handoff) is None
    with term.lifecycle('Updating to v0.3.1', stream=sys.stdout):
        pass
    assert 'Updating to v0.3.1' in capsys.readouterr().out


def test_drawing_never_fails_the_install():
    class Broken(ColorTTY):
        def write(self, _text):
            raise OSError('the console went away')

    # A console that vanished loses the words; the install carries on.
    screen = install.Screen(Broken(), errors=Broken())
    screen.title('Updating to v0.3.1')
    screen.done('Installed')
    screen.failed({'mode': 'update', 'argv': ['update']}, 'no route')
    assert screen.titled
