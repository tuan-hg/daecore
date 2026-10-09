"""A failure note on stderr can lose itself, never its caller's work or the relay's protocol stream."""
from __future__ import annotations

import sys
from types import SimpleNamespace

import pytest

from daecore.relay_support.diagnostics import stderr_note
from tests._helpers.broken_stream import BROKEN_STREAM_ERRORS, BrokenStream
from tests.relay._support import load_relay


def test_a_note_is_one_line_on_stderr(capsys):
    stderr_note('daecore: watcher retry deferred')

    captured = capsys.readouterr()
    assert captured.err == 'daecore: watcher retry deferred\n'
    assert captured.out == ''


@BROKEN_STREAM_ERRORS
def test_a_closed_or_broken_stderr_loses_only_the_note(monkeypatch, capsys, stream_error):
    monkeypatch.setattr(sys, 'stderr', BrokenStream(stream_error))

    stderr_note('daecore: lost')

    assert capsys.readouterr().out == ''


def test_a_missing_stderr_never_falls_through_to_stdout(monkeypatch, capsys):
    # A windowless process can start with no stderr at all; print(file=None)
    # would write to stdout, which carries the relay's MCP frames.
    monkeypatch.setattr(sys, 'stderr', None)

    stderr_note('daecore: nowhere to report')

    assert capsys.readouterr().out == ''


def test_other_write_failures_still_surface(monkeypatch):
    monkeypatch.setattr(sys, 'stderr', BrokenStream(RuntimeError('a bug in the stream')))

    with pytest.raises(RuntimeError, match='a bug in the stream'):
        stderr_note('daecore: surfaced')


@pytest.mark.parametrize('artifact', [False, True], ids=['source', 'bundle'])
@pytest.mark.parametrize('platform', ['nt', 'posix'])
@pytest.mark.parametrize('stream_state', ['open', 'closed', 'broken-pipe', 'missing'])
def test_parent_exit_cannot_be_lost_to_its_note(
    monkeypatch, capsys, artifact, platform, stream_state,
):
    from daecore.relay_support import transport

    owner = load_relay() if artifact else transport
    exits, starts, waits = [], [], []
    parents = iter([123, 1])
    monkeypatch.setattr(owner, 'os', SimpleNamespace(
        name=platform, getppid=lambda: next(parents), _exit=exits.append,
    ))
    monkeypatch.setattr(owner, 'threading', SimpleNamespace(
        Thread=lambda **kw: SimpleNamespace(start=lambda: starts.append(kw['target'])),
    ))
    kernel = SimpleNamespace(
        OpenProcess=lambda *args: 456,
        WaitForSingleObject=lambda *args: waits.append(args),
    )
    # Only the watchdog's import sees this fake; other ctypes users keep theirs.
    with monkeypatch.context() as patch:
        patch.setitem(sys.modules, 'ctypes', SimpleNamespace(WinDLL=lambda *a, **kw: kernel))
        owner.start_parent_watchdog()
    assert len(starts) == 1
    with monkeypatch.context() as patch:
        if stream_state != 'open':
            error = ValueError('closed') if stream_state == 'closed' else BrokenPipeError('gone')
            patch.setattr(sys, 'stderr', None if stream_state == 'missing' else BrokenStream(error))
        starts[0]()
    assert exits == [0]
    assert waits == ([(456, 0xFFFFFFFF)] if platform == 'nt' else [])
    captured = capsys.readouterr()
    assert captured.out == ''
    assert captured.err == (
        'daecore relay: host process exited; shutting down.\n' if stream_state == 'open' else ''
    )
