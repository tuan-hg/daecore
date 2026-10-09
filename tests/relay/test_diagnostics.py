"""A failure note on stderr can lose itself, never its caller's work or the relay's protocol stream."""
from __future__ import annotations

import sys

import pytest

from daecore.relay_support.diagnostics import stderr_note
from tests._helpers.broken_stream import BROKEN_STREAM_ERRORS, BrokenStream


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
