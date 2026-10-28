"""A failure note on stderr can lose itself, never its caller's work or the relay's protocol stream."""
from __future__ import annotations

import contextlib
import io
import json
import os
import runpy
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest

from daecore.relay_support.diagnostics import stderr_note
from tests._helpers.broken_stream import BROKEN_STREAM_ERRORS, BrokenStream, full_stderr_pipe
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


@pytest.mark.parametrize('target', ['string', 'bytes', 'file'])
@pytest.mark.parametrize('size', [4096, 5000])
def test_bounded_notes_keep_or_drop_the_whole_record(tmp_path, target, size):
    with contextlib.ExitStack() as stack:
        if target == 'string':
            stream = io.StringIO()
        elif target == 'bytes':
            stream = io.TextIOWrapper(io.BytesIO(), encoding='utf-8', newline='\n')
        else:
            stream = stack.enter_context((tmp_path / 'note.txt').open('w', encoding='utf-8'))
        message = json.dumps('x' * (size - 2))
        stderr_note(message, bounded=True, stream=stream)
        for worker in threading.enumerate():
            if worker.name == 'daecore-stderr-note':
                worker.join(timeout=2)
                assert not worker.is_alive()
        stream.flush()
        content = (stream.getvalue() if target == 'string' else
                   stream.buffer.getvalue().decode() if target == 'bytes' else
                   (tmp_path / 'note.txt').read_text(encoding='utf-8'))
        assert content == (message + '\n' if size == 4096 else '')
        if content:
            assert json.loads(content) == 'x' * (size - 2)


@pytest.mark.parametrize('stage', ['construct', 'start', 'started-then-failed'])
def test_bounded_note_thread_failure_releases_ownership_for_a_later_note(tmp_path, monkeypatch, stage):
    from daecore.relay_support import diagnostics

    thread = threading.Thread
    start = thread.start

    def fail_construction(*args, **kwargs):
        raise RuntimeError('no thread')

    def fail_start(worker):
        if stage == 'started-then-failed':
            start(worker)
        raise RuntimeError('no thread')

    with (tmp_path / 'notes.txt').open('w', encoding='utf-8') as stream:
        monkeypatch.setattr(sys, 'stderr', stream)
        with monkeypatch.context() as fault:
            if stage == 'construct':
                fault.setattr(diagnostics.threading, 'Thread', fail_construction)
            else:
                fault.setattr(diagnostics.threading.Thread, 'start', fail_start)
            stderr_note('lost optional note', bounded=True)
        # Wait for the real partially started writer, if any, without changing
        # its ownership or pretending that the thread finished.
        for worker in threading.enumerate():
            if worker.name == 'daecore-stderr-note':
                worker.join(timeout=2)
                assert not worker.is_alive()
        stderr_note('recovered', bounded=True)
    assert (tmp_path / 'notes.txt').read_text(encoding='utf-8').endswith('recovered\n')


@pytest.mark.ci
@pytest.mark.parametrize('artifact', [False, True], ids=['source', 'bundle'])
@pytest.mark.parametrize('stage', ['worker', 'bootstrap'])
def test_bounded_note_close_failure_allows_a_later_note(tmp_path, monkeypatch, artifact, stage):
    from daecore.relay_support import diagnostics

    # Fresh globals isolate a stranded lock in the failing implementation.
    note = (load_relay().stderr_note if artifact else
            runpy.run_path(diagnostics.__file__)['stderr_note'])
    close, start = os.close, threading.Thread.start
    workers, failures, closed = [], [], []

    def fail_close(descriptor):
        close(descriptor)
        closed.append(descriptor)
        raise OSError('descriptor close failed')

    def start_writer(worker):
        workers.append(worker)
        start(worker)
        if stage == 'bootstrap':
            raise RuntimeError('thread bootstrap failed after starting')

    path = tmp_path / 'notes.txt'
    with path.open('w', encoding='utf-8') as stream:
        with monkeypatch.context() as fault:
            fault.setattr(os, 'close', fail_close)
            fault.setattr(threading.Thread, 'start', start_writer)
            fault.setattr(threading, 'excepthook', lambda args: failures.append(args.exc_value))
            try:
                note('optional first note', bounded=True, stream=stream)
            except OSError as exc:
                failures.append(exc)
            for worker in workers:
                worker.join(timeout=2)
                assert not worker.is_alive()
        assert len(closed) == 1
        note('recovered', bounded=True, stream=stream)
        for worker in threading.enumerate():
            if worker.name == 'daecore-stderr-note':
                worker.join(timeout=2)
                assert not worker.is_alive()
    assert path.read_text(encoding='utf-8').endswith('recovered\n')
    assert not failures


def test_interrupted_note_bootstrap_cannot_write_to_a_reused_descriptor(tmp_path, monkeypatch):
    from daecore.relay_support import diagnostics

    thread = threading.Thread
    entered, release = threading.Event(), threading.Event()
    workers, descriptors = [], []
    duplicate = os.dup
    failure = KeyboardInterrupt('interrupted before the note worker had an identity')

    class InterruptedThread(thread):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            if self.name == 'daecore-stderr-note':
                workers.append(self)
                self._started.wait = self.interrupted_wait

        def interrupted_wait(self, *_args, **_kwargs):
            assert entered.wait(5)
            raise failure

        def _set_ident(self):
            if self.name == 'daecore-stderr-note':
                entered.set()
                assert release.wait(5)
            super()._set_ident()

    def duplicated(descriptor):
        result = duplicate(descriptor)
        descriptors.append(result)
        return result

    with (tmp_path / 'notes.txt').open('w', encoding='utf-8') as stream:
        monkeypatch.setattr(sys, 'stderr', stream)
        reused = None
        try:
            with monkeypatch.context() as fault:
                fault.setattr(diagnostics.threading, 'Thread', InterruptedThread)
                fault.setattr(diagnostics.os, 'dup', duplicated)
                with pytest.raises(KeyboardInterrupt) as caught:
                    stderr_note('must not reach a reused descriptor', bounded=True)
            assert caught.value is failure
            # Reuse the actual closed descriptor before the late thread starts.
            reused = os.open(tmp_path / 'unrelated.txt', os.O_CREAT | os.O_WRONLY, 0o600)
            assert reused == descriptors[0]
            release.set()
            for worker in workers:
                assert threading.Event.wait(worker._started, 5)
                thread.join(worker, 5)
                assert not worker.is_alive()
            os.write(reused, b'untouched')
            stderr_note('recovered', bounded=True)
        finally:
            release.set()
            for worker in workers:
                assert threading.Event.wait(worker._started, 5)
                thread.join(worker, 5)
            if reused is not None:
                os.close(reused)
    assert (tmp_path / 'unrelated.txt').read_bytes() == b'untouched'
    assert (tmp_path / 'notes.txt').read_text(encoding='utf-8') == 'recovered\n'


@pytest.mark.parametrize('artifact', [False, True], ids=['source', 'bundle'])
@pytest.mark.parametrize('platform', ['nt', 'posix'])
@pytest.mark.parametrize('stream_state', ['open', 'closed', 'broken-pipe', 'missing', 'full-pipe'])
def test_parent_exit_cannot_be_lost_to_its_note(
    monkeypatch, capsys, artifact, platform, stream_state,
):
    from daecore.relay_support import transport

    owner = load_relay() if artifact else transport
    exits, starts, waits = [], [], []
    parents = iter([123, 1])
    monkeypatch.setattr(owner, 'os', SimpleNamespace(**(vars(os) | {
        'name': platform, 'getppid': lambda: next(parents), '_exit': exits.append,
    })))
    monkeypatch.setattr(owner, 'threading', SimpleNamespace(**(vars(threading) | {
        'Thread': lambda **kw: (
            SimpleNamespace(start=lambda: starts.append(kw['target']))
            if kw['name'] == 'daecore-relay-parent-watchdog' else threading.Thread(**kw)
        ),
    })))
    kernel = SimpleNamespace(
        OpenProcess=lambda *args: 456,
        WaitForSingleObject=lambda *args: waits.append(args),
    )
    # Only the watchdog's import sees this fake; other ctypes users keep theirs.
    with monkeypatch.context() as patch:
        patch.setitem(sys.modules, 'ctypes', SimpleNamespace(WinDLL=lambda *a, **kw: kernel))
        owner.start_parent_watchdog()
    assert len(starts) == 1
    with ThreadPoolExecutor(max_workers=1) as worker:
        with full_stderr_pipe(monkeypatch) if stream_state == 'full-pipe' else contextlib.nullcontext():
            with monkeypatch.context() as patch:
                if stream_state not in ('open', 'full-pipe'):
                    error = ValueError('closed') if stream_state == 'closed' else BrokenPipeError('gone')
                    patch.setattr(sys, 'stderr', None if stream_state == 'missing' else BrokenStream(error))
                worker.submit(starts[0]).result(timeout=1)
    assert exits == [0]
    assert waits == ([(456, 0xFFFFFFFF)] if platform == 'nt' else [])
    captured = capsys.readouterr()
    assert captured.out == ''
    assert captured.err == (
        'daecore relay: host process exited; shutting down.\n' if stream_state == 'open' else ''
    )


@pytest.mark.parametrize('artifact', [False, True], ids=['source', 'bundle'])
def test_full_pipe_cannot_deadlock_interpreter_exit_or_grow_note_workers(artifact):
    from daecore.relay_support.spawn_broker import relay_artifact_path

    load = (
        f"import runpy; note = runpy.run_path({str(relay_artifact_path())!r})['stderr_note']"
        if artifact else 'from daecore.relay_support.diagnostics import stderr_note as note'
    )
    script = load + '''
import json, os, sys, threading, time
fd = sys.stderr.fileno()
os.set_blocking(fd, False)
while True:
    try: os.write(fd, b'x' * 1024)
    except BlockingIOError: break
os.set_blocking(fd, True)
started = time.perf_counter()
for _ in range(50): note('optional shutdown detail', bounded=True)
print(json.dumps({'seconds': time.perf_counter() - started,
                  'writers': sum(t.name == 'daecore-stderr-note' for t in threading.enumerate())}), flush=True)
sys.exit(2)
'''
    child = subprocess.Popen(
        [getattr(sys, '_base_executable', sys.executable), '-c', script],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        creationflags=subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0,
    )
    try:
        # communicate() would drain the pipe and conceal the shutdown defect.
        assert child.wait(timeout=5) == 2
        stdout, stderr = child.communicate(timeout=2)
        result = json.loads(stdout)
        assert result['seconds'] < 1
        assert result['writers'] == 1
        assert stderr and set(stderr) == {ord('x')}
    finally:
        if child.poll() is None:
            child.kill()
        child.communicate(timeout=5)
