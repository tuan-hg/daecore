"""Failure notes on stderr that cannot fail the code reporting them.

Long-lived processes (the daemon, its background workers and the stdio relay) report a failure on stderr while
they handle it. A closed or broken stderr, or none at all in a windowless process, loses only the note: that
failure never reaches the handler, and the note never falls through to stdout, which carries the relay's protocol.
Ordinary notes still raise other stream failures because they mark bugs. Lifecycle callers opt into a bounded,
lossy raw write so even a full pipe cannot delay cleanup. Like every relay source module this imports only the
standard library; ``scripts/relay_bundle.py`` inlines it into the published relay first.
"""
from __future__ import annotations

import contextlib
import contextvars
import io
import os
import sys
import threading

_NOTES_SUPPRESSED = contextvars.ContextVar('daecore_notes_suppressed', default=False)
_NOTE_WRITER = threading.Lock()


def exception_reason(exc: BaseException) -> str:
    """An exception's own words for a note or problem, never its class name:
    the system's text for an OS error, else the message."""
    return (getattr(exc, 'strerror', None) or ' '.join(str(exc).split())
            or 'no further detail was reported')


def exception_diagnostic(exc: BaseException) -> str:
    """Class name and message, for logs only; notes people read use
    :func:`exception_reason`."""
    return f'{type(exc).__name__}: {exc}'


@contextlib.contextmanager
def suppress_notes():
    """Keep read-only work from appending diagnostics to redirected stderr."""
    token = _NOTES_SUPPRESSED.set(True)
    try:
        yield
    finally:
        _NOTES_SUPPRESSED.reset(token)


def stderr_note(message: str, *, bounded: bool = False, stream=None) -> None:
    """Write a note; lifecycle callers may spend at most 50 ms waiting on I/O.

    Bounded notes keep only one outstanding raw write, dropping further notes
    while it is blocked. They never hold Python's buffered stderr lock, so a
    full pipe cannot also deadlock interpreter shutdown. Diagnostic text is
    limited to 4096 characters; oversized notes are dropped whole to preserve
    structured records. Unsupported streams lose only the optional note.
    """
    stream = sys.stderr if stream is None else stream
    if stream is None or _NOTES_SUPPRESSED.get():
        return
    if bounded and len(message) > 4096:
        return
    if bounded and not (
        isinstance(stream, io.StringIO) or isinstance(getattr(stream, 'buffer', None), io.BytesIO)
    ):
        _bounded_note(stream, message)
        return
    with contextlib.suppress(OSError, ValueError):
        print(message, file=stream)


def _bounded_note(stream, message: str) -> None:
    if not _NOTE_WRITER.acquire(blocking=False):
        return
    descriptor = None
    ready = None
    try:
        ready = threading.Event()
        descriptor = os.dup(stream.fileno())
        content = (message + '\n').encode(stream.encoding or 'utf-8', errors='backslashreplace')
        finished = threading.Event()

        def write() -> None:
            ready.wait()
            if descriptor is None:
                return
            try:
                with contextlib.suppress(OSError):
                    os.write(descriptor, content)
            finally:
                try:
                    with contextlib.suppress(OSError):
                        os.close(descriptor)
                finally:
                    _NOTE_WRITER.release()
                    finished.set()

        worker = threading.Thread(target=write, name='daecore-stderr-note', daemon=True)
        worker.start()
    except BaseException as exc:
        # No descriptor reaches the worker until start has returned. Even an
        # interrupted bootstrap can later wake safely without touching a
        # closed/reused descriptor or releasing a subsequent writer's lock.
        closing, descriptor = descriptor, None
        try:
            if closing is not None:
                with contextlib.suppress(OSError):
                    os.close(closing)
        finally:
            _NOTE_WRITER.release()
        if isinstance(exc, AttributeError | OSError | ValueError | RuntimeError):
            return
        raise
    finally:
        if ready is not None:
            ready.set()
    finished.wait(0.05)
