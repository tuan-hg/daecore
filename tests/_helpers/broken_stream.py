"""A stream whose writes fail as a closed or abandoned stderr does."""
from __future__ import annotations

import contextlib
import io
import os
import sys

import pytest

BROKEN_STREAM_ERRORS = pytest.mark.parametrize(
    'stream_error',
    [ValueError('I/O operation on closed file'), BrokenPipeError('the reader went away')],
    ids=['closed', 'broken-pipe'],
)


class BrokenStream:
    def __init__(self, error: BaseException):
        self.error = error

    def write(self, _text):
        raise self.error

    def flush(self):
        raise self.error


@contextlib.contextmanager
def full_stderr_pipe(monkeypatch):
    """A real blocking OS pipe, filled before the caller emits its warning."""
    reader, writer = os.pipe()
    stream = io.TextIOWrapper(io.FileIO(writer, 'w', closefd=False), encoding='utf-8', write_through=True)
    try:
        os.set_blocking(writer, False)
        while True:
            try:
                os.write(writer, b'x' * 1024)
            except BlockingIOError:
                break
        os.set_blocking(writer, True)
        with monkeypatch.context() as patch:
            patch.setattr(sys, 'stderr', stream)
            yield
    finally:
        # Closing the reader also releases a regression's blocked writer.
        os.close(reader)
        stream.close()
        os.close(writer)
