"""A stream whose writes fail as a closed or abandoned stderr does."""
from __future__ import annotations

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
