"""Scratch storage for a walk that outgrows memory. A runtime can supply an encrypted one."""
from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from contextvars import ContextVar

# The runtime supplies encrypted scratch for large walks. Install-time approval has only the standard library.
WINDOW = 1024
_spill = ContextVar('survey_spill', default=None)


@contextmanager
def spill_surveys_with(factory):
    token = _spill.set(factory)
    try:
        yield
    finally:
        _spill.reset(token)


def memory_database(scope):
    conn = sqlite3.connect(':memory:', check_same_thread=False)
    scope.callback(conn.close)
    conn.execute('PRAGMA temp_store=MEMORY')
    return conn


def scratch_database(scope):
    return (_spill.get() or memory_database)(scope)


def spill_factory():
    """What opens the runtime's scratch, or ``None`` where it supplied none."""
    return _spill.get()


__all__ = [
    'WINDOW',
    'memory_database',
    'scratch_database',
    'spill_factory',
    'spill_surveys_with',
]
