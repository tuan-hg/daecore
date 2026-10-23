"""Bounded, content-free MCP counters, recorded once at the audit boundary.

Lifetime counters are independent of rotating logs. Recent rows retain exact
timestamps for 24 hours, capped at 100,000 calls with explicit coverage loss.
No log replay, payloads, session identities, or model attribution live here.
"""
from __future__ import annotations

import math
import os
import sqlite3
import stat
import statistics
import threading
import time
from contextlib import closing
from pathlib import Path

from daecore import exception_text, path_lock
from daecore.relay_support.diagnostics import stderr_note

FILENAME = 'tool-usage.sqlite3'
RECENT_LIMIT = 100_000
_WINDOW = 86400
_NAMES_PER_DIMENSION = 64
_ERROR_GROUP_LIMIT = 5
_SCHEMA_VERSION = 3
_SCHEMA = f'''
CREATE TABLE tracking (started REAL NOT NULL, evicted_through REAL);
CREATE TABLE totals (
    dimension TEXT NOT NULL, name TEXT NOT NULL, calls INTEGER NOT NULL,
    duration_ms REAL NOT NULL, PRIMARY KEY (dimension, name)
);
CREATE TABLE recent (
    id INTEGER PRIMARY KEY, at REAL NOT NULL, tool TEXT NOT NULL, duration_ms REAL NOT NULL, outcome TEXT, code TEXT
);
CREATE INDEX recent_at ON recent(at);
PRAGMA user_version = {_SCHEMA_VERSION};
'''
# One writer connection per process: reopening the files on every call made
# Windows rescan them, and WAL with NORMAL sync skips a disk flush per call.
# Losing the last few counts in a power failure is acceptable for telemetry.
_WRITER_LOCK = threading.Lock()
_writer: tuple[Path, sqlite3.Connection] | None = None


def _require_plain_database(path: Path) -> None:
    """Counters live in this home's own file, never one reached through a link."""
    try:
        info = os.lstat(path)
    except FileNotFoundError:
        return
    if (not stat.S_ISREG(info.st_mode) or info.st_nlink != 1
            or getattr(info, 'st_file_attributes', 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT):
        raise OSError(f'tool usage database is linked or not a regular file: {path}')


def record_usage(home: Path, row: dict) -> None:
    """Called under diagnostic write admission, only after an audit row appends.

    A call is counted once, including refused calls and explicit client retries.
    One SQLite transaction publishes its lifetime and recent counts together.
    Lock contention, disk failure or damaged state never changes the tool reply.
    """
    global _writer
    try:
        duration = float(row['duration_ms'])
        if not math.isfinite(duration) or duration < 0:
            raise ValueError('invalid processing time')
    except (KeyError, TypeError, ValueError) as exc:
        _not_recorded(exc)
        return
    # The caller is a tool reply: a stalled earlier write costs it this
    # call's counts, never more than the serving wait.
    if not _WRITER_LOCK.acquire(timeout=path_lock.SERVING_LOCK_TIMEOUT_SECONDS):
        _not_recorded(TimeoutError('an earlier call is still writing the counts'))
        return
    try:
        _record(_connection(home / FILENAME), row, duration)
    except (OSError, sqlite3.Error, KeyError, TypeError, ValueError) as exc:
        if _writer is not None:
            # Reopen next time rather than reuse a connection in an unknown state.
            with closing(_writer[1]):
                _writer = None
        _not_recorded(exc)
    finally:
        _WRITER_LOCK.release()


def _not_recorded(exc: BaseException) -> None:
    """The audit row stands; only its counts are lost, which health's fault window shows."""
    from daecore.observability.rolling import FAULTS

    stderr_note(f'daecore tool usage: recording unavailable ({exception_text.reason(exc)})', bounded=True)
    FAULTS.record('usage:not_recorded')


def _connection(path: Path) -> sqlite3.Connection:
    global _writer
    if _writer is not None and _writer[0] == path:
        return _writer[1]
    if _writer is not None:
        with closing(_writer[1]):
            _writer = None
    _require_plain_database(path)
    conn = sqlite3.connect(path, timeout=0.05, check_same_thread=False)
    try:
        conn.execute('PRAGMA journal_mode=WAL')
        conn.execute('PRAGMA synchronous=NORMAL')
    except BaseException:
        conn.close()
        raise
    _writer = (path, conn)
    return conn


def _record(conn: sqlite3.Connection, row: dict, duration: float) -> None:
    """One transaction publishes the lifetime and recent counts together."""
    now = time.time()
    conn.execute('BEGIN IMMEDIATE')
    try:
        version = conn.execute('PRAGMA user_version').fetchone()[0]
        if version == 0 and not conn.execute('SELECT name FROM sqlite_master').fetchone():
            # executescript commits an open transaction: execute each DDL
            # separately so interruption cannot publish a partial schema.
            for statement in _SCHEMA.split(';'):
                if statement.strip():
                    conn.execute(statement)
            conn.execute('INSERT INTO tracking VALUES (?, NULL)', (now,))
        elif version == 2:
            # Preserve the installed counter's history. Earlier rows never
            # retained a reason; NULL says so without replaying audit logs.
            conn.execute('ALTER TABLE recent ADD COLUMN code TEXT')
            conn.execute(f'PRAGMA user_version = {_SCHEMA_VERSION}')
        elif version != _SCHEMA_VERSION:
            raise ValueError('unsupported usage schema')
        for dimension, raw in (('tool', row['tool']), ('outcome', row['outcome']),
                               ('agent', row.get('requester') or 'unknown')):
            name = str(raw)[:64]
            names = {item[0] for item in conn.execute('SELECT name FROM totals WHERE dimension = ?', (dimension,))}
            if name not in names and len(names) >= _NAMES_PER_DIMENSION:
                name = 'other'
            conn.execute('''INSERT INTO totals VALUES (?, ?, 1, ?)
                ON CONFLICT(dimension, name) DO UPDATE
                SET calls = calls + 1, duration_ms = duration_ms + excluded.duration_ms''',
                         (dimension, name, duration))
        code = str(row['code'])[:64] if row.get('code') else None
        cursor = conn.execute('INSERT INTO recent(at, tool, duration_ms, outcome, code) VALUES (?, ?, ?, ?, ?)',
                              (now, str(row['tool'])[:64], duration, str(row['outcome'])[:64], code))
        expired = conn.execute('SELECT MAX(at) FROM recent WHERE at < ?', (now - _WINDOW,)).fetchone()[0]
        if expired is not None:
            # Expired rows only fall outside a window while the clock moves
            # forward; a later correction backwards must report the gap.
            conn.execute('UPDATE tracking SET evicted_through = MAX(COALESCE(evicted_through, 0), ?)', (expired,))
            conn.execute('DELETE FROM recent WHERE at < ?', (now - _WINDOW,))
        cutoff = cursor.lastrowid - RECENT_LIMIT
        # The rowid range holds only the rows being evicted; through the time
        # index SQLite would walk every retained row on each recorded call.
        evicted = conn.execute('SELECT MAX(at) FROM recent NOT INDEXED WHERE id <= ?', (cutoff,)).fetchone()[0]
        if evicted is not None:
            conn.execute('UPDATE tracking SET evicted_through = MAX(COALESCE(evicted_through, 0), ?)', (evicted,))
            conn.execute('DELETE FROM recent WHERE id <= ?', (cutoff,))
        conn.commit()
    except BaseException:
        conn.rollback()
        raise


def read_usage(home: Path) -> dict:
    """Read one short transaction; never create, repair, replay or reset state."""
    path = home / FILENAME
    try:
        os.lstat(path)
    except FileNotFoundError:
        return {'state': 'not_started', 'detail': 'Tracking starts with the first recorded MCP call.'}
    except OSError as exc:
        return {'state': 'unavailable', 'detail': str(exc)}
    try:
        _require_plain_database(path)
        deadline = time.monotonic() + 0.1
        with closing(sqlite3.connect(path.absolute().as_uri() + '?mode=ro', uri=True, timeout=0.05)) as conn:
            conn.set_progress_handler(lambda: int(time.monotonic() >= deadline), 1000)
            conn.execute('BEGIN')
            version = conn.execute('PRAGMA user_version').fetchone()[0]
            if version not in {2, _SCHEMA_VERSION}:
                raise ValueError('unsupported usage schema')
            started, evicted = conn.execute('SELECT started, evicted_through FROM tracking').fetchone()
            totals = conn.execute('SELECT dimension, name, calls, duration_ms FROM totals ORDER BY dimension, name').fetchall()
            now = time.time()
            count, duration, tools = conn.execute(
                'SELECT COUNT(*), COALESCE(SUM(duration_ms), 0), COUNT(DISTINCT tool) FROM recent WHERE at >= ? AND at <= ?',
                (now - _WINDOW, now)).fetchone()
            last = conn.execute('SELECT at, tool FROM recent ORDER BY at DESC LIMIT 1').fetchone()
            recall = sorted(row[0] for row in conn.execute(
                "SELECT duration_ms FROM recent WHERE tool = 'recall' AND at >= ? AND at <= ?", (now - _WINDOW, now)))
            errors = conn.execute("SELECT COUNT(*) FROM recent WHERE outcome = 'error' AND at >= ? AND at <= ?",
                                  (now - _WINDOW, now)).fetchone()[0]
            # Status remains read-only before the first schema-3 writer runs.
            # Both versions count the same rows; schema 2 has no saved reason.
            code_column = 'code' if version == _SCHEMA_VERSION else 'NULL'
            failures = conn.execute(
                f'''SELECT tool, {code_column} AS reason, COUNT(*) AS calls FROM recent
                    WHERE outcome = 'error' AND at >= ? AND at <= ?
                    GROUP BY tool, reason ORDER BY calls DESC, tool, reason LIMIT ?''',
                (now - _WINDOW, now, _ERROR_GROUP_LIMIT)).fetchall()
        groups = {dimension: [] for dimension in ('tool', 'outcome', 'agent')}
        for dimension, name, calls, elapsed in totals:
            if dimension not in groups or type(calls) is not int or calls < 1 or not math.isfinite(elapsed) or elapsed < 0:
                raise ValueError('invalid usage counters')
            groups[dimension].append({'name': name, 'calls': calls, 'duration_ms': round(elapsed, 1)})
        counts = [sum(item['calls'] for item in rows) for rows in groups.values()]
        if len(set(counts)) != 1 or not math.isfinite(started) or not 0 <= started <= now:
            raise ValueError('inconsistent usage counters or clock')
        return {
            'state': 'available', 'started_at': started, 'observed_at': now,
            'coverage': 'Recorded MCP calls only; earlier history, frozen reads and failed telemetry are excluded.',
            'recent': {'calls': count, 'tools': tools, 'duration_ms': round(duration, 1),
                       'window_seconds': _WINDOW, 'complete_window': started <= now - _WINDOW and (evicted is None or evicted < now - _WINDOW),
                       'last_call': {'at': last[0], 'tool': last[1]} if last else None,
                       'recall_ms': {'calls': len(recall), 'median': round(statistics.median(recall), 1),
                                     'slowest': round(recall[-1], 1)} if recall else None,
                       'errors': errors,
                       'error_groups': [{'tool': tool, 'code': code, 'calls': calls} for tool, code, calls in failures],
                       'errors_omitted': errors - sum(calls for _, _, calls in failures)},
            'all_time': {'calls': counts[0], 'duration_ms': round(sum(item['duration_ms'] for item in groups['tool']), 1),
                         **{'by_' + key: value for key, value in groups.items()}},
        }
    except (OSError, sqlite3.Error, TypeError, ValueError) as exc:
        return {'state': 'unavailable', 'detail': exception_text.reason(exc)}
