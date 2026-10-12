"""Bounded, content-free MCP counters, recorded once at the audit boundary.

Lifetime counters are independent of rotating logs. Recent rows retain exact
timestamps for 24 hours, capped at 100,000 calls with explicit coverage loss.
No log replay, payloads, session identities, or model attribution live here.
"""
from __future__ import annotations

import math
import sqlite3
import time
from contextlib import closing
from pathlib import Path

from daecore.relay_support.diagnostics import stderr_note

FILENAME = 'tool-usage.sqlite3'
RECENT_LIMIT = 100_000
_WINDOW = 86400
_NAMES_PER_DIMENSION = 64
_SCHEMA = '''
CREATE TABLE tracking (started REAL NOT NULL, evicted_through REAL);
CREATE TABLE totals (
    dimension TEXT NOT NULL, name TEXT NOT NULL, calls INTEGER NOT NULL,
    duration_ms REAL NOT NULL, PRIMARY KEY (dimension, name)
);
CREATE TABLE recent (id INTEGER PRIMARY KEY, at REAL NOT NULL, tool TEXT NOT NULL, duration_ms REAL NOT NULL);
CREATE INDEX recent_at ON recent(at);
PRAGMA user_version = 1;
'''


def record_usage(home: Path, row: dict) -> None:
    """Called under diagnostic write admission, only after an audit row appends.

    A call is counted once, including refused calls and explicit client retries.
    One SQLite transaction publishes its lifetime and recent counts together.
    Lock contention, disk failure or damaged state never changes the tool reply.
    """
    try:
        duration = float(row['duration_ms'])
        if not math.isfinite(duration) or duration < 0:
            raise ValueError('invalid processing time')
        now = time.time()
        with closing(sqlite3.connect(home / FILENAME, timeout=0.05)) as conn:
            conn.execute('BEGIN IMMEDIATE')
            version = conn.execute('PRAGMA user_version').fetchone()[0]
            if version == 0 and not conn.execute('SELECT name FROM sqlite_master').fetchone():
                # executescript commits an open transaction: execute each DDL
                # separately so interruption cannot publish a partial schema.
                for statement in _SCHEMA.split(';'):
                    if statement.strip():
                        conn.execute(statement)
                conn.execute('INSERT INTO tracking VALUES (?, NULL)', (now,))
            elif version != 1:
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
            cursor = conn.execute('INSERT INTO recent(at, tool, duration_ms) VALUES (?, ?, ?)',
                                  (now, str(row['tool'])[:64], duration))
            conn.execute('DELETE FROM recent WHERE at < ?', (now - _WINDOW,))
            cutoff = cursor.lastrowid - RECENT_LIMIT
            evicted = conn.execute('SELECT MAX(at) FROM recent WHERE id <= ?', (cutoff,)).fetchone()[0]
            if evicted is not None:
                conn.execute('UPDATE tracking SET evicted_through = MAX(COALESCE(evicted_through, 0), ?)', (evicted,))
                conn.execute('DELETE FROM recent WHERE id <= ?', (cutoff,))
            conn.commit()
    except (OSError, sqlite3.Error, KeyError, TypeError, ValueError) as exc:
        stderr_note(f'daecore tool usage: recording unavailable ({type(exc).__name__}: {exc})', bounded=True)


def read_usage(home: Path) -> dict:
    """Read one short transaction; never create, repair, replay or reset state."""
    path = home / FILENAME
    try:
        path.stat()
    except FileNotFoundError:
        return {'state': 'not_started', 'detail': 'Tracking starts with the first recorded MCP call.'}
    except OSError as exc:
        return {'state': 'unavailable', 'detail': str(exc)}
    try:
        deadline = time.monotonic() + 0.1
        with closing(sqlite3.connect(path.resolve().as_uri() + '?mode=ro', uri=True, timeout=0.05)) as conn:
            conn.set_progress_handler(lambda: int(time.monotonic() >= deadline), 1000)
            conn.execute('BEGIN')
            if conn.execute('PRAGMA user_version').fetchone()[0] != 1:
                raise ValueError('unsupported usage schema')
            started, evicted = conn.execute('SELECT started, evicted_through FROM tracking').fetchone()
            totals = conn.execute('SELECT dimension, name, calls, duration_ms FROM totals ORDER BY dimension, name').fetchall()
            now = time.time()
            count, duration, tools = conn.execute(
                'SELECT COUNT(*), COALESCE(SUM(duration_ms), 0), COUNT(DISTINCT tool) FROM recent WHERE at >= ? AND at <= ?',
                (now - _WINDOW, now)).fetchone()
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
                       'window_seconds': _WINDOW, 'complete_window': started <= now - _WINDOW and (evicted is None or evicted < now - _WINDOW)},
            'all_time': {'calls': counts[0], 'duration_ms': round(sum(item['duration_ms'] for item in groups['tool']), 1),
                         **{'by_' + key: value for key, value in groups.items()}},
        }
    except (OSError, sqlite3.Error, TypeError, ValueError) as exc:
        return {'state': 'unavailable', 'detail': f'{type(exc).__name__}: {exc}'}
