"""Persistent counters have one audit boundary, bounded retention and honest gaps."""
from __future__ import annotations

import json
import os
import sqlite3
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

import pytest

from daecore.observability import usage


def _call(home, **changes):
    usage.record_usage(home, {'tool': 'recall', 'outcome': 'served', 'requester': 'unknown',
                             'duration_ms': 12.5, **changes})


def test_status_never_creates_usage_state(tmp_path):
    missing = tmp_path / 'absent'
    assert usage.read_usage(missing)['state'] == 'not_started'
    assert not missing.exists()


def test_recent_cutoff_and_lifetime_survive_new_reader_and_log_rotation(tmp_path, monkeypatch):
    from daecore.observability.event_log import append_event

    clock = [100_000.0]
    monkeypatch.setattr(usage.time, 'time', lambda: clock[0])
    path = tmp_path / 'mcp_events.jsonl'
    for tool, outcome, agent in [('recall', 'served', 'cursor'), ('remember', 'refused', 'unknown')]:
        assert append_event(path, 'read_audit', 'info', max_bytes=1, tool=tool, outcome=outcome,
                            requester=agent, duration_ms=20.0)
    clock[0] += 86400
    assert usage.read_usage(tmp_path)['recent']['calls'] == 2
    clock[0] += 1
    for _ in range(5):
        assert append_event(path, 'read_audit', 'info', max_bytes=1, tool='health', outcome='healthy', duration_ms=0.0)
    result = usage.read_usage(tmp_path)
    assert result['recent']['calls'] == 5 and result['recent']['tools'] == 1
    assert result['recent']['complete_window']
    assert result['all_time']['calls'] == 7 and result['all_time']['duration_ms'] == 40.0
    assert {r['name']: r['calls'] for r in result['all_time']['by_agent']} == {'cursor': 1, 'unknown': 6}
    assert b'cursor' not in path.with_suffix('.jsonl.3').read_bytes()
    body = (tmp_path / usage.FILENAME).read_bytes()
    usage.read_usage(tmp_path)
    assert (tmp_path / usage.FILENAME).read_bytes() == body


def test_evicted_recent_detail_does_not_reduce_lifetime_and_discloses_gap(tmp_path, monkeypatch):
    monkeypatch.setattr(usage, 'RECENT_LIMIT', 3)
    monkeypatch.setattr(usage, '_NAMES_PER_DIMENSION', 2)
    clock = [100_000.0]
    monkeypatch.setattr(usage.time, 'time', lambda: clock[0])
    for index in range(6):
        _call(tmp_path, requester=f'host-{index}')
    result = usage.read_usage(tmp_path)
    assert result['recent']['calls'] == 3 and not result['recent']['complete_window']
    assert result['all_time']['calls'] == 6
    assert {r['name']: r['calls'] for r in result['all_time']['by_agent']} == {'host-0': 1, 'host-1': 1, 'other': 4}
    clock[0] += 86401
    result = usage.read_usage(tmp_path)
    assert result['recent']['calls'] == 0 and result['recent']['complete_window']


def test_a_clock_correction_after_expiry_reports_the_missing_rows(tmp_path, monkeypatch):
    clock = [0.0]
    monkeypatch.setattr(usage.time, 'time', lambda: clock[0])
    for moment in (0.0, 200_000.0, 290_000.0):  # the last call expires the 200,000 row
        clock[0] = moment
        _call(tmp_path)
    clock[0] = 282_800.0  # back inside the expired row's 24 hours
    result = usage.read_usage(tmp_path)
    assert result['recent']['calls'] == 0 and not result['recent']['complete_window']
    assert result['all_time']['calls'] == 3


def test_a_linked_usage_database_is_neither_written_nor_read(tmp_path):
    outside, home = tmp_path / 'outside', tmp_path / 'home'
    outside.mkdir()
    home.mkdir()
    _call(outside)
    os.link(outside / usage.FILENAME, home / usage.FILENAME)
    _call(home)
    assert usage.read_usage(home)['state'] == 'unavailable'
    (home / usage.FILENAME).unlink()
    assert usage.read_usage(outside)['all_time']['calls'] == 1


def test_concurrent_calls_and_interrupted_transaction_never_split_or_replay_counts(tmp_path):
    _call(tmp_path)
    with ThreadPoolExecutor(max_workers=3) as workers:
        list(workers.map(lambda _: _call(tmp_path), range(12)))
    assert usage.read_usage(tmp_path)['all_time']['calls'] == 13
    code = '''
import os, sqlite3, sys
from pathlib import Path
from daecore.observability.usage import record_usage
connect = sqlite3.connect
class Interrupted(sqlite3.Connection):
    def commit(self):
        os._exit(77)
sqlite3.connect = lambda *a, **kw: connect(*a, **kw, factory=Interrupted)
record_usage(Path(sys.argv[1]), {'tool':'recall','outcome':'served','duration_ms':12.5})
'''
    child = subprocess.run([sys.executable, '-c', code, str(tmp_path)], env=os.environ.copy(),
                           capture_output=True, text=True, timeout=20)
    assert child.returncode == 77, child.stderr
    # Writer recovery rolls back the incomplete call; it does not replay it.
    _call(tmp_path)
    result = usage.read_usage(tmp_path)
    assert result['all_time']['calls'] == result['recent']['calls'] == 14
    assert result['all_time']['duration_ms'] == 175.0


@pytest.mark.parametrize('damage', [b'not a database', b''])
def test_damaged_usage_is_unavailable_without_read_side_repair(tmp_path, damage):
    path = tmp_path / usage.FILENAME
    path.write_bytes(damage)
    assert usage.read_usage(tmp_path)['state'] == 'unavailable'
    assert path.read_bytes() == damage


def test_invalid_tracking_time_cannot_break_either_status_view(tmp_path, capsys):
    from dataclasses import replace

    from daecore.cli.commands.status import render_status
    from tests._helpers.status import status_snapshot

    _call(tmp_path)
    path = tmp_path / usage.FILENAME
    with sqlite3.connect(path) as conn:
        conn.execute('UPDATE tracking SET started = ?', (-1e300,))
    original = path.read_bytes()
    result = usage.read_usage(tmp_path)
    assert result['state'] == 'unavailable'
    for verbose in (False, True):
        render_status(replace(status_snapshot(), tool_usage=result), verbose=verbose)
        assert 'unavailable' in capsys.readouterr().out
    assert path.read_bytes() == original


def test_busy_writer_and_frozen_audit_do_not_count_or_change_reply(tmp_path, monkeypatch):
    from daecore import read_posture
    from daecore.observability.event_log import append_event

    _call(tmp_path)
    with sqlite3.connect(tmp_path / usage.FILENAME) as lock:
        lock.execute('BEGIN IMMEDIATE')
        _call(tmp_path)
    assert usage.read_usage(tmp_path)['all_time']['calls'] == 1
    monkeypatch.setattr(read_posture, 'active', lambda: True)
    assert not append_event(tmp_path / 'mcp_events.jsonl', 'read_audit', 'info', tool='recall', duration_ms=1)
    assert usage.read_usage(tmp_path)['all_time']['calls'] == 1
    assert not (tmp_path / 'mcp_events.jsonl').exists()


def test_a_call_the_counts_could_not_record_counts_as_a_fault(tmp_path, monkeypatch):
    from daecore.observability import rolling

    monkeypatch.setattr(rolling, 'FAULTS', rolling.FaultWindow())
    _call(tmp_path, duration_ms=float('nan'))
    _call(tmp_path)
    with sqlite3.connect(tmp_path / usage.FILENAME) as lock:
        lock.execute('BEGIN IMMEDIATE')
        _call(tmp_path)
    assert usage.read_usage(tmp_path)['all_time']['calls'] == 1
    assert rolling.FAULTS.snapshot()['by_kind'] == {'usage:not_recorded': 2}


def test_a_stalled_usage_writer_costs_a_call_at_most_the_serving_bound(tmp_path, monkeypatch):
    import threading
    import time

    from daecore import path_lock
    from daecore.observability import rolling

    monkeypatch.setattr(rolling, 'FAULTS', rolling.FaultWindow())
    held, release = threading.Event(), threading.Event()

    def stalled_writer():
        with usage._WRITER_LOCK:
            held.set()
            release.wait(10)

    writer = threading.Thread(target=stalled_writer)
    writer.start()
    try:
        assert held.wait(5)
        started = time.monotonic()
        _call(tmp_path)
        waited = time.monotonic() - started
    finally:
        release.set()
        writer.join(5)
    # Lock waits on Windows can wake a few milliseconds early.
    assert path_lock.SERVING_LOCK_TIMEOUT_SECONDS - 0.1 <= waited < path_lock.SERVING_LOCK_TIMEOUT_SECONDS + 0.5
    assert rolling.FAULTS.snapshot()['by_kind'] == {'usage:not_recorded': 1}
    assert usage.read_usage(tmp_path)['state'] == 'not_started'


def test_usage_records_no_contents_sessions_or_arguments(tmp_path):
    _call(tmp_path, arguments=['SECRET'], content='SECRET', client_id='PRIVATE SESSION')
    assert b'SECRET' not in (tmp_path / usage.FILENAME).read_bytes()
    assert 'PRIVATE SESSION' not in json.dumps(usage.read_usage(tmp_path))


def test_recent_window_counts_errors_and_reports_the_last_call_and_recall_time(tmp_path, monkeypatch):
    clock = [100_000.0]
    monkeypatch.setattr(usage.time, 'time', lambda: clock[0])
    _call(tmp_path, outcome='error')
    _call(tmp_path, tool='inspect', duration_ms=3.0)
    recent = usage.read_usage(tmp_path)['recent']
    assert recent['errors'] == 1
    assert recent['last_call'] == {'at': 100_000.0, 'tool': 'inspect'}
    assert recent['recall_ms'] == {'calls': 1, 'median': 12.5, 'slowest': 12.5}
    clock[0] += 86_401
    assert usage.read_usage(tmp_path)['recent']['errors'] == 0


def test_failure_reasons_survive_rotation_and_share_the_exact_count_window(tmp_path, monkeypatch):
    from daecore.observability.event_log import append_event

    clock = [100_000.0]
    monkeypatch.setattr(usage.time, 'time', lambda: clock[0])

    def record(tool, outcome, code=None):
        assert append_event(tmp_path / 'mcp_events.jsonl', 'read_audit', 'warn', max_bytes=1,
                            tool=tool, outcome=outcome, duration_ms=1, **({'code': code} if code else {}))

    record('inspect', 'error', 'expired')
    clock[0] += 1
    record('inspect', 'error', 'rate_limited')
    clock[0] += 86_400
    record('inspect', 'error', 'rate_limited')
    record('recall', 'error', 'timeout')
    record('browse', 'error')
    record('inspect', 'refused', 'invalid_request')
    record('health', 'healthy')

    result = usage.read_usage(tmp_path)
    assert result['recent']['calls'] == 6
    assert result['recent']['errors'] == 4
    assert result['recent']['error_groups'] == [
        {'tool': 'inspect', 'code': 'rate_limited', 'calls': 2},
        {'tool': 'browse', 'code': None, 'calls': 1},
        {'tool': 'recall', 'code': 'timeout', 'calls': 1},
    ]
    assert result['recent']['errors_omitted'] == 0
    assert result['all_time']['calls'] == 7
    assert 'expired' not in json.dumps(result['recent']['error_groups'])
    clock[0] += 1
    record('recall', 'error', 'future')
    clock[0] -= 1
    corrected = usage.read_usage(tmp_path)
    # The forward write expired the boundary row; reversing the clock exposes
    # that gap, but must not include the new future-dated failure.
    assert corrected['recent']['calls'] == 5 and corrected['recent']['errors'] == 3
    assert not corrected['recent']['complete_window']
    assert 'future' not in json.dumps(corrected['recent']['error_groups'])
    assert corrected['all_time']['calls'] == 8


def test_many_failure_reasons_keep_the_total_and_disclose_omitted_details(tmp_path):
    for index in range(7):
        _call(tmp_path, outcome='error', code=f'failure_{index}')
    _call(tmp_path, outcome='error', code='failure_6')
    recent = usage.read_usage(tmp_path)['recent']
    assert recent['errors'] == 8
    assert len(recent['error_groups']) == 5
    assert recent['error_groups'][0] == {'tool': 'recall', 'code': 'failure_6', 'calls': 2}
    assert sum(row['calls'] for row in recent['error_groups']) + recent['errors_omitted'] == 8


@pytest.mark.parametrize('interrupt_upgrade', [False, True])
def test_schema_two_counts_survive_reason_tracking_without_read_side_writes(tmp_path, monkeypatch, interrupt_upgrade):
    monkeypatch.setattr(usage.time, 'time', lambda: 100_001.0)
    path = tmp_path / usage.FILENAME
    with sqlite3.connect(path) as conn:
        conn.executescript('''
            CREATE TABLE tracking (started REAL NOT NULL, evicted_through REAL);
            CREATE TABLE totals (dimension TEXT NOT NULL, name TEXT NOT NULL, calls INTEGER NOT NULL,
                                 duration_ms REAL NOT NULL, PRIMARY KEY (dimension, name));
            CREATE TABLE recent (id INTEGER PRIMARY KEY, at REAL NOT NULL, tool TEXT NOT NULL,
                                 duration_ms REAL NOT NULL, outcome TEXT);
            CREATE INDEX recent_at ON recent(at);
            INSERT INTO tracking VALUES (100000, NULL);
            INSERT INTO totals VALUES ('tool', 'inspect', 1, 6.2), ('outcome', 'error', 1, 6.2),
                                      ('agent', 'mcp', 1, 6.2);
            INSERT INTO recent VALUES (1, 100000, 'inspect', 6.2, 'error');
            PRAGMA user_version = 2;
        ''')
        if interrupt_upgrade:
            conn.executescript("CREATE TRIGGER fail_record BEFORE INSERT ON recent BEGIN SELECT RAISE(ABORT, 'disk failure'); END;")
    before = path.read_bytes()
    legacy = usage.read_usage(tmp_path)
    assert legacy['recent']['error_groups'] == [{'tool': 'inspect', 'code': None, 'calls': 1}]
    assert path.read_bytes() == before
    if interrupt_upgrade:
        _call(tmp_path, outcome='error', code='timeout')
        with sqlite3.connect(path) as conn:
            assert conn.execute('PRAGMA user_version').fetchone()[0] == 2
            assert 'code' not in {row[1] for row in conn.execute('PRAGMA table_info(recent)')}
            assert conn.execute('SELECT COUNT(*) FROM recent').fetchone()[0] == 1
            conn.execute('DROP TRIGGER fail_record')
        assert usage.read_usage(tmp_path) == legacy
    _call(tmp_path, outcome='error', code='timeout')
    result = usage.read_usage(tmp_path)
    assert result['started_at'] == legacy['started_at']
    assert result['all_time']['calls'] == result['recent']['calls'] == 2
    assert result['all_time']['duration_ms'] == 18.7
    assert result['recent']['error_groups'] == [
        {'tool': 'inspect', 'code': None, 'calls': 1},
        {'tool': 'recall', 'code': 'timeout', 'calls': 1},
    ]
    with sqlite3.connect(path) as conn:
        assert conn.execute('PRAGMA user_version').fetchone()[0] == 3
        assert conn.execute('SELECT * FROM recent WHERE id = 1').fetchone() == (1, 100000, 'inspect', 6.2, 'error', None)


def test_an_older_usage_store_is_refused_and_left_unchanged(tmp_path):
    path = tmp_path / usage.FILENAME
    with sqlite3.connect(path) as conn:
        conn.executescript(
            'CREATE TABLE tracking (started REAL NOT NULL, evicted_through REAL);'
            'CREATE TABLE totals (dimension TEXT NOT NULL, name TEXT NOT NULL, calls INTEGER NOT NULL,'
            ' duration_ms REAL NOT NULL, PRIMARY KEY (dimension, name));'
            'CREATE TABLE recent (id INTEGER PRIMARY KEY, at REAL NOT NULL, tool TEXT NOT NULL,'
            ' duration_ms REAL NOT NULL);'
            'CREATE INDEX recent_at ON recent(at);'
            'INSERT INTO tracking VALUES (0, NULL);'
            'PRAGMA user_version = 1;')
    _call(tmp_path)  # Recording refuses rather than migrating.
    assert usage.read_usage(tmp_path) == {'state': 'unavailable', 'detail': 'unsupported usage schema'}
    with sqlite3.connect(path) as conn:
        assert conn.execute('PRAGMA user_version').fetchone()[0] == 1
        assert conn.execute('SELECT started, evicted_through FROM tracking').fetchall() == [(0.0, None)]
        assert 'outcome' not in {row[1] for row in conn.execute('PRAGMA table_info(recent)')}
