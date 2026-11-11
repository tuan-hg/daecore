"""Read work stops with time left for the reply, including SQL and pool waits."""
from __future__ import annotations

import time
from contextlib import closing

import pytest

from daecore.request_deadline import (
    ReadBudgetExceeded,
    RequestDeadline,
    bind_deadline,
    read_budget,
)
from daecore.storage.database import ReadPool, open_encrypted_db, sql_read_budget
from tests._helpers.sql_faults import exclusive_database


def test_nested_read_work_reuses_the_stop_and_keeps_the_reply_reserve(monkeypatch):
    now = [0.0]
    monkeypatch.setattr('daecore.request_deadline.time.perf_counter', lambda: now[0])
    request = RequestDeadline(0.0, 30.0)
    with bind_deadline(request), read_budget(clock=lambda: now[0]) as budget:
        now[0] = 10.0
        with read_budget(clock=lambda: now[0]) as nested:
            assert nested is budget and nested.remaining() == 17.0
        now[0] = 27.0
        with pytest.raises(ReadBudgetExceeded):
            budget.check()
        assert request.remaining() == 3.0
        request.check()


def test_pool_wait_stops_before_the_hard_deadline_and_keeps_its_owner(tmp_path):
    path = tmp_path / 'pool.enc'
    with closing(ReadPool(lambda: open_encrypted_db(path, b'b' * 32), capacity=1)) as pool:
        with pool.acquire() as first:
            request = RequestDeadline(time.perf_counter(), 3.05)
            started = time.monotonic()
            with bind_deadline(request), read_budget():
                with pytest.raises(ReadBudgetExceeded), pool.acquire():
                    pytest.fail('a saturated pool handed out its active handle')
            assert time.monotonic() - started < 1
            assert request.remaining() > 2
            assert first.execute('SELECT 1').fetchone()[0] == 1
        with pool.acquire() as reused:
            assert reused is first


def test_sql_interrupt_releases_its_handler_for_the_next_read(tmp_path):
    with closing(open_encrypted_db(tmp_path / 'sql.enc', b'b' * 32)) as conn:
        request = RequestDeadline(time.perf_counter(), 3.05)
        with bind_deadline(request), read_budget():
            with pytest.raises(ReadBudgetExceeded), sql_read_budget((conn,)):
                conn.execute('WITH RECURSIVE n(v) AS (SELECT 1 UNION ALL SELECT v+1 FROM n) '
                             'SELECT SUM(v) FROM n').fetchone()
        assert request.remaining() > 2
        assert conn.execute('SELECT 42').fetchone()[0] == 42


def test_an_inner_sql_scope_leaves_the_outer_stop_in_place(tmp_path):
    # A walk reads inside its snapshot's stop and opens its own on the same handles.
    # A runaway statement after the inner scope ends must still stop; the bound keeps
    # an unprotected run finite, so the test fails rather than hangs without the stop.
    runaway = ('WITH RECURSIVE n(v) AS (SELECT 1 UNION ALL SELECT v+1 FROM n WHERE v < 20000000) '
               'SELECT SUM(v) FROM n')
    with closing(open_encrypted_db(tmp_path / 'nested.enc', b'b' * 32)) as conn:
        request = RequestDeadline(time.perf_counter(), 3.2)
        with bind_deadline(request), read_budget():
            with pytest.raises(ReadBudgetExceeded), sql_read_budget((conn,)):
                with sql_read_budget((conn,)):
                    assert conn.execute('SELECT 1').fetchone()[0] == 1
                conn.execute(runaway).fetchone()
        assert request.remaining() > 2
        assert conn.execute('SELECT 42').fetchone()[0] == 42


def test_a_reused_handles_native_lock_wait_cannot_consume_the_reply_reserve(tmp_path):
    path, key = tmp_path / 'locked.enc', b'b' * 32
    with closing(open_encrypted_db(path, key)) as writer:
        writer.execute('CREATE TABLE evidence (id INTEGER)')
        writer.execute('PRAGMA journal_mode=DELETE')
    with closing(ReadPool(lambda: open_encrypted_db(path, key, mode='recovery-ro'), capacity=1)) as pool:
        with pool.acquire() as warm:
            assert warm.execute('SELECT COUNT(*) FROM evidence').fetchone()[0] == 0
            assert warm.execute('PRAGMA busy_timeout').fetchone()[0] == 5000
        with exclusive_database(path, key):
            request = RequestDeadline(time.perf_counter(), 3.05)
            started = time.monotonic()
            with bind_deadline(request), read_budget(), pool.acquire() as reused:
                assert reused is warm
                with pytest.raises(ReadBudgetExceeded), sql_read_budget((reused,)):
                    reused.execute('SELECT COUNT(*) FROM evidence').fetchone()
                assert reused.execute('PRAGMA busy_timeout').fetchone()[0] == 5000
            assert time.monotonic() - started < 1 and request.remaining() > 2
        with pool.acquire() as recovered:
            assert recovered is warm
            assert recovered.execute('SELECT COUNT(*) FROM evidence').fetchone()[0] == 0
