"""Held-handle file lock — acquire / contention / release + pid-liveness (no TTL)."""
from __future__ import annotations

import json

from daecore.daemon import filelock


def test_acquire_then_contention_then_reacquire(tmp_path):
    p = tmp_path / 'x.lock'
    lock1 = filelock.acquire_held_lock(p)
    assert lock1 is not None
    assert filelock.lock_is_fresh(p)               # active + our live pid
    assert filelock.acquire_held_lock(p) is None   # a second holder is refused, not queued
    lock1.release()
    assert not filelock.lock_is_fresh(p)           # idle after release
    lock3 = filelock.acquire_held_lock(p)          # re-acquirable once released
    assert lock3 is not None
    lock3.release()


def test_context_manager_releases(tmp_path):
    p = tmp_path / 'y.lock'
    with filelock.acquire_held_lock(p) as lk:
        assert lk is not None
        assert filelock.lock_is_fresh(p)
    assert not filelock.lock_is_fresh(p)


def test_dead_pid_reads_stale_without_a_ttl(tmp_path):
    p = tmp_path / 'z.lock'
    p.write_text(json.dumps({'pid': 2_000_000_000, 'state': 'active'}), encoding='utf-8')
    assert not filelock.lock_is_fresh(p)           # crashed holder → stale regardless of age


def test_missing_or_idle_not_fresh(tmp_path):
    assert not filelock.lock_is_fresh(tmp_path / 'nope.lock')
    idle = tmp_path / 'idle.lock'
    idle.write_text(json.dumps({'pid': None, 'state': 'idle'}), encoding='utf-8')
    assert not filelock.lock_is_fresh(idle)
