"""Held-handle file lock: acquire, contention, release, published state and the pid probe."""
from __future__ import annotations

import os

from daecore import held_lock
from daecore.daemon import update
from daecore.relay_support import identity, processes


def test_acquire_then_contention_then_reacquire(tmp_path):
    p = tmp_path / 'x.lock'
    lock1 = held_lock.acquire_held_lock(p)
    assert lock1 is not None
    assert identity.read_lock_state(p) == {'pid': os.getpid(), 'state': 'active'}
    assert held_lock.acquire_held_lock(p) is None   # a second holder is refused, not queued
    lock1.release()
    assert identity.read_lock_state(p) == {'pid': None, 'state': 'idle'}
    lock3 = held_lock.acquire_held_lock(p)          # re-acquirable once released
    assert lock3 is not None
    lock3.release()


def test_context_manager_releases(tmp_path):
    p = tmp_path / 'y.lock'
    with held_lock.acquire_held_lock(p) as lk:
        assert lk is not None
        assert identity.read_lock_state(p) == {'pid': os.getpid(), 'state': 'active'}
    assert identity.read_lock_state(p) == {'pid': None, 'state': 'idle'}


def test_pid_probe_treats_unclassified_oserror_as_not_alive(monkeypatch):
    monkeypatch.setattr(identity.os, 'name', 'posix')

    def _unavailable(_pid, _signal):
        raise OSError('process table unavailable')

    monkeypatch.setattr(identity.os, 'kill', _unavailable)
    assert processes.pid_is_alive(4242) is False


def test_update_lock_reuses_the_shared_held_handle_primitive(tmp_path):
    lock = update.acquire_update_lock(tmp_path / 'update.lock')
    assert isinstance(lock, held_lock.HeldFileLock)
    lock.release()
