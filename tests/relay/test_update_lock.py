"""The update-lock reader and the process probe every spawner shares."""
from __future__ import annotations

import json
import os
from types import SimpleNamespace

import pytest

from tests.relay._support import load_relay as _load_relay


@pytest.fixture
def relay():
    return _load_relay()


def test_pid_is_alive_true_for_this_process(relay):
    """Exercises the real platform branch against a pid guaranteed alive."""
    assert relay.pid_is_alive(os.getpid()) is True


@pytest.mark.parametrize("pid", [0, -1, None, True, "4321", 4321.0])
def test_pid_is_alive_false_for_anything_but_a_positive_int(relay, pid):
    assert relay.pid_is_alive(pid) is False


@pytest.mark.parametrize("pid", [2**32, 10**400], ids=["2**32", "10**400"])
def test_pid_is_alive_false_beyond_every_platform_pid_range(relay, pid):
    """The OS probes take a 32-bit PID; a larger value overflowed inside them."""
    assert relay.pid_is_alive(pid) is False


class _UnreadableProcessTable:
    """The process table normally answers first, so it has to fail for ``os.kill`` to be asked."""

    def __init__(self, *_parts):
        pass

    def read_text(self):
        raise OSError('process table unavailable')


@pytest.mark.parametrize(('failure', 'alive'), [
    (ProcessLookupError(), False), (PermissionError(), True), (OSError('unclassified'), True), (None, True),
], ids=['gone', 'not ours to signal', 'undecidable', 'answered'])
def test_pid_is_alive_posix_branch(relay, monkeypatch, failure, alive):
    """Each POSIX outcome through a mocked ``os.kill``: the real syscall on a
    Windows dev machine can terminate the target instead of probing it."""
    probes = []

    def kill(pid, signal):
        probes.append((pid, signal))
        if failure is not None:
            raise failure

    monkeypatch.setattr(relay, "os", SimpleNamespace(name="posix", kill=kill))
    monkeypatch.setattr(relay, "sys", SimpleNamespace(platform="linux"))
    monkeypatch.setattr(relay, "Path", _UnreadableProcessTable)
    assert relay.pid_is_alive(4242) is alive
    assert probes == [(4242, 0)]


def test_read_lock_state_absent_is_none(relay, tmp_path):
    assert relay.read_lock_state(tmp_path / "update.lock") is None


@pytest.mark.parametrize("body", ["{not-json", "[1, 2]", "null", ""])
def test_read_lock_state_rejects_corrupt_or_non_object_bodies(relay, tmp_path, body):
    lock = tmp_path / "update.lock"
    lock.write_text(body, encoding="utf-8")

    assert relay.read_lock_state(lock) is None


def test_read_lock_state_returns_the_object(relay, tmp_path):
    lock = tmp_path / "update.lock"
    lock.write_text(json.dumps({"pid": 4242, "state": "active"}), encoding="utf-8")

    assert relay.read_lock_state(lock) == {"pid": 4242, "state": "active"}


def test_update_in_progress_ignores_a_boolean_pid(relay, tmp_path):
    """JSON ``true`` used to reach ``int()`` as 1 and probe PID 1."""
    lock = tmp_path / "update.lock"
    lock.write_text(json.dumps({"pid": True, "state": "active"}), encoding="utf-8")

    assert relay.update_in_progress(tmp_path) is False


@pytest.mark.parametrize("pid", ["1e400", "1" + "0" * 400], ids=["beyond-float-range", "beyond-pid-range"])
def test_update_in_progress_ignores_a_pid_no_process_can_have(relay, tmp_path, pid):
    lock = tmp_path / "update.lock"
    lock.write_text(f'{{"pid": {pid}, "state": "active"}}', encoding="utf-8")

    assert relay.update_in_progress(tmp_path) is False
