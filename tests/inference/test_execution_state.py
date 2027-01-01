"""Crash publication and process-identity recovery through the queue interface."""
from __future__ import annotations

import json
import mmap
import os
import struct
import subprocess
import sys
import time
import zlib

import psutil
import pytest

from daecore.inference.execution import MODEL_SCHEDULER
from daecore.lifecycle_gate import lifecycle_control_dir, process_start_mark
from tests._helpers.processes import correct_wall_clock


def test_exit_finalizers_leave_queue_handles_alive_for_pending_cleanup():
    # At process exit a model-release thread may still be completing its ticket.
    # Run weakref finalizers before that release, as in the failing CLI exit.
    # The child inherits this test's isolated lifecycle directories.
    code = '''
import atexit, threading, weakref
from daecore.inference.execution import MODEL_SCHEDULER
entered, release, finished = threading.Event(), threading.Event(), threading.Event()
def run():
    with MODEL_SCHEDULER.hold():
        entered.set()
        release.wait()
    assert MODEL_SCHEDULER.snapshot()['active'] is None
    print('cleanup completed', flush=True)
    finished.set()
threading.Thread(target=run, daemon=True).start()
assert entered.wait(10)
def finish_cleanup():
    release.set()
    assert finished.wait(5), 'pending model cleanup lost its queue handles'
atexit.register(finish_cleanup)
atexit.unregister(weakref.finalize._exitfunc)
atexit.register(weakref.finalize._exitfunc)
'''
    result = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True, timeout=30)
    assert result.returncode == 0 and not result.stderr, result.stderr
    assert result.stdout.strip() == 'cleanup completed'


def test_unreferenced_queue_state_still_releases_its_handles(tmp_path):
    import gc
    import weakref

    from daecore.inference._execution_state import ExecutionState

    state = ExecutionState(tmp_path / 'queue')
    reference, mapping = weakref.ref(state), state._mapping
    del state
    gc.collect()
    assert reference() is None and mapping.closed


def test_the_queue_names_a_process_the_way_its_peers_check_it(tmp_path):
    from daecore.inference._execution_state import ExecutionState

    assert ExecutionState(tmp_path / 'queue').identity == [os.getpid(), process_start_mark(psutil.Process())]


@pytest.mark.skipif(sys.platform != 'linux', reason='only Linux derives a start time from the boot time')
def test_a_clock_correction_keeps_a_living_queue_owner(tmp_path, monkeypatch):
    from daecore.inference._execution_state import ExecutionState

    other = subprocess.Popen([sys.executable, '-c', 'import sys; sys.stdin.read()'], stdin=subprocess.PIPE)
    try:
        state = ExecutionState(tmp_path / 'queue')
        owner = [other.pid, process_start_mark(psutil.Process(other.pid))]
        correct_wall_clock(tmp_path, monkeypatch, other.pid)
        assert state._alive(owner)
    finally:
        other.stdin.close()
        other.wait(timeout=10)


def publish_queue_record(state, *, torn=False):
    """Simulate a publisher dying during the documented two-slot commit."""
    header = struct.Struct('<QII')
    path = lifecycle_control_dir() / 'model-execution.state'
    with path.open('r+b') as stream, mmap.mmap(stream.fileno(), 0) as mapping:
        slot_bytes = len(mapping) // 2
        sequence, slot = max((header.unpack_from(mapping, slot * slot_bytes)[0], slot) for slot in range(2))
        body = json.dumps(state, separators=(',', ':')).encode()
        offset = (1 - slot) * slot_bytes
        mapping[offset + header.size:offset + header.size + len(body)] = body
        checksum = zlib.crc32(body) ^ int(torn)
        mapping[offset:offset + header.size] = header.pack(sequence + 1, len(body), checksum)


def test_torn_publication_preserves_the_last_complete_queue_record():
    before = MODEL_SCHEDULER.snapshot()
    publish_queue_record(dict(before, burst=4), torn=True)
    assert MODEL_SCHEDULER.snapshot() == before
    with MODEL_SCHEDULER.hold():
        assert MODEL_SCHEDULER.snapshot()['active']['phase'] == 'running'
    assert MODEL_SCHEDULER.snapshot()['active'] is None


def test_first_publisher_can_die_before_any_header_is_committed():
    directory = lifecycle_control_dir()
    directory.mkdir(parents=True, exist_ok=True)
    (directory / 'model-execution.state').write_bytes(bytes(1024 * 1024))
    initial = {'schema': 1, 'burst': 0, 'active': None, 'waiting': []}
    publish_queue_record(dict(initial, burst=4), torn=True)
    assert MODEL_SCHEDULER.snapshot() == initial
    with MODEL_SCHEDULER.hold():
        assert MODEL_SCHEDULER.snapshot()['active']['phase'] == 'running'


def test_unknown_queue_schema_is_not_silently_reset():
    before = MODEL_SCHEDULER.snapshot()
    publish_queue_record(dict(before, schema=999))
    with pytest.raises(RuntimeError, match='Invalid native execution queue'):
        MODEL_SCHEDULER.snapshot()


def test_reused_pid_is_pruned_but_elapsed_time_cannot_expire_a_live_owner():
    with MODEL_SCHEDULER.hold():
        before = MODEL_SCHEDULER.snapshot()
        template = dict(before['active'], executor=None, phase='waiting', deadline=time.perf_counter() - 1000)
        live = dict(template, id='a' * 32)
        reused = dict(template, id='b' * 32, owner=[os.getpid(), psutil.Process().create_time() - 1])
        publish_queue_record(dict(before, waiting=[reused, live]))
        assert MODEL_SCHEDULER.snapshot()['waiting'] == [live]
        publish_queue_record(before)


@pytest.mark.skipif(sys.platform != 'win32', reason='Windows process handles can outlive their process')
def test_windows_ticket_owner_needs_no_suspension_scan_and_expires_with_a_handle_open(tmp_path, monkeypatch):
    from daecore.inference._execution_state import ExecutionState
    from daecore.relay_support.processes import pinned_windows_process

    state = ExecutionState(tmp_path / 'queue')
    scans = []
    original = psutil.Process.status

    def observe_status(process):
        scans.append(process.pid)
        return original(process)

    monkeypatch.setattr(psutil.Process, 'status', observe_status)
    with subprocess.Popen([sys.executable, '-'], stdin=subprocess.PIPE) as child:
        with pinned_windows_process(child.pid, terminate=False):
            start = process_start_mark(psutil.Process(child.pid))
            assert state._alive([child.pid, start])
            assert not state._alive([child.pid, start - 1])
            child.stdin.close()
            assert child.wait(timeout=10) == 0
            assert not state._alive([child.pid, start])
        assert child.pid not in scans


def test_unreadable_owner_cannot_lose_its_ticket(tmp_path, monkeypatch):
    from daecore.inference._execution_state import ExecutionState
    from daecore.lifecycle_gate import process_owner_alive

    state = ExecutionState(tmp_path / 'queue')

    def denied(pid):
        raise psutil.AccessDenied(pid)

    owner = [99999999, 1.]
    monkeypatch.setattr(psutil, 'Process', denied)
    assert process_owner_alive(*owner) is None
    assert state._alive(owner)


@pytest.mark.skipif(sys.platform != 'win32', reason='Windows process wait rights')
def test_denied_wait_handle_rechecks_status(monkeypatch):
    from daecore.lifecycle_gate import process_owner_alive
    from daecore.relay_support import processes

    def denied(pid, *, terminate):
        assert not terminate
        raise PermissionError

    def unavailable(process):
        raise psutil.AccessDenied(process.pid)

    pid, start = os.getpid(), process_start_mark(psutil.Process())
    monkeypatch.setattr(processes, 'pinned_windows_process', denied)
    assert process_owner_alive(pid, start) is True
    # Without a start token, only its status can tell whether it still runs.
    monkeypatch.setattr(processes, 'process_start_token', lambda _pid: None)
    assert process_owner_alive(pid, start) is True
    monkeypatch.setattr(psutil.Process, 'status', unavailable)
    assert process_owner_alive(pid, start) is None


def test_completed_history_has_fixed_file_count_and_size():
    MODEL_SCHEDULER.snapshot()
    before = {path.name: path.stat().st_size for path in lifecycle_control_dir().glob('model-execution*')}
    for _ in range(100):
        with MODEL_SCHEDULER.hold():
            pass
    assert MODEL_SCHEDULER.snapshot()['active'] is None
    assert MODEL_SCHEDULER.snapshot()['waiting'] == []
    assert {path.name: path.stat().st_size for path in lifecycle_control_dir().glob('model-execution*')} == before
    assert len(before) == 3
