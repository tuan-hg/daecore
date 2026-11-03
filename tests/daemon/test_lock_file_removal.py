"""A completed purge removes the control directory's lock files, and no acquirer can split a lock.

Every acquirer and probe re-checks after locking that its path still names the
file it holds, and the purge's cleanup removes a lock file only while holding it.
"""
from __future__ import annotations

import errno
import os
from contextlib import contextmanager
from pathlib import Path

import pytest

from daecore import daemon_lock, held_lock, lifecycle_gate
from daecore.lifecycle_gate import (
    LifecycleMode,
    acquire_lifecycle_lease,
    lifecycle_control_dir,
    lifecycle_lock_path,
    lifecycle_state_dir,
    read_lifecycle_decision,
    remove_released_lock_files,
    spawn_lock_path,
)
from daecore.operations import lease as operation_lease
from daecore.relay_support import custody
from daecore.setup.uninstall_execution import remove_lock_files_after_purge


def _open_sharing_deletion(path: Path) -> int:
    """Open ``path`` so a test can remove it while held; Windows otherwise refuses."""
    if os.name != 'nt':
        return os.open(path, os.O_RDWR | os.O_CREAT, 0o600)
    import msvcrt

    import win32con
    import win32file

    handle = win32file.CreateFile(
        str(path), win32con.GENERIC_READ | win32con.GENERIC_WRITE,
        win32con.FILE_SHARE_READ | win32con.FILE_SHARE_WRITE | win32con.FILE_SHARE_DELETE,
        None, win32con.OPEN_ALWAYS, 0, None,
    )
    fd = msvcrt.open_osfhandle(int(handle), os.O_RDWR | os.O_BINARY)
    handle.Detach()
    return fd


def test_a_held_file_reads_as_replaced_once_its_path_names_another_file(tmp_path):
    path = tmp_path / 'spawn.lock'
    fd = _open_sharing_deletion(path)
    try:
        assert custody.held_file_replaced(fd, path) is False
        path.unlink()
        assert custody.held_file_replaced(fd, path) is True
        path.write_bytes(b'')
        assert custody.held_file_replaced(fd, path) is True
    finally:
        os.close(fd)


@pytest.fixture
def replaced_once():
    """A replacement check that reports the first lock as taken on a removed file."""
    checked: list[Path] = []
    real = custody.held_file_replaced

    def check(fd, path):
        checked.append(Path(path))
        return len(checked) == 1 or real(fd, path)

    return checked, check


def _always_replaced(checked: list[Path]):
    """A replacement check that never finds the current file, and fails a retry that never ends."""
    def check(_fd, path):
        checked.append(Path(path))
        assert len(checked) <= 8, 'a replaced lock file was taken again without bound'
        return True

    return check


def test_held_lock_takes_the_current_file_after_a_removal(tmp_path, monkeypatch, replaced_once):
    checked, check = replaced_once
    monkeypatch.setattr(held_lock, 'held_file_replaced', check)

    lock = held_lock.acquire_held_lock(tmp_path / 'doctor-deep.lock')

    assert lock is not None and checked == [tmp_path / 'doctor-deep.lock'] * 2
    lock.release()


def test_exclusive_lock_takes_the_current_file_after_a_removal(tmp_path, monkeypatch, replaced_once):
    checked, check = replaced_once
    monkeypatch.setattr(custody, 'held_file_replaced', check)

    with daemon_lock.acquire_exclusive(tmp_path / 'spawn.lock') as handle:
        assert not handle.closed

    assert checked == [tmp_path / 'spawn.lock'] * 2


def test_operation_admission_takes_the_current_file_after_a_removal(monkeypatch, replaced_once):
    checked, check = replaced_once
    monkeypatch.setattr(operation_lease, 'held_file_replaced', check)

    lease = operation_lease.acquire_operation_admission_lease(exclusive=True, timeout_sec=1.0)

    assert lease is not None
    assert checked[0] == checked[1] == operation_lease.operation_admission_gate_path()
    lease.release()


def test_operation_admission_waits_out_a_second_removal_within_its_deadline(monkeypatch):
    checked: list[Path] = []
    monkeypatch.setattr(operation_lease, 'held_file_replaced', _always_replaced(checked))

    assert operation_lease.acquire_operation_admission_lease(exclusive=True, timeout_sec=0.0) is None
    assert checked == [operation_lease.operation_admission_gate_path()] * 2


def test_an_operation_lock_file_that_cannot_be_checked_is_a_fault_not_a_holder(monkeypatch):
    def denied(_fd, path):
        raise PermissionError(errno.EACCES, os.strerror(errno.EACCES), str(path))

    monkeypatch.setattr(operation_lease, 'held_file_replaced', denied)

    # Read as another holder, the denial would be waited out to the deadline and reported as busy.
    with pytest.raises(operation_lease.OperationAdmissionLockError):
        operation_lease.acquire_operation_admission_lease(exclusive=True, timeout_sec=1.0)


def test_lifecycle_lease_takes_the_current_file_after_a_removal(monkeypatch, replaced_once):
    checked, check = replaced_once
    monkeypatch.setattr(lifecycle_gate, 'held_file_replaced', check)

    attempt = acquire_lifecycle_lease(LifecycleMode.MAINTENANCE, operation='lock-removal-test')

    assert attempt.lease is not None and checked == [lifecycle_lock_path()] * 2
    attempt.lease.release()


def test_the_lifecycle_probe_reprobes_a_removed_file_once(monkeypatch, replaced_once):
    checked, check = replaced_once
    acquire_lifecycle_lease(LifecycleMode.MAINTENANCE, operation='create the lease file').lease.release()
    monkeypatch.setattr(lifecycle_gate, 'held_file_replaced', check)

    assert read_lifecycle_decision().active is False
    assert checked == [lifecycle_lock_path()] * 2

    monkeypatch.setattr(lifecycle_gate, 'held_file_replaced', _always_replaced([]))
    decision = read_lifecycle_decision()
    assert decision.active is True and decision.retryable is True and decision.fault is None
    assert decision.reason == f'cannot verify lifecycle control lease: {custody.PROBED_FILE_REPLACED}'


def test_the_operation_admission_probe_reprobes_a_removed_file_once(monkeypatch, replaced_once):
    checked, check = replaced_once
    operation_lease.acquire_operation_admission_lease(exclusive=True, timeout_sec=1.0).release()
    monkeypatch.setattr(operation_lease, 'held_file_replaced', check)

    assert operation_lease.exclusive_admission_held() is False
    assert checked == [operation_lease.operation_admission_lock_path()] * 2

    monkeypatch.setattr(operation_lease, 'held_file_replaced', _always_replaced([]))
    # Unproven, not a fault of the lock: the update's read window refuses without an operator repair.
    with pytest.raises(OSError, match=custody.PROBED_FILE_REPLACED) as raised:
        operation_lease.exclusive_admission_held()
    assert type(raised.value) is OSError


@pytest.mark.skipif(os.name == 'nt', reason='Windows refuses to remove a file its opener did not share for deletion')
def test_a_lock_file_removed_between_open_and_lock_is_taken_again(tmp_path, monkeypatch):
    path = tmp_path / 'doctor-deep.lock'
    real_open = held_lock.control_descriptor
    removed: list[Path] = []

    @contextmanager
    def open_then_lose_the_file(lock_path, **kwargs):
        with real_open(lock_path, **kwargs) as fd:
            if not removed:
                removed.append(Path(lock_path))
                Path(lock_path).unlink()  # the purge's cleanup, between this opener's open and its lock
            yield fd

    monkeypatch.setattr(held_lock, 'control_descriptor', open_then_lose_the_file)

    held = held_lock.acquire_held_lock(path)

    assert held is not None and removed == [path]
    assert os.path.samestat(os.fstat(held._handle.fileno()), os.stat(path))
    held.release()


def _released_lock_files() -> set[str]:
    """Create the purge-time lock files through their real owners, then release them."""
    held_lock.acquire_held_lock(lifecycle_state_dir() / 'doctor-deep.lock').release()
    with daemon_lock.acquire_exclusive(spawn_lock_path()):
        pass
    acquire_lifecycle_lease(LifecycleMode.MAINTENANCE, operation='create the lease file').lease.release()
    operation_lease.acquire_operation_admission_lease(exclusive=True, timeout_sec=1.0).release()
    return _lock_files_left()


def _lock_files_left() -> set[str]:
    return {path.name for directory in {lifecycle_control_dir(), lifecycle_state_dir()}
            for path in directory.iterdir() if path.name.endswith('.lock')}


def test_purge_cleanup_removes_released_lock_files_and_keeps_everything_else():
    names = _released_lock_files()
    record = lifecycle_state_dir() / 'uninstall-transaction.json'
    record.write_text('{"phase": "complete", "disposition": "purged"}', encoding='utf-8')
    (lifecycle_state_dir() / 'runtime-use' / 'gate').mkdir(parents=True)

    cleanup = remove_released_lock_files()

    assert set(cleanup.removed) == names and cleanup.in_use == ()
    assert {'doctor-deep.lock', 'spawn.lock', 'lifecycle.lock', 'operation-admission.lock'} <= names
    assert _lock_files_left() == set()
    assert record.is_file() and (lifecycle_state_dir() / 'runtime-use' / 'gate').is_dir()


def test_purge_cleanup_keeps_a_lock_another_holder_has_until_it_is_released():
    _released_lock_files()
    held = held_lock.acquire_held_lock(lifecycle_state_dir() / 'doctor-deep.lock')
    shared = operation_lease.acquire_operation_admission_lease(exclusive=False, timeout_sec=1.0)
    with daemon_lock.acquire_exclusive(spawn_lock_path()):
        cleanup = remove_released_lock_files()

    assert {'doctor-deep.lock', 'spawn.lock', 'operation-admission.lock'} <= set(cleanup.in_use)
    assert 'lifecycle.lock' in cleanup.removed
    assert (lifecycle_state_dir() / 'doctor-deep.lock').is_file() and spawn_lock_path().is_file()
    held.release()
    shared.release()
    assert set(remove_released_lock_files().removed) == set(cleanup.in_use)
    assert _lock_files_left() == set()


def test_purge_cleanup_keeps_the_model_queue_files():
    from daecore.inference.execution import MODEL_SCHEDULER

    MODEL_SCHEDULER.snapshot()  # the queue opens its files as every process that loads a model does
    queue = {path.name for path in lifecycle_control_dir().iterdir() if path.name.startswith('model-execution')}
    _released_lock_files()

    cleanup = remove_released_lock_files()

    # Kept unasked, not tried and reported as in use: their holders never re-check, so removal could split the queue.
    assert {'model-execution-state.lock', 'model-execution.lock'} < queue
    assert queue <= {path.name for path in lifecycle_control_dir().iterdir()}
    assert not queue & set(cleanup.in_use) and not queue & set(cleanup.removed)
    assert _lock_files_left() == {'model-execution-state.lock', 'model-execution.lock'}


@pytest.mark.skipif(os.name != 'nt', reason='only Windows refuses to remove a file opened without delete-sharing')
def test_purge_cleanup_keeps_a_lock_file_open_without_delete_sharing():
    _released_lock_files()
    path = lifecycle_lock_path()
    with path.open('rb'):
        cleanup = remove_released_lock_files()

    assert 'lifecycle.lock' in cleanup.in_use and path.is_file()


def test_the_purge_warning_names_each_lock_file_still_in_use():
    _released_lock_files()
    notices = []
    held = held_lock.acquire_held_lock(lifecycle_state_dir() / 'doctor-deep.lock')
    remove_lock_files_after_purge(on_notice=notices.append)
    with daemon_lock.acquire_exclusive(spawn_lock_path()):
        remove_lock_files_after_purge(on_notice=notices.append)
    held.release()
    remove_lock_files_after_purge(on_notice=notices.append)

    assert [(notice.level, notice.label) for notice in notices] == [('warn', 'Lock files remain')] * 2
    assert notices[0].detail == 'doctor-deep.lock stayed because it is still in use'
    names, _, reason = notices[1].detail.partition(' stayed because ')
    assert set(names.split(', ')) == {'doctor-deep.lock', 'spawn.lock'} and reason == 'they are still in use'
    assert _lock_files_left() == set()


def test_a_control_directory_that_cannot_be_listed_is_reported_not_read_as_clean(monkeypatch):
    _released_lock_files()
    real_scandir = os.scandir
    unlistable = {lifecycle_control_dir(), lifecycle_state_dir()}

    def scandir(path='.'):
        if Path(path) in unlistable:
            raise PermissionError(errno.EACCES, os.strerror(errno.EACCES), str(path))
        return real_scandir(path)

    monkeypatch.setattr(os, 'scandir', scandir)
    notices = []

    with pytest.raises(PermissionError):
        remove_released_lock_files()
    remove_lock_files_after_purge(on_notice=notices.append)

    assert [(notice.level, notice.label) for notice in notices] == [('warn', 'Lock files remain')]
    assert notices[0].detail.startswith('the control directory could not be read')
