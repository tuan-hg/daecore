"""Compare installed and source workers with Python's folder and workspace policies."""
import json
import os
import sys
import threading
import time
from contextlib import contextmanager
from pathlib import Path

import psutil
import pytest

from daecore import relay_payload
from daecore.workspace import probes
from daecore.workspace.availability import observed_entry, removal_due
from daecore.workspace.filesystem import inspect_folder, inspect_root, root_identity
from daecore.workspace.registry import WorkspaceEntry
from tests.relay.contract._native import checker_program


@pytest.fixture(scope='session')
def checker(request, pytestconfig):
    if pytestconfig.getoption('--relay-wheel'):
        direct = request.getfixturevalue('comparison_commands')['reference']
        package = Path(direct[0]).parent.parent
        program = relay_payload.file_checker(package)
        assert program and program.parent == Path(direct[0]).parent
        return program
    return checker_program()


@pytest.fixture(params=['reference', 'candidate'])
def worker(request, checker, monkeypatch):
    if request.param == 'candidate':
        monkeypatch.setattr(relay_payload, 'file_checker', lambda _: checker)
        return [str(checker)]
    monkeypatch.setattr(relay_payload, 'file_checker', lambda _: None)
    return None


def _entry(root, prior='', index=0):
    return WorkspaceEntry(f'ws-{index:08}', 'folder', str(root), root_identity=prior)


def _compare(root, prior=''):
    entry = _entry(root, prior)
    for inspect in (inspect_root, inspect_folder):
        expected = inspect(entry.root_path, prior)
        result = probes.probe_workspaces([entry], probe=inspect)[entry.workspace_id]
        assert result == expected
        if inspect is inspect_root:
            updated = observed_entry(entry, result, now=100)
            assert updated == observed_entry(entry, expected, now=100)
            assert removal_due(updated, result, now=900000) == (result.state == 'missing')


def test_check_folder_identity_and_move_policy(worker, tmp_path):
    root = tmp_path / '試み 🦉'
    root.mkdir()
    prior = root_identity(root)
    _compare(root)
    _compare(root, prior)
    _compare(root, json.dumps([1, 2**127 + 7, 23, '']))
    nearby = root.rename(tmp_path / 'moved')
    _compare(root, prior)
    _compare(root, json.dumps(json.loads(prior)))
    root.mkdir()
    _compare(root, prior)
    far = tmp_path / 'nested' / 'other'
    far.parent.mkdir()
    nearby.rename(far)
    _compare(root, prior)
    far.rmdir()
    _compare(root, prior)
    root.rmdir()
    _compare(root, prior)
    root.touch()
    _compare(root, prior)


def test_check_unverified_storage_and_native_path_bytes(worker, tmp_path):
    _compare(tmp_path / 'empty' / 'child')
    spelling = '\ud800' if os.name == 'nt' else os.fsdecode(b'\xff\tbytes\n')
    if sys.platform == 'darwin':
        # APFS may reject creation of a name with invalid UTF-8.
        _compare(tmp_path / spelling)
        spelling = 'bytes\tand\nlines'
    root = tmp_path / spelling
    root.mkdir()
    _compare(root)
    _compare(tmp_path / 'gone' / 'child')
    _compare(tmp_path / 'gone', json.dumps([0, 0, 0, '']))
    if os.name == 'nt':
        offline = '\\\\?\\Volume{00000000-0000-0000-0000-000000000000}\\'
        _compare(tmp_path / 'gone', json.dumps([123, 9, 55, offline]))
    linked = tmp_path / 'link'
    target = tmp_path / 'target'
    target.mkdir()
    if os.name == 'nt':
        import _winapi

        _winapi.CreateJunction(str(target), str(linked))
    else:
        linked.symlink_to(target, target_is_directory=True)
    _compare(linked, root_identity(target))
    target.rmdir()
    _compare(linked / 'child')


@contextmanager
def _deny_listing(folder):
    if os.name == 'nt':
        import ntsecuritycon
        import win32con
        import win32file

        # A privileged runner can bypass an ACL. Exclude other directory readers.
        handle = win32file.CreateFile(str(folder), ntsecuritycon.FILE_LIST_DIRECTORY, 0, None,
                                      win32con.OPEN_EXISTING, win32con.FILE_FLAG_BACKUP_SEMANTICS, None)
        try:
            yield
        finally:
            handle.Close()
    else:
        folder.chmod(0)
        try:
            yield
        finally:
            folder.chmod(0o700)


def test_check_denied_folder(worker, tmp_path):
    folder = tmp_path / 'private'
    folder.mkdir()
    prior = root_identity(folder)
    with _deny_listing(folder):
        assert root_identity(folder) == prior
        with pytest.raises(OSError):
            os.listdir(folder)
        assert inspect_folder(str(folder), prior).state == 'inaccessible'
        _compare(folder, prior)


def _collect(pool, entries):
    due = {entry.workspace_id: entry for entry in entries}
    found = []
    deadline = time.monotonic() + 20
    while due and time.monotonic() < deadline:
        for entry, result in pool.poll(tuple(due.values()), interval=5):
            assert due.pop(entry.workspace_id) == entry
            found.append(result)
        time.sleep(.01)
    assert not due
    return found


def _workers(parent, existing):
    return set(parent.children()) - existing


def _restore_staggered_pair(pool, entries, parent, existing):
    deadline = time.monotonic() + 15
    while len(_workers(parent, existing)) > 1 and time.monotonic() < deadline:
        pool.poll(())
        time.sleep(.01)
    assert len(_workers(parent, existing)) == 1
    assert _collect(pool, entries[:1])[0].state == 'present'
    while time.monotonic() < deadline:
        finished = pool.poll(entries, interval=300)
        if finished:
            assert len(finished) == 1 and finished[0][0] == entries[1]
            assert finished[0][1].state == 'present'
            assert len(_workers(parent, existing)) == 2
            return
        time.sleep(.01)
    pytest.fail('the replacement worker did not finish')


def test_check_worker_isolation_and_recovery(worker, tmp_path):
    parent = psutil.Process()
    existing = set(parent.children())
    threads = set(threading.enumerate())
    pool = probes.RootProbePool(timeout=1)
    try:
        initial = [_entry(tmp_path, index=i) for i in range(2)]
        assert all(r.state == 'present' for r in _collect(pool, initial))
        # Read command lines once while all children are alive. Count exits until reaped.
        existing.update(p for p in _workers(parent, existing)
                        if 'multiprocessing.resource_tracker' in ' '.join(p.cmdline()))
        children = _workers(parent, existing)
        assert len(children) == 2
        if worker:
            assert all(p.cmdline() == worker for p in children)
        blocked = next(iter(children))
        blocked.suspend()
        entries = [_entry(tmp_path, index=i) for i in range(2, 4)]
        done = _collect(pool, entries)
        assert [r.state for r in done] == ['present', 'inaccessible']
        assert 'timed out' in done[1].detail
        _restore_staggered_pair(pool, initial, parent, existing)
        for process in _workers(parent, existing):
            process.suspend()
        assert all(r.state == 'inaccessible' for r in _collect(pool, entries))
    finally:
        pool.close()
    assert not [t for t in threading.enumerate() if t not in threads and t.name == 'file-check-pipe']
    assert not _workers(parent, existing)
    assert not any(p.is_running() for p in children)
