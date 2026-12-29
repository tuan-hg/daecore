"""Compare fresh and persistent Rust checks against the folder and workspace contracts."""
import json
import os
import sys
import threading
import time
from contextlib import ExitStack, contextmanager
from itertools import count
from pathlib import Path

import psutil
import pytest

from daecore import relay_payload
from daecore.workspace import probes
from daecore.workspace.availability import observed_entry, removal_due
from daecore.workspace.filesystem import RootObservation, replacement, root_identity
from daecore.workspace.registry import WorkspaceEntry
from tests.filesystem._native import checker_program


@pytest.fixture(scope='session')
def checker(pytestconfig, tmp_path_factory):
    if pytestconfig.getoption('--relay-wheel', default=None):
        from tests.relay.contract._wheel import comparison_install

        installed = comparison_install(pytestconfig, tmp_path_factory)
        direct = installed.command()
        package = Path(direct[0]).parent.parent
        program = relay_payload.file_checker(package)
        assert program and program.parent == Path(direct[0]).parent
        return program
    return checker_program()


@pytest.fixture(params=['reference', 'candidate'])
def worker(request, checker, monkeypatch):
    monkeypatch.setattr(relay_payload, 'file_checker', lambda _: checker)
    return request.param


def _entry(root, prior='', index=0):
    return WorkspaceEntry(f'ws-{index:08}', 'folder', str(root), root_identity=prior)


def _expected(entry, state):
    root = entry.root_path
    if isinstance(state, Path):
        return RootObservation('present', str(state.resolve(strict=True)), entry.root_identity)
    if state == 'present':
        path = Path(root)
        return RootObservation('present', str(path.resolve(strict=True)), root_identity(path))
    if state == 'replaced':
        return replacement(root, root_identity(Path(root)))
    if state == 'missing':
        return RootObservation('missing', root)
    return RootObservation('inaccessible', root, detail=state)


@pytest.fixture
def compare(worker):
    with ExitStack() as cleanup:
        samples = count()
        pools = {}
        if worker == 'candidate':
            for mode in (False, True):
                pools[mode] = probes.RootProbePool(folder=mode)
                cleanup.callback(pools[mode].close)

        def check(root, workspace, folder, prior=''):
            entry = _entry(root, prior, next(samples))
            for mode, state in ((False, workspace), (True, folder)):
                expected = _expected(entry, state)
                if pools:
                    result, = _collect(pools[mode], [entry])
                else:
                    result = probes.probe_workspaces([entry], folder=mode)[entry.workspace_id]
                assert result == expected
                if not mode:
                    updated = observed_entry(entry, result, now=100)
                    assert updated == observed_entry(entry, expected, now=100)
                    assert removal_due(updated, result, now=900000) == (result.state == 'missing')

        yield check


def test_check_folder_identity_and_move_policy(compare, tmp_path):
    root = tmp_path / '試み 🦉'
    root.mkdir()
    prior = root_identity(root)
    compare(root, 'present', 'present')
    compare(root, 'present', 'present', prior)
    compare(root, 'replaced', 'present', json.dumps([1, 2**127 + 7, 23, '']))
    nearby = root.rename(tmp_path / 'moved')
    can_follow = all(json.loads(prior)[1:3])
    compare(root, nearby if can_follow else 'missing', 'missing', prior)
    compare(root, nearby if can_follow else 'missing', 'missing', json.dumps(json.loads(prior)))
    root.mkdir()
    compare(root, nearby if can_follow else 'replaced', 'present', prior)
    far = tmp_path / 'nested' / 'other'
    far.parent.mkdir()
    nearby.rename(far)
    compare(root, far if os.name == 'nt' and can_follow else 'replaced', 'present', prior)
    far.rmdir()
    compare(root, 'replaced', 'present', prior)
    root.rmdir()
    compare(root, 'missing', 'missing', prior)
    root.touch()
    compare(root, 'missing', 'missing', prior)


def test_check_unverified_storage_and_native_path_bytes(compare, tmp_path):
    unknown = 'original storage is unavailable or unverified'
    compare(tmp_path / 'empty' / 'child', unknown, unknown)
    spelling = '\ud800' if os.name == 'nt' else os.fsdecode(b'\xff\tbytes\n')
    if sys.platform == 'darwin':
        # APFS may reject creation of a name with invalid UTF-8.
        invalid = tmp_path / spelling
        with pytest.raises(OSError) as error:
            invalid.stat()
        detail = unknown if isinstance(error.value, FileNotFoundError) else str(error.value)
        compare(invalid, detail, detail)
        spelling = 'bytes\tand\nlines'
    root = tmp_path / spelling
    root.mkdir()
    compare(root, 'present', 'present')
    compare(tmp_path / 'gone' / 'child', unknown, 'missing')
    compare(tmp_path / 'gone', unknown, unknown, json.dumps([0, 0, 0, '']))
    if os.name == 'nt':
        offline = '\\\\?\\Volume{00000000-0000-0000-0000-000000000000}\\'
        with pytest.raises(OSError) as error:
            Path(offline).stat()
        compare(tmp_path / 'gone', str(error.value), str(error.value), json.dumps([123, 9, 55, offline]))
    linked = tmp_path / 'link'
    target = tmp_path / 'target'
    target.mkdir()
    if os.name == 'nt':
        import _winapi

        _winapi.CreateJunction(str(target), str(linked))
    else:
        linked.symlink_to(target, target_is_directory=True)
    compare(linked, 'present', 'present', root_identity(target))
    target.rmdir()
    compare(linked / 'child', unknown, unknown)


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


def test_check_denied_folder(compare, tmp_path):
    folder = tmp_path / 'private'
    folder.mkdir()
    prior = root_identity(folder)
    with _deny_listing(folder):
        assert root_identity(folder) == prior
        with pytest.raises(OSError) as error:
            os.listdir(folder)
        detail = str(error.value) if os.name == 'nt' else f'workspace root cannot be read or traversed: {folder}'
        compare(folder, detail, detail, prior)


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


def _check_command(process, checker):
    assert Path(process.exe()).samefile(checker)
    if sys.platform == 'linux':
        # psutil splits a single argument at spaces on Linux, even in a valid executable path.
        raw = Path(f'/proc/{process.pid}/cmdline').read_bytes()
        assert raw == os.fsencode(checker) + b'\0'
    else:
        assert process.cmdline() == [str(checker)]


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


def test_check_worker_isolation_and_recovery(worker, checker, tmp_path):
    parent = psutil.Process()
    existing = set(parent.children())
    threads = set(threading.enumerate())
    pool = probes.RootProbePool(timeout=1, folder=worker == 'candidate')
    try:
        initial = [_entry(tmp_path, index=i) for i in range(2)]
        assert all(r.state == 'present' for r in _collect(pool, initial))
        children = _workers(parent, existing)
        assert len(children) == 2
        for process in children:
            _check_command(process, checker)
        blocked = next(iter(children))
        blocked.suspend()
        entries = [_entry(tmp_path, index=i) for i in range(2, 4)]
        done = _collect(pool, entries)
        assert [r.state for r in done] == ['present', 'inaccessible']
        assert 'timed out' in done[1].detail
        _restore_staggered_pair(pool, initial, parent, existing)
        for process in _workers(parent, existing):
            _check_command(process, checker)
            process.suspend()
        assert all(r.state == 'inaccessible' for r in _collect(pool, entries))
    finally:
        pool.close()
    assert not [t for t in threading.enumerate() if t not in threads and t.name == 'file-check-pipe']
    # Windows can list a process for an instant after its end. A checker that close() left behind stays.
    assert not psutil.wait_procs(_workers(parent, existing) | children, timeout=1)[1]
