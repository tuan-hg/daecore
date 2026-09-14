from __future__ import annotations

import errno
import os
import stat
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import pytest

from daecore import _atomic_file, work


@pytest.mark.skipif(os.name != 'nt', reason='Windows sharing-error retry policy')
def test_atomic_write_retries_transient_replace_failure(
    tmp_path: Path,
    monkeypatch,
) -> None:
    destination = tmp_path / "state.json"
    destination.write_bytes(b"old")
    real_replace = os.replace
    attempts = 0

    def flaky_replace(source, target):
        nonlocal attempts
        if Path(target) == destination:
            attempts += 1
            if attempts == 1:
                raise PermissionError(errno.EACCES, "sharing violation")
        return real_replace(source, target)

    monkeypatch.setattr(os, "replace", flaky_replace)

    assert _atomic_file.atomic_write_bytes(destination, b"new") is True
    assert destination.read_bytes() == b"new"
    assert attempts == 2


def test_external_control_publication_never_recreates_an_uninstalled_home(tmp_path, monkeypatch):
    removed_home = tmp_path / 'removed-home'
    monkeypatch.setenv('DAECORE_HOME', str(removed_home))
    monkeypatch.setattr(tempfile, 'tempdir', str(tmp_path))
    receipt = tmp_path / 'uninstall-result.json'
    assert _atomic_file.atomic_write_bytes(receipt, b'completed')
    assert receipt.read_bytes() == b'completed'
    assert not removed_home.exists()
    assert not list(_atomic_file.publication_area(receipt).root.glob('atomic-file-*'))


def test_process_death_before_replace_preserves_old_bytes_and_scheduled_cleanup_finishes(tmp_path, monkeypatch):
    monkeypatch.setattr(tempfile, 'tempdir', str(tmp_path))
    destination = tmp_path / 'control.json'
    destination.write_bytes(b'previous durable value')
    code = '''
import os, sys, tempfile
from pathlib import Path
from daecore import _atomic_file
tempfile.tempdir = sys.argv[1]
dest = Path(sys.argv[2])
replace = os.replace
def interrupt(source, target):
    if Path(target) == dest:
        os._exit(79)
    return replace(source, target)
os.replace = interrupt
_atomic_file.atomic_write_bytes(dest, b'new unpublished value')
'''
    child = subprocess.run(
        [sys.executable, '-c', code, str(tmp_path), str(destination)],
        env={**os.environ, 'DAECORE_HOME': str(tmp_path / 'absent-home')},
        capture_output=True, text=True, timeout=20,
    )
    assert child.returncode == 79, child.stdout + child.stderr
    assert destination.read_bytes() == b'previous durable value'
    results = _atomic_file.collect_publication_work()
    assert any(item.status == 'removed' and item.bytes_removed for item in results)
    assert _atomic_file.collect_publication_work() == ()
    assert destination.read_bytes() == b'previous durable value'


@pytest.mark.parametrize('orphan_publications', [0, 16])
def test_full_operation_capacity_still_allows_a_durable_release_write(tmp_path, monkeypatch, orphan_publications):
    from daecore import work

    monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
    monkeypatch.setattr(work, '_MAX_GROUPS', 3)
    for _ in range(3):
        with work.WorkArea(tmp_path).allocate('receive', state='resumable', reason='approved receive') as group:
            group.payload.write_bytes(b'encrypted input')
    for number in range(orphan_publications):
        (tmp_path / 'work' / f'atomic-file-{number:032x}.tmp').write_bytes(b'interrupted')
    assert _atomic_file.atomic_write_bytes(tmp_path / 'release.json', b'dependency released')
    assert (tmp_path / 'release.json').read_bytes() == b'dependency released'
    assert len(list((tmp_path / 'work').glob('receive-*'))) == 3
    assert len(list((tmp_path / 'work').glob('atomic-file-*'))) == orphan_publications


def test_atomic_publication_does_not_wait_for_operation_collection(tmp_path, monkeypatch):
    from daecore.work import WorkArea

    monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
    area = WorkArea(tmp_path)
    with area.allocate('snapshot', state='retained', reason='another operation owns this work'):
        pass
    with ThreadPoolExecutor(max_workers=1) as executor:
        with area._guard():
            result = executor.submit(_atomic_file.atomic_write_bytes, tmp_path / 'state.json', b'new')
            assert result.result(timeout=1), 'unrelated collection blocked state publication'
    assert (tmp_path / 'state.json').read_bytes() == b'new'


def test_external_publication_needs_no_user_home(tmp_path, monkeypatch):
    monkeypatch.delenv('DAECORE_HOME', raising=False)
    monkeypatch.setattr(tempfile, 'tempdir', str(tmp_path))
    state = tmp_path / 'private-state'
    state.mkdir(mode=0o700)
    monkeypatch.setenv('XDG_STATE_HOME', str(state))

    def absent_home():
        raise RuntimeError('Could not determine home directory.')

    monkeypatch.setattr(Path, 'home', absent_home)
    destination = tmp_path / 'state.json'
    assert _atomic_file.atomic_write_bytes(destination, b'complete')
    assert destination.read_bytes() == b'complete'


def test_dot_segments_do_not_turn_external_publication_into_home_work(tmp_path, monkeypatch):
    owner = tmp_path / 'home'
    # The noncanonical spelling is valid while its intermediate directory exists.
    # It must never create owner/work for this external destination.
    owner.mkdir()
    monkeypatch.setenv('DAECORE_HOME', str(owner))
    monkeypatch.setattr(tempfile, 'tempdir', str(tmp_path))
    destination = owner / '..' / 'state.json'
    assert _atomic_file.atomic_write_bytes(destination, b'complete')
    assert (tmp_path / 'state.json').read_bytes() == b'complete'
    assert not (owner / 'work').exists()


@pytest.mark.parametrize('uid,mode', [(42, 0o700), (43, 0o700), (42, 0o755)])
def test_private_publication_storage_checks_posix_user_and_permissions(tmp_path, monkeypatch, uid, mode):
    monkeypatch.setattr(tempfile, 'tempdir', str(tmp_path))
    monkeypatch.setenv('DAECORE_HOME', str(tmp_path / 'absent-home'))
    monkeypatch.setattr(os, 'getuid', lambda: 42, raising=False)
    state = tmp_path / 'user-state'
    state.mkdir()
    monkeypatch.setenv('XDG_STATE_HOME', str(state))
    owner = state / 'daecore-atomic'
    owner.mkdir()
    lstat = Path.lstat

    def metadata(path):
        if path == owner:
            # Model POSIX metadata on Windows too; the directory is real.
            return SimpleNamespace(st_uid=uid, st_mode=stat.S_IFDIR | mode)
        if path == state:
            return SimpleNamespace(st_uid=42, st_mode=stat.S_IFDIR | 0o700)
        return lstat(path)

    monkeypatch.setattr(Path, 'lstat', metadata)
    if uid == 42 and mode == 0o700:
        assert _atomic_file.publication_area(tmp_path / 'output').home == owner
    else:
        with pytest.raises(OSError, match='private and owned'):
            _atomic_file.publication_area(tmp_path / 'output')


def test_shared_temp_squatting_cannot_refuse_external_publication(tmp_path, monkeypatch):
    monkeypatch.setattr(tempfile, 'tempdir', str(tmp_path))
    monkeypatch.setenv('DAECORE_HOME', str(tmp_path / 'absent-home'))
    monkeypatch.setattr(os, 'getuid', lambda: 42, raising=False)
    squatted = tmp_path / 'daecore-atomic-42'
    squatted.mkdir()
    marker = squatted / 'unrelated'
    marker.write_bytes(b'belongs to another user')
    state = tmp_path / 'private-state'
    state.mkdir()
    monkeypatch.setenv('XDG_STATE_HOME', str(state))
    lstat = Path.lstat

    def metadata(path):
        if path == squatted:
            return SimpleNamespace(st_uid=43, st_mode=stat.S_IFDIR | 0o700)
        if path in {state, state / 'daecore-atomic'}:
            return SimpleNamespace(st_uid=42, st_mode=stat.S_IFDIR | 0o700)
        return lstat(path)

    monkeypatch.setattr(Path, 'lstat', metadata)
    destination = tmp_path / 'host.json'
    assert _atomic_file.atomic_write_bytes(destination, b'approved host configuration')
    assert destination.read_bytes() == b'approved host configuration'
    assert _atomic_file.publication_area(destination).home == state / 'daecore-atomic'
    assert _atomic_file.collect_publication_work() == ()
    assert marker.read_bytes() == b'belongs to another user'


def test_old_private_temp_work_is_drained_without_creating_more_there(tmp_path, monkeypatch):
    monkeypatch.setattr(tempfile, 'tempdir', str(tmp_path))
    uid = os.getuid() if hasattr(os, 'getuid') else None
    legacy = tmp_path / (f'daecore-atomic-{uid}' if uid is not None else 'daecore-atomic')
    legacy.mkdir(mode=0o700)
    old = work.WorkArea(legacy)
    with old.allocate('snapshot', reason='earlier unpublished bytes', cleanup_on_exit=False) as group:
        group.payload.write_bytes(b'old')
    destination = tmp_path / 'host.json'
    assert _atomic_file.atomic_write_bytes(destination, b'current')
    assert _atomic_file.publication_area(destination).home != legacy
    results = _atomic_file.collect_publication_work()
    assert any(item.path == group.path and item.status == 'removed' for item in results)
    assert not group.path.exists()
    assert _atomic_file.collect_publication_work() == ()


@pytest.mark.skipif(os.name == 'nt', reason='native POSIX directory ownership and link publication')
def test_posix_publication_state_is_private_and_survives_runtime_directory_changes(tmp_path, monkeypatch):
    state = tmp_path / 'state'
    monkeypatch.setenv('XDG_STATE_HOME', str(state))
    monkeypatch.setenv('XDG_RUNTIME_DIR', str(tmp_path / 'session-one'))
    destination = tmp_path / 'host.json'
    assert _atomic_file.publish_bytes(destination, b'first', overwrite=False)
    owner = _atomic_file.publication_area(destination).home
    info = owner.stat()
    assert info.st_uid == os.getuid() and info.st_mode & 0o077 == 0
    monkeypatch.setenv('XDG_RUNTIME_DIR', str(tmp_path / 'session-two'))
    assert _atomic_file.publication_area(destination).home == owner
    assert _atomic_file.publish_bytes(destination, b'rejected', overwrite=False) is False
    assert destination.read_bytes() == b'first'


def test_interrupted_publications_do_not_consume_operation_slots(tmp_path, monkeypatch):
    monkeypatch.setattr(work, '_MAX_GROUPS', 2)
    area = work.WorkArea(tmp_path)
    area.root.mkdir()
    for number in range(5):
        (area.root / f'atomic-file-{number:032x}.tmp').write_bytes(b'interrupted')
    with area.allocate('snapshot', reason='a new operation') as group:
        group.payload.write_bytes(b'usable')
    assert group.cleanup.status == 'removed'
