"""Recovery readers keep their snapshot until the final dependency ends."""

import os

import pytest

from daecore.operations.rollback_snapshot import RollbackSnapshotFamily
from daecore.work import WorkArea


class SnapshotError(RuntimeError):
    pass


@pytest.mark.parametrize('legacy', [False, True])
def test_release_preserves_an_active_reader_and_finishes_after_it_drains(tmp_path, legacy):
    family = RollbackSnapshotFamily('restore', 'test-restore', SnapshotError)
    journal_id = 'a' * 32
    if legacy:
        # The recorded pre-adoption location remains a supported journal input.
        snapshot = tmp_path / f'restore-{journal_id}.rollback'
        snapshot.mkdir()
        (snapshot / 'store.enc').write_bytes(b'original encrypted snapshot')
    else:
        with family.allocate(tmp_path, journal_id) as group:
            snapshot = group.payload
            snapshot.mkdir()
            (snapshot / 'store.enc').write_bytes(b'original encrypted snapshot')
            group.retain('resumable', reason='the recovery journal still needs this copy')

    with family.read(tmp_path, journal_id) as reader:
        assert family.release(tmp_path, journal_id).status == 'deferred'
        WorkArea(tmp_path).collect()
        assert reader == snapshot
        assert (reader / 'store.enc').read_bytes() == b'original encrypted snapshot'

    family.release(tmp_path, journal_id)
    assert not snapshot.exists()
    assert not [p for p in (tmp_path / 'work').iterdir() if p.is_dir()]


def test_snapshot_reads_preserve_the_callers_error_and_resolve_relative_homes(tmp_path, monkeypatch):
    family = RollbackSnapshotFamily('restore', 'test-restore', SnapshotError)
    journal_id = 'b' * 32
    with family.allocate(tmp_path, journal_id) as group:
        group.payload.mkdir()
        (group.payload / 'store.enc').write_bytes(b'keep')
        group.retain('resumable', reason='the operation is unfinished')
    monkeypatch.chdir(tmp_path.parent)
    failure = FileExistsError('the caller destination was claimed')
    with pytest.raises(FileExistsError) as caught:
        with family.read(tmp_path.name, journal_id) as path:
            assert (path / 'store.enc').read_bytes() == b'keep'
            raise failure
    assert caught.value is failure
    assert family.release(tmp_path.name, journal_id).status == 'removed'


@pytest.mark.skipif(os.name != 'nt', reason='native Windows directory sharing')
def test_windows_held_legacy_directory_stays_retryable(tmp_path):
    import ctypes
    from ctypes import wintypes

    family = RollbackSnapshotFamily('restore', 'test-restore', SnapshotError)
    journal_id = 'c' * 32
    snapshot = tmp_path / f'restore-{journal_id}.rollback'
    snapshot.mkdir()
    (snapshot / 'store.enc').write_bytes(b'unchanged recovery bytes')
    kernel = ctypes.WinDLL('kernel32', use_last_error=True)
    create = kernel.CreateFileW
    create.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, ctypes.c_void_p,
                       wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE]
    create.restype = wintypes.HANDLE
    close = kernel.CloseHandle
    close.argtypes = [wintypes.HANDLE]
    close.restype = wintypes.BOOL
    # Share reads and writes, but not deletion or renaming of this directory.
    handle = create(str(snapshot), 0x80000000, 3, None, 3, 0x02000000, None)
    assert handle != ctypes.c_void_p(-1).value, ctypes.get_last_error()
    try:
        assert family.release(tmp_path, journal_id).status == 'failed'
        assert (snapshot / 'store.enc').read_bytes() == b'unchanged recovery bytes'
    finally:
        assert close(handle)
    assert family.release(tmp_path, journal_id).status == 'removed'
    assert not snapshot.exists()
