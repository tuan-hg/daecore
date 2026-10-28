"""Recovery readers keep their snapshot until the final dependency ends."""

import os

import pytest

from daecore.operation_files import WorkArea
from daecore.operations.rollback_snapshot import RollbackSnapshotFamily


class SnapshotError(RuntimeError):
    pass


def test_verified_copy_binds_original_and_destination_file_identities(tmp_path):
    from daecore.operations.rollback_snapshot import verify_tree_copy
    from daecore.tree_copy import copy_private_tree

    source, target = tmp_path / 'source', tmp_path / 'target'
    source.mkdir()
    target.mkdir()
    (source / 'record').write_bytes(b'original bytes')
    copy_private_tree(source, target)
    proof = verify_tree_copy(source, target)
    before = (source / 'record').stat()
    expected = (before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns)
    after = (target / 'record').stat()
    assert proof.copied_identity('record', expected) == (
        after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns)
    (target / 'record').write_bytes(b'changed bytes')
    with pytest.raises(RuntimeError, match='changed after verification'):
        proof.copied_identity('record', expected)


def test_copy_proof_refuses_equal_sized_changed_content(tmp_path):
    from daecore.operations.rollback_snapshot import verify_tree_copy

    source, target = tmp_path / 'source', tmp_path / 'target'
    source.mkdir()
    target.mkdir()
    (source / 'record').write_bytes(b'original')
    (target / 'record').write_bytes(b'changed!')
    with pytest.raises(RuntimeError, match='does not match'):
        verify_tree_copy(source, target)


def test_release_preserves_an_active_reader_and_finishes_after_it_drains(tmp_path):
    family = RollbackSnapshotFamily('restore', 'test-restore', SnapshotError)
    journal_id = 'a' * 32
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
def test_windows_held_snapshot_directory_stays_retryable(tmp_path):
    import ctypes
    from ctypes import wintypes

    family = RollbackSnapshotFamily('restore', 'test-restore', SnapshotError)
    journal_id = 'c' * 32
    with family.allocate(tmp_path, journal_id) as group:
        snapshot = group.payload
        snapshot.mkdir()
        (snapshot / 'store.enc').write_bytes(b'recovery bytes')
        group.retain('resumable', reason='the recovery journal still needs this copy')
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
        # The released copy may lose its files; the held directory keeps the
        # removal unfinished and retryable.
        assert family.release(tmp_path, journal_id).status == 'failed'
        assert snapshot.exists()
    finally:
        assert close(handle)
    assert family.release(tmp_path, journal_id).status == 'removed'
    assert not snapshot.exists()
