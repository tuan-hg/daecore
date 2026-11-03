"""Rollback snapshots hold what restore needs, and readers keep them until the final dependency ends."""

import json
import os
import shutil

import pytest

from daecore.operation_files import WorkArea
from daecore.operations.rollback_snapshot import (
    RollbackSnapshotFamily,
    SnapshotLayout,
    rollback_journal_hash,
)

LAYOUT = SnapshotLayout(rows=('index', 'index_control'), trees=('projects',))
JOURNAL = 'd' * 32


class SnapshotError(RuntimeError):
    pass


def _family():
    return RollbackSnapshotFamily('restore', 'test-restore', SnapshotError)


def _capture(tmp_path):
    return _family().capture(
        tmp_path / 'work' / 'snapshot', LAYOUT, journal_id=JOURNAL, owner_home=tmp_path, fields={'request_id': 'r'},
    )


def _sealed(tmp_path):
    """Seal a snapshot of one present file, one absent file, a directory, and one row storage copied."""
    live = tmp_path / 'live'
    (live / 'projects' / 'one').mkdir(parents=True)
    (live / 'projects' / 'one' / 'store.enc').write_bytes(b'store before')
    (live / 'pointer').write_bytes(b'pointer before')
    capture = _capture(tmp_path)
    capture.section('index').mkdir()
    (capture.section('index') / 'index.db').write_bytes(b'index')
    capture.record('index', [{'name': 'index.db', 'target': str(live / 'index.db'), 'existed': True, 'format': 'file'}])
    capture.copy_files('index_control', (live / 'pointer', live / 'marker'))
    capture.copy_tree('projects', live / 'projects')
    capture.seal()
    return live, capture.root


def _reseal(root, mutate):
    path = root / 'manifest.json'
    manifest = json.loads(path.read_text(encoding='utf-8'))
    mutate(manifest)
    manifest['journal_hash'] = rollback_journal_hash(manifest)
    path.write_text(json.dumps(manifest), encoding='utf-8')


def test_a_sealed_snapshot_records_each_section_and_its_fields(tmp_path):
    live, root = _sealed(tmp_path)

    snapshot = _family().load(root, LAYOUT, journal_id=JOURNAL)

    assert snapshot.manifest['request_id'] == 'r'
    assert snapshot.manifest['journal_hash'] == rollback_journal_hash(snapshot.manifest)
    assert snapshot.rows('index') == [
        {'name': 'index.db', 'target': str(live / 'index.db'), 'existed': True, 'format': 'file'},
    ]
    assert snapshot.rows('index_control') == [
        {'name': 'pointer', 'target': str(live / 'pointer'), 'existed': True},
        {'name': 'marker', 'target': str(live / 'marker'), 'existed': False},
    ]
    assert snapshot.manifest['projects'] == {'target': str(live / 'projects'), 'existed': True}
    assert (snapshot.section('index_control') / 'pointer').read_bytes() == b'pointer before'


def test_restore_puts_back_the_recorded_files_and_tree(tmp_path):
    live, root = _sealed(tmp_path)
    (live / 'pointer').write_bytes(b'pointer after')
    (live / 'marker').write_bytes(b'marker that did not exist')
    shutil.rmtree(live / 'projects' / 'one')
    (live / 'projects' / 'added').write_bytes(b'added later')

    snapshot = _family().load(root, LAYOUT, journal_id=JOURNAL)
    snapshot.restore_files('index_control')
    snapshot.restore_tree('projects')

    assert (live / 'pointer').read_bytes() == b'pointer before'
    assert not (live / 'marker').exists()
    assert sorted(path.name for path in (live / 'projects').iterdir()) == ['one']
    assert (live / 'projects' / 'one' / 'store.enc').read_bytes() == b'store before'


def test_restore_removes_a_tree_that_did_not_exist(tmp_path):
    live = tmp_path / 'live'
    live.mkdir()
    capture = _capture(tmp_path)
    capture.copy_tree('projects', live / 'projects')
    capture.seal()
    (live / 'projects').mkdir()
    (live / 'projects' / 'added').write_bytes(b'added later')

    _family().load(capture.root, LAYOUT, journal_id=JOURNAL).restore_tree('projects')

    assert not (live / 'projects').exists()


def test_a_snapshot_never_reuses_an_existing_directory(tmp_path):
    (tmp_path / 'work' / 'snapshot').mkdir(parents=True)
    with pytest.raises(SnapshotError, match='restore recovery snapshot already exists'):
        _capture(tmp_path)


def test_a_snapshot_cannot_seal_before_every_tree_is_copied(tmp_path):
    capture = _capture(tmp_path)
    with pytest.raises(ValueError, match='projects'):
        capture.seal()
    assert not (capture.root / 'manifest.json').exists()


def test_capture_refuses_a_section_outside_its_layout(tmp_path):
    capture = _capture(tmp_path)
    with pytest.raises(ValueError, match='not a row section'):
        capture.copy_files('canonical_files', ())
    with pytest.raises(ValueError, match='not a row section'):
        capture.record('projects', ())
    with pytest.raises(ValueError, match='not a tree section'):
        capture.copy_tree('index', tmp_path)


@pytest.mark.parametrize(('mutate', 'refusal'), [
    (lambda manifest: manifest.pop('index_control'), 'section index_control is invalid'),
    (lambda manifest: manifest.update(index='rows'), 'section index is invalid'),
    (lambda manifest: manifest['index_control'].append('row'), 'section index_control is invalid'),
    (lambda manifest: manifest['index_control'][0].update(name=7), 'section index_control is invalid'),
    (lambda manifest: manifest['index_control'][0].update(target=7), 'section index_control is invalid'),
    (lambda manifest: manifest['index_control'][0].update(existed=1), 'section index_control is invalid'),
    (lambda manifest: manifest.pop('projects'), 'projects metadata is invalid'),
    (lambda manifest: manifest['projects'].update(target=7), 'projects metadata is invalid'),
    (lambda manifest: manifest['projects'].update(existed=1), 'projects metadata is invalid'),
])
def test_loading_refuses_a_manifest_that_lost_its_shape(tmp_path, mutate, refusal):
    _live, root = _sealed(tmp_path)
    _reseal(root, mutate)
    with pytest.raises(SnapshotError, match=f'restore recovery journal {refusal}'):
        _family().load(root, LAYOUT, journal_id=JOURNAL)


def test_loading_refuses_a_recorded_copy_that_is_gone(tmp_path):
    _live, root = _sealed(tmp_path)
    (root / 'index-control' / 'pointer').unlink()
    with pytest.raises(SnapshotError, match='restore recovery snapshot is incomplete'):
        _family().load(root, LAYOUT, journal_id=JOURNAL)


def test_loading_refuses_a_recorded_tree_that_is_gone(tmp_path):
    _live, root = _sealed(tmp_path)
    shutil.rmtree(root / 'projects')
    with pytest.raises(SnapshotError, match='restore recovery projects snapshot is incomplete'):
        _family().load(root, LAYOUT, journal_id=JOURNAL)


def test_a_failed_copy_names_the_section_it_stopped_in(tmp_path, monkeypatch):
    import daecore._atomic_file as atomic

    live, root = _sealed(tmp_path)
    snapshot = _family().load(root, LAYOUT, journal_id=JOURNAL)
    monkeypatch.setattr(atomic, 'atomic_copy_file', lambda _source, _target: False)

    with pytest.raises(SnapshotError, match='could not restore index control from rollback'):
        snapshot.restore_files('index_control')
    capture = _family().capture(tmp_path / 'work' / 'second', LAYOUT, journal_id=JOURNAL, owner_home=tmp_path)
    with pytest.raises(SnapshotError, match='could not capture index control for rollback'):
        capture.copy_files('index_control', (live / 'pointer',))


def test_an_unpublished_manifest_leaves_no_rollback_source(tmp_path, monkeypatch):
    import daecore._atomic_file as atomic

    def refused(*_args, **_kwargs):
        raise OSError('the disk refused the manifest')

    capture = _capture(tmp_path)
    capture.copy_tree('projects', tmp_path / 'absent')
    monkeypatch.setattr(atomic, 'publish_bytes', refused)
    with pytest.raises(SnapshotError, match='restore recovery journal could not be published'):
        capture.seal()
    assert not (capture.root / 'manifest.json').exists()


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
