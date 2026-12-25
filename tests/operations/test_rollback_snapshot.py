"""Rollback snapshots hold what restore needs, and readers keep them until the final dependency ends."""

import contextlib
import json
import os
import shutil
import stat

import pytest

from daecore.operation_files import collection
from daecore.operations.rollback_snapshot import (
    RollbackSnapshotFamily,
    SnapshotLayout,
    rollback_journal_hash,
)
from daecore.private_files import control_refusal
from tests._helpers.access import grant_others_write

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


def _load(root, home):
    return _family().load(root, LAYOUT, journal_id=JOURNAL, owner_home=home)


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

    snapshot = _load(root, tmp_path)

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

    snapshot = _load(root, tmp_path)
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

    _load(capture.root, tmp_path).restore_tree('projects')

    assert not (live / 'projects').exists()


def _directory_alias(link, target):
    if os.name == 'nt':
        import _winapi

        _winapi.CreateJunction(str(target), str(link))
    else:
        link.symlink_to(target, target_is_directory=True)


def test_restore_replaces_a_linked_file_without_writing_through_it(tmp_path):
    live, root = _sealed(tmp_path)
    protected = tmp_path / 'protected'
    protected.write_bytes(b'protected original')
    (live / 'pointer').unlink()
    (live / 'pointer').hardlink_to(protected)

    _load(root, tmp_path).restore_files('index_control')

    assert (live / 'pointer').read_bytes() == b'pointer before'
    assert protected.read_bytes() == b'protected original'


def test_restore_frees_each_file_before_copying_its_replacement(tmp_path, monkeypatch):
    """A snapshot budgets one copy of each file, so rollback cannot need a second beside the current one."""
    import daecore._atomic_file as atomic

    live, root = _sealed(tmp_path)
    (live / 'pointer').write_bytes(b'pointer after')
    snapshot = _load(root, tmp_path)
    copy_file = atomic.atomic_copy_file
    still_present = []

    def observed(source, target, **options):
        still_present.append(target.exists())
        return copy_file(source, target, **options)

    monkeypatch.setattr(atomic, 'atomic_copy_file', observed)
    snapshot.restore_files('index_control')

    assert still_present == [False]
    assert (live / 'pointer').read_bytes() == b'pointer before'


def test_a_snapshot_of_another_home_never_needs_the_shared_publication_owner(tmp_path, monkeypatch):
    """Rollback of a home the environment does not name works when the shared directory cannot be made."""
    not_a_directory = tmp_path / 'not-a-directory'
    not_a_directory.write_bytes(b'')
    monkeypatch.setenv('DAECORE_HOME', str(tmp_path / 'environment-home'))
    monkeypatch.setenv('LOCALAPPDATA', str(not_a_directory))
    monkeypatch.setenv('XDG_STATE_HOME', str(not_a_directory))

    live, root = _sealed(tmp_path)
    (live / 'pointer').write_bytes(b'pointer after')
    _load(root, tmp_path).restore_files('index_control')

    assert (live / 'pointer').read_bytes() == b'pointer before'


def test_a_target_outside_the_home_keeps_its_shared_publication_owner(tmp_path):
    """An external index is not the home's to publish into, and its pointer must still come back."""
    home, external = tmp_path / 'home', tmp_path / 'external-index'
    home.mkdir()
    external.mkdir()
    (external / 'pointer').write_bytes(b'pointer before')
    capture = _family().capture(home / 'work' / 'snapshot', LAYOUT, journal_id=JOURNAL, owner_home=home)
    capture.copy_files('index_control', (external / 'pointer',))
    capture.copy_tree('projects', home / 'projects')
    capture.seal()
    (external / 'pointer').write_bytes(b'pointer after')

    _load(capture.root, home).restore_files('index_control')

    assert (external / 'pointer').read_bytes() == b'pointer before'


def test_capture_makes_the_homes_own_folders_private(tmp_path):
    """A group-writable umask leaves an update's folders failing the custody its snapshot needs."""
    home = tmp_path / 'home'
    journal = home / 'recovery' / 'updates' / JOURNAL
    journal.mkdir(parents=True)
    for folder in (home / 'recovery', home / 'recovery' / 'updates', journal):
        grant_others_write(folder)
    assert control_refusal(journal) is not None

    capture = _family().capture(journal / 'stage', LAYOUT, journal_id=JOURNAL, owner_home=home)

    assert capture.root.is_dir()
    assert control_refusal(journal) is None


def test_capture_never_changes_the_home_itself(tmp_path):
    """Who may reach the home is the operator's setting; only the folders below it are Daecore's."""
    home = tmp_path / 'home'
    (home / 'recovery').mkdir(parents=True)
    grant_others_write(home)

    # POSIX refuses here because an ancestor fails custody; Windows checks only the snapshot's parent.
    with contextlib.suppress(OSError):
        _family().capture(home / 'recovery' / 'stage', LAYOUT, journal_id=JOURNAL, owner_home=home)

    assert control_refusal(home) is not None


def test_capture_refuses_a_directory_alias(tmp_path):
    outside = tmp_path / 'outside'
    outside.mkdir()
    (outside / 'secret').write_bytes(b'not part of this home')
    live = tmp_path / 'live'
    live.mkdir()
    _directory_alias(live / 'projects', outside)

    capture = _capture(tmp_path)
    with pytest.raises(OSError):
        capture.copy_tree('projects', live / 'projects')


def test_restore_refuses_to_follow_a_directory_alias(tmp_path):
    live, root = _sealed(tmp_path)
    outside = tmp_path / 'outside'
    outside.mkdir()
    (outside / 'kept').write_bytes(b'not part of this home')
    shutil.rmtree(live / 'projects')
    _directory_alias(live / 'projects', outside)

    with pytest.raises(OSError):
        _load(root, tmp_path).restore_tree('projects')

    assert (outside / 'kept').read_bytes() == b'not part of this home'


@pytest.mark.skipif(os.name == 'nt', reason='POSIX permission bits')
def test_snapshots_and_restored_trees_are_private(tmp_path):
    live, root = _sealed(tmp_path)
    assert stat.S_IMODE(root.stat().st_mode) == 0o700
    assert stat.S_IMODE((root / 'projects').stat().st_mode) == 0o700

    _load(root, tmp_path).restore_tree('projects')

    assert stat.S_IMODE((live / 'projects').stat().st_mode) == 0o700
    assert stat.S_IMODE((live / 'projects' / 'one' / 'store.enc').stat().st_mode) == 0o600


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
        _load(root, tmp_path)


def test_loading_refuses_a_recorded_copy_that_is_gone(tmp_path):
    _live, root = _sealed(tmp_path)
    (root / 'index-control' / 'pointer').unlink()
    with pytest.raises(SnapshotError, match='restore recovery snapshot is incomplete'):
        _load(root, tmp_path)


def test_loading_refuses_a_recorded_tree_that_is_gone(tmp_path):
    _live, root = _sealed(tmp_path)
    shutil.rmtree(root / 'projects')
    with pytest.raises(SnapshotError, match='restore recovery projects snapshot is incomplete'):
        _load(root, tmp_path)


def test_a_failed_copy_names_the_section_it_stopped_in(tmp_path, monkeypatch):
    import daecore._atomic_file as atomic

    live, root = _sealed(tmp_path)
    snapshot = _load(root, tmp_path)
    monkeypatch.setattr(atomic, 'atomic_copy_file', lambda *_args, **_kwargs: False)

    capture = _family().capture(tmp_path / 'work' / 'second', LAYOUT, journal_id=JOURNAL, owner_home=tmp_path)
    with pytest.raises(SnapshotError, match='could not capture index control for rollback'):
        capture.copy_files('index_control', (live / 'pointer',))
    with pytest.raises(SnapshotError, match='could not restore index control from rollback'):
        snapshot.restore_files('index_control')


def test_a_rollback_that_failed_after_freeing_a_file_runs_again_from_the_snapshot(tmp_path, monkeypatch):
    """Rollback gives up atomic replacement because the snapshot, not the current file, is its source."""
    import daecore._atomic_file as atomic

    live, root = _sealed(tmp_path)
    (live / 'pointer').write_bytes(b'pointer after')
    with monkeypatch.context() as failing:
        failing.setattr(atomic, 'atomic_copy_file', lambda *_args, **_kwargs: False)
        with pytest.raises(SnapshotError):
            _load(root, tmp_path).restore_files('index_control')
    assert not (live / 'pointer').exists()

    _load(root, tmp_path).restore_files('index_control')

    assert (live / 'pointer').read_bytes() == b'pointer before'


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
        collection.collect(tmp_path)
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
