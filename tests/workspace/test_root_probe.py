"""Physical identity distinguishes renames from copies without reading content."""
import os
import shutil

import pytest

from daecore.workspace.filesystem import root_identity
from daecore.workspace.probes import probe_workspaces
from daecore.workspace.registry import WorkspaceEntry


def _check(path, identity='', *, folder=False):
    entry = WorkspaceEntry('ws-abcdefgh', 'root', str(path), root_identity=identity)
    return probe_workspaces([entry], folder=folder)[entry.workspace_id]


def test_a_folder_the_app_recreated_is_the_same_folder(tmp_path):
    folder = tmp_path / 'memory'
    folder.mkdir()
    identity = root_identity(folder)
    folder.rmdir()
    folder.mkdir()

    observed = _check(folder, identity, folder=True)

    assert observed.state == 'present' and observed.identity == root_identity(folder)


def test_a_folder_moved_away_counts_as_absent(tmp_path):
    folder = tmp_path / 'memory'
    folder.mkdir()
    identity = root_identity(folder)
    folder.rename(tmp_path / 'elsewhere')

    assert _check(folder, identity, folder=True).state == 'missing'


def test_a_folder_never_identified_is_unverified_under_an_empty_parent(tmp_path):
    observed = _check(tmp_path / 'memory', folder=True)  # Perhaps a mount point with nothing mounted.

    assert observed.state == 'inaccessible' and 'unverified' in observed.detail


def test_a_folder_never_identified_is_absent_when_its_parent_still_holds_something(tmp_path):
    (tmp_path / 'sibling').mkdir()

    assert _check(tmp_path / 'memory', folder=True).state == 'missing'


def test_a_folder_never_identified_is_judged_by_the_nearest_surviving_parent(tmp_path):
    (tmp_path / 'sibling').mkdir()

    assert _check(tmp_path / 'project' / 'memory', folder=True).state == 'missing'


def test_a_folder_behind_a_broken_link_stays_unverified(tmp_path):
    drive = tmp_path / 'drive'
    drive.mkdir()
    link = tmp_path / 'link'
    if os.name == 'nt':
        import _winapi

        _winapi.CreateJunction(str(drive), str(link))
    else:
        link.symlink_to(drive, target_is_directory=True)
    drive.rmdir()

    assert _check(link / 'memory', folder=True).state == 'inaccessible'


def test_a_file_where_a_folder_stood_counts_as_absent(tmp_path):
    folder = tmp_path / 'memory'
    folder.mkdir()
    identity = root_identity(folder)
    folder.rmdir()
    folder.write_text('not a folder', encoding='utf-8')

    assert _check(folder, identity, folder=True).state == 'missing'


def test_original_alias_reports_the_canonical_moved_directory(tmp_path):
    root = tmp_path / 'original'
    root.mkdir()
    identity = root_identity(root)
    moved = tmp_path / 'moved'
    root.rename(moved)
    try:
        root.symlink_to(moved, target_is_directory=True)
    except OSError as exc:
        if os.name != 'nt' or exc.winerror != 1314:
            raise
        import _winapi

        _winapi.CreateJunction(str(moved), str(root))
    observed = _check(root, identity)
    assert observed.state == 'present' and observed.identity == identity
    assert os.path.normcase(observed.path) == os.path.normcase(str(moved.resolve()))


def test_real_missing_root_is_distinct_from_an_unverified_volume(tmp_path):
    root = tmp_path / 'root'
    root.mkdir()
    identity = root_identity(root)
    root.rmdir()
    assert _check(root, identity).state == 'missing'
    assert _check(root).state == 'inaccessible'


def test_real_rename_preserves_identity_but_copy_cannot_take_it(tmp_path):
    root = tmp_path / 'original'
    root.mkdir()
    (root / 'document.txt').write_text('the same contents')
    identity = root_identity(root)
    copied = tmp_path / 'copy'
    shutil.copytree(root, copied)
    moved = tmp_path / 'renamed'
    root.rename(moved)
    observed = _check(root, identity)
    assert root_identity(copied) != identity
    if getattr(moved.stat(), 'st_birthtime_ns', 0):
        assert observed.state == 'present'
        assert os.path.samefile(observed.path, moved)
        assert observed.identity == identity
    else:
        assert observed.state == 'missing'  # no incarnation proof on this filesystem
    shutil.rmtree(moved)
    copied.rename(root)
    assert _check(root, identity).state == 'replaced'


@pytest.mark.skipif(os.name == 'nt', reason='POSIX directory traversal')
def test_root_without_traversal_permission_is_unavailable(tmp_path):
    root = tmp_path / 'root'
    root.mkdir()
    identity = root_identity(root)
    root.chmod(0o400)
    try:
        assert not os.access(root, os.X_OK)
        observed = _check(root, identity)
        assert observed.state == 'inaccessible' and 'traversed' in observed.detail
    finally:
        root.chmod(0o700)


@pytest.mark.skipif(os.name != 'nt', reason='Windows file-id lookup')
def test_windows_identity_lookup_finds_a_move_outside_nearby_discovery(tmp_path):
    parent = tmp_path / 'before'
    parent.mkdir()
    root = parent / 'root'
    root.mkdir()
    identity = root_identity(root)
    destination = tmp_path / 'elsewhere' / 'root'
    destination.parent.mkdir()
    root.rename(destination)
    observed = _check(root, identity)
    assert observed.state == 'present' and os.path.samefile(observed.path, destination)
