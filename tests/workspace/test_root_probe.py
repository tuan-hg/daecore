"""Physical identity distinguishes renames from copies without reading content."""
import os
import shutil

import pytest

from daecore.workspace.filesystem import inspect_folder, inspect_root, root_identity


def test_a_folder_the_app_recreated_is_the_same_folder(tmp_path):
    folder = tmp_path / 'memory'
    folder.mkdir()
    identity = root_identity(folder)
    folder.rmdir()
    folder.mkdir()

    observed = inspect_folder(str(folder), identity)

    assert observed.state == 'present' and observed.identity == root_identity(folder)


def test_a_folder_moved_away_counts_as_absent(tmp_path):
    folder = tmp_path / 'memory'
    folder.mkdir()
    identity = root_identity(folder)
    folder.rename(tmp_path / 'elsewhere')

    assert inspect_folder(str(folder), identity).state == 'missing'


def test_a_folder_never_identified_is_unverified_under_an_empty_parent(tmp_path):
    observed = inspect_folder(str(tmp_path / 'memory'))  # Perhaps a mount point with nothing mounted.

    assert observed.state == 'inaccessible' and 'unverified' in observed.detail


def test_a_folder_never_identified_is_absent_when_its_parent_still_holds_something(tmp_path):
    (tmp_path / 'sibling').mkdir()

    assert inspect_folder(str(tmp_path / 'memory')).state == 'missing'


def test_a_folder_never_identified_is_judged_by_the_nearest_surviving_parent(tmp_path):
    (tmp_path / 'sibling').mkdir()

    assert inspect_folder(str(tmp_path / 'project' / 'memory')).state == 'missing'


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

    assert inspect_folder(str(link / 'memory')).state == 'inaccessible'


def test_a_file_where_a_folder_stood_counts_as_absent(tmp_path):
    folder = tmp_path / 'memory'
    folder.mkdir()
    identity = root_identity(folder)
    folder.rmdir()
    folder.write_text('not a folder', encoding='utf-8')

    assert inspect_folder(str(folder), identity).state == 'missing'


def test_original_alias_reports_the_canonical_moved_directory(tmp_path):
    root = tmp_path / 'original'
    root.mkdir()
    identity = root_identity(root)
    moved = tmp_path / 'moved'
    root.rename(moved)
    try:
        root.symlink_to(moved, target_is_directory=True)
    except OSError as exc:
        pytest.skip(f'directory symlink unavailable: {exc}')
    observed = inspect_root(str(root), identity)
    assert observed.state == 'present' and observed.identity == identity
    assert os.path.normcase(observed.path) == os.path.normcase(str(moved.resolve()))


def test_real_missing_root_is_distinct_from_an_unverified_volume(tmp_path):
    root = tmp_path / 'root'
    root.mkdir()
    identity = root_identity(root)
    root.rmdir()
    assert inspect_root(str(root), identity).state == 'missing'
    assert inspect_root(str(root)).state == 'inaccessible'


def test_real_rename_preserves_identity_but_copy_cannot_take_it(tmp_path):
    root = tmp_path / 'original'
    root.mkdir()
    (root / 'document.txt').write_text('the same contents')
    identity = root_identity(root)
    copied = tmp_path / 'copy'
    shutil.copytree(root, copied)
    moved = tmp_path / 'renamed'
    root.rename(moved)
    observed = inspect_root(str(root), identity)
    assert root_identity(copied) != identity
    if getattr(moved.stat(), 'st_birthtime_ns', 0):
        assert observed.state == 'present'
        assert os.path.samefile(observed.path, moved)
        assert observed.identity == identity
    else:
        assert observed.state == 'missing'  # no incarnation proof on this filesystem
    shutil.rmtree(moved)
    copied.rename(root)
    assert inspect_root(str(root), identity).state == 'replaced'


def test_permission_error_cannot_be_called_missing(tmp_path, monkeypatch):
    from pathlib import Path

    root = tmp_path / 'root'
    root.mkdir()
    identity = root_identity(root)
    original = Path.stat

    def denied(path, *args, **kwargs):
        if path == root:
            raise PermissionError('volume denied')
        return original(path, *args, **kwargs)

    monkeypatch.setattr(Path, 'stat', denied)
    assert inspect_root(str(root), identity).state == 'inaccessible'


def test_readable_attributes_do_not_hide_a_denied_root_listing(tmp_path, monkeypatch):
    from pathlib import Path

    root = tmp_path / 'root'
    root.mkdir()
    identity = root_identity(root)
    scan = os.scandir

    def denied(path):
        if Path(path) == root:
            raise PermissionError('root listing denied')
        return scan(path)

    monkeypatch.setattr(os, 'scandir', denied)
    observed = inspect_root(str(root), identity)
    assert observed.state == 'inaccessible' and 'listing denied' in observed.detail


def test_root_without_traversal_permission_is_unavailable(tmp_path, monkeypatch):
    from pathlib import Path

    root = tmp_path / 'root'
    root.mkdir()
    identity = root_identity(root)
    access = os.access
    monkeypatch.setattr(os, 'access', lambda path, mode: False if Path(path) == root else access(path, mode))
    observed = inspect_root(str(root), identity)
    assert observed.state == 'inaccessible' and 'traversed' in observed.detail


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
    observed = inspect_root(str(root), identity)
    assert observed.state == 'present' and os.path.samefile(observed.path, destination)
