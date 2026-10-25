"""Recovery copies preserve bytes while refusing mutable destination aliases."""
import os
import stat

import pytest

from daecore.private_files import create_private_directory
from daecore.tree_copy import copy_private_file, copy_private_tree, remove_control_tree


def test_copy_tree_exclusions_match_exact_relative_paths_at_each_depth(tmp_path):
    source, target = tmp_path / 'source', tmp_path / 'target'
    (source / 'nested/cache').mkdir(parents=True)
    (source / 'control').write_bytes(b'root control')
    (source / 'nested/control').write_bytes(b'nested data with the same name')
    (source / 'nested/cache/bytecode').write_bytes(b'disposable')
    create_private_directory(target)
    (target / 'control').write_bytes(b'destination control')
    copy_private_tree(source, target, excluded=frozenset({'control', 'nested/cache'}))
    assert (target / 'control').read_bytes() == b'destination control'
    assert (target / 'nested/control').read_bytes() == b'nested data with the same name'
    assert not (target / 'nested/cache').exists()
    assert (source / 'nested/cache/bytecode').read_bytes() == b'disposable'


def _alias(path, target):
    if os.name == 'nt':
        import _winapi
        _winapi.CreateJunction(str(target), str(path))
    else:
        path.symlink_to(target, target_is_directory=True)


@pytest.mark.parametrize('location', ['root', 'child'])
def test_copy_tree_refuses_destination_aliases_without_writing_outside(tmp_path, location):
    source, target, outside = [tmp_path / name for name in ('source', 'target', 'outside')]
    source.mkdir()
    outside.mkdir()
    (source / 'nested').mkdir()
    (source / 'nested' / 'secret').write_bytes(b'private contents')
    if location == 'root':
        _alias(target, outside)
    else:
        create_private_directory(target)
        _alias(target / 'nested', outside)
    with pytest.raises(OSError):
        copy_private_tree(source, target)
    assert list(outside.iterdir()) == []


def test_copy_file_refuses_existing_hardlink_and_tree_copy_preserves_bytes(tmp_path):
    source, target = tmp_path / 'source', tmp_path / 'target'
    source.mkdir()
    (source / 'nested').mkdir()
    payload = b'private contents' * 10000
    (source / 'nested' / 'secret').write_bytes(payload)
    create_private_directory(target)
    copy_private_tree(source, target)
    assert (target / 'nested' / 'secret').read_bytes() == payload
    sentinel = tmp_path / 'unrelated'
    sentinel.write_bytes(b'keep')
    os.link(sentinel, target / 'occupied')
    with pytest.raises(FileExistsError):
        copy_private_file(source / 'nested' / 'secret', target / 'occupied')
    assert sentinel.read_bytes() == b'keep'


def test_an_interrupted_copy_resumes_instead_of_leaving_a_partial_target(tmp_path, monkeypatch):
    """A copy killed before publication must not occupy the final name."""
    source, target = tmp_path / 'source', tmp_path / 'target'
    source.mkdir()
    payload = b'private contents' * 10000
    (source / 'store.enc').write_bytes(payload)
    create_private_directory(target)

    def crash(_fd):
        raise KeyboardInterrupt

    with monkeypatch.context() as patch:
        patch.setattr(os, 'fsync', crash)
        with pytest.raises(KeyboardInterrupt):
            copy_private_file(source / 'store.enc', target / 'store.enc')
    assert not (target / 'store.enc').exists()
    copy_private_file(source / 'store.enc', target / 'store.enc')
    assert (target / 'store.enc').read_bytes() == payload
    assert [path.name for path in target.iterdir()] == ['store.enc']


def test_a_copy_never_removes_a_restored_entry_named_like_its_staging(tmp_path):
    """A restored payload may carry any name, another copy's staging name included."""
    source, target = tmp_path / 'source', tmp_path / 'target'
    source.mkdir()
    for name, body in [('.data.recovering', b'restored first'), ('data', b'restored second')]:
        (source / name).write_bytes(body)
    create_private_directory(target)

    for name in ('.data.recovering', 'data'):
        copy_private_file(source / name, target / name)

    assert {path.name: path.read_bytes() for path in target.iterdir()} == {
        '.data.recovering': b'restored first', 'data': b'restored second',
    }


def test_remove_tree_does_not_descend_a_directory_alias(tmp_path):
    target, outside = tmp_path / 'target', tmp_path / 'outside'
    create_private_directory(target)
    outside.mkdir()
    (outside / 'keep').write_bytes(b'keep')
    _alias(target / 'alias', outside)
    remove_control_tree(target)
    assert not target.exists()
    assert (outside / 'keep').read_bytes() == b'keep'


@pytest.mark.skipif(os.name == 'nt', reason='POSIX executable permissions')
@pytest.mark.parametrize('copy_tree', [False, True])
def test_private_copies_preserve_only_owner_execute(tmp_path, copy_tree):
    source, target = tmp_path / 'source', tmp_path / 'target'
    source.mkdir()
    create_private_directory(target)
    for name, mode in [('program', 0o7755), ('data', 0o7644)]:
        path = source / name
        path.write_bytes(b'copied bytes')
        path.chmod(mode)
    if copy_tree:
        copy_private_tree(source, target)
    else:
        for path in source.iterdir():
            copy_private_file(path, target / path.name)
    for name, expected in [('program', 0o700), ('data', 0o600)]:
        assert stat.S_IMODE((target / name).stat().st_mode) == expected
        assert (target / name).read_bytes() == b'copied bytes'


@pytest.mark.skipif(os.name == 'nt', reason='POSIX descriptor-relative namespace substitution')
def test_copy_stays_with_the_opened_destination_when_its_name_moves(tmp_path, monkeypatch):
    source, target, moved = [tmp_path / name for name in ('source', 'target', 'moved')]
    source.mkdir()
    (source / 'data').write_bytes(b'owned bytes')
    create_private_directory(target)
    open_file = os.open

    def redirect(path, flags, *args, **kwargs):
        if path == 'data' and not flags & os.O_CREAT:
            target.rename(moved)
            target.mkdir()
            (target / 'data').write_bytes(b'unrelated')
        return open_file(path, flags, *args, **kwargs)

    monkeypatch.setattr(os, 'open', redirect)
    copy_private_tree(source, target)
    assert (moved / 'data').read_bytes() == b'owned bytes'
    assert (target / 'data').read_bytes() == b'unrelated'
