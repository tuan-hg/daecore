"""Strict filesystem observations preserve absence without hiding uncertainty."""
from __future__ import annotations

import errno
import os
from pathlib import Path

import pytest

from daecore import file_probe


@pytest.mark.parametrize('probe', [
    file_probe.path_exists, file_probe.path_is_file, file_probe.path_is_dir, file_probe.path_is_symlink,
    *([file_probe.path_is_junction] if os.name == 'nt' else []),
])
@pytest.mark.parametrize('fault', [errno.EACCES, errno.EIO, errno.ENOTDIR])
def test_inspection_fault_is_never_absence(tmp_path, monkeypatch, probe, fault):
    target = tmp_path / 'protected'
    original = os.stat

    def inspect(path, *args, **kwargs):
        if not isinstance(path, int) and Path(path) == target:
            raise OSError(fault, 'cannot inspect', str(target))
        return original(path, *args, **kwargs)

    monkeypatch.setattr(os, 'stat', inspect)
    with pytest.raises(OSError) as raised:
        probe(target)
    assert raised.value.errno == fault


def test_absence_and_observed_types_remain_distinct(tmp_path):
    missing = tmp_path / 'missing'
    regular = tmp_path / 'file'
    regular.write_text('data')
    assert not file_probe.path_exists(missing)
    assert not file_probe.path_is_file(missing)
    assert not file_probe.path_is_dir(missing)
    assert file_probe.path_exists(regular)
    assert file_probe.path_is_file(regular)
    assert not file_probe.path_is_dir(regular)
    assert file_probe.path_is_dir(tmp_path)
    assert not file_probe.path_is_file(tmp_path)


def _directory_link(path, target):
    if os.name == 'nt':
        import _winapi

        _winapi.CreateJunction(str(target), str(path))
    else:
        path.symlink_to(target, target_is_directory=True)


def test_link_following_is_an_explicit_presence_choice(tmp_path):
    link = tmp_path / 'link'
    target = tmp_path / 'target'
    target.mkdir()
    _directory_link(link, target)
    target.rmdir()
    assert not file_probe.path_exists(link)
    assert file_probe.path_exists(link, follow_symlinks=False)
    assert not file_probe.path_is_file(link, follow_symlinks=False)
    assert not file_probe.path_is_dir(link)


@pytest.mark.parametrize('pattern', ['*', '*.enc', '*/store.enc', '**/*', '**/*.enc', 'nested/', 'nested/store.enc'])
def test_scan_preserves_supported_pattern_membership(tmp_path, pattern):
    (tmp_path / 'nested').mkdir()
    (tmp_path / 'nested' / 'deep').mkdir()
    for relative in ['one.enc', '.hidden.enc', 'other', 'nested/store.enc', 'nested/deep/two.enc']:
        (tmp_path / relative).write_text(relative)
    assert set(file_probe.path_glob(tmp_path, pattern)) == set(tmp_path.glob(pattern))


def test_scan_missing_root_is_empty(tmp_path):
    assert list(file_probe.path_glob(tmp_path / 'missing', '*')) == []


@pytest.mark.parametrize('recursive', [False, True])
def test_scan_surfaces_root_and_nested_access_errors(tmp_path, monkeypatch, recursive):
    nested = tmp_path / 'nested'
    nested.mkdir()
    denied = nested if recursive else tmp_path
    original = os.scandir

    def scan(path):
        if Path(path) == denied:
            raise PermissionError(errno.EACCES, 'cannot enumerate', str(denied))
        return original(path)

    monkeypatch.setattr(os, 'scandir', scan)
    with pytest.raises(PermissionError):
        list(file_probe.path_glob(tmp_path, '**/*' if recursive else '*'))


def test_recursive_scan_preserves_platform_directory_link_behavior(tmp_path):
    real = tmp_path / 'real'
    real.mkdir()
    (real / 'store.enc').write_text('data')
    alias = tmp_path / 'alias'
    _directory_link(alias, real)
    assert set(file_probe.path_rglob(tmp_path, '*.enc')) == set(tmp_path.rglob('*.enc'))
    expected = {real / 'store.enc', alias / 'store.enc'} if os.name == 'nt' else {real / 'store.enc'}
    assert set(file_probe.path_rglob(tmp_path, '*.enc')) == expected
    assert set(file_probe.path_glob(tmp_path, 'alias/*.enc')) == {alias / 'store.enc'}


def test_walk_preserves_pruning_and_bottom_up_order(tmp_path):
    for name in ['keep', 'prune']:
        (tmp_path / name).mkdir()
        (tmp_path / name / 'file').write_text(name)
    visited = []
    for directory, directories, _files in file_probe.path_walk(tmp_path):
        directories[:] = [name for name in directories if name != 'prune']
        visited.append(Path(directory))
    assert visited == [tmp_path, tmp_path / 'keep']
    bottom_up = [Path(directory) for directory, _dirs, _files in file_probe.path_walk(tmp_path, topdown=False)]
    assert bottom_up[-1] == tmp_path
    assert set(bottom_up[:-1]) == {tmp_path / 'keep', tmp_path / 'prune'}


def test_walk_refuses_an_unobservable_entry_type(tmp_path, monkeypatch):
    hidden = tmp_path / 'hidden'
    hidden.mkdir()
    (hidden / 'retained').write_text('not an empty tree')
    original = os.stat

    def inspect(path, *args, **kwargs):
        if not isinstance(path, int) and Path(path) == hidden:
            raise PermissionError(errno.EACCES, 'unknown entry type', str(hidden))
        return original(path, *args, **kwargs)

    monkeypatch.setattr(os, 'stat', inspect)
    with pytest.raises(PermissionError, match='unknown entry type'):
        list(file_probe.path_walk(tmp_path))


def test_walk_surfaces_nested_scan_failure(tmp_path, monkeypatch):
    hidden = tmp_path / 'hidden'
    hidden.mkdir()
    original = os.scandir

    def scan(path):
        if Path(path) == hidden:
            raise PermissionError(errno.EACCES, 'unknown contents', str(hidden))
        return original(path)

    monkeypatch.setattr(os, 'scandir', scan)
    with pytest.raises(PermissionError, match='unknown contents'):
        list(file_probe.path_walk(tmp_path))
