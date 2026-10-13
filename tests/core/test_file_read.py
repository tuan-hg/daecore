"""Untrusted metadata stays bounded even when its pathname changes."""
import os
from pathlib import Path

import pytest

from daecore import file_read


@pytest.mark.parametrize('size', [0, 1, 64, 65])
def test_read_budget_includes_empty_and_exact_boundary(tmp_path, size):
    path = tmp_path / 'record'
    path.write_bytes(b'x' * size)
    if size <= 64:
        assert file_read.read_bounded_regular(path, max_bytes=64) == b'x' * size
    else:
        with pytest.raises(OSError, match='byte limit'):
            file_read.read_bounded_regular(path, max_bytes=64)


def test_growth_is_bounded_during_the_read(tmp_path, monkeypatch):
    path = tmp_path / 'record'
    path.write_bytes(b'initial')
    read = file_read.os.read
    sizes = []

    def grow(fd, size):
        sizes.append(size)
        with path.open('ab') as stream:
            stream.write(b'x' * 1000)
        return read(fd, size)

    monkeypatch.setattr(file_read.os, 'read', grow)
    with pytest.raises(OSError, match='byte limit'):
        file_read.read_bounded_regular(path, max_bytes=64)
    assert sum(sizes) == 65


def test_replacement_before_open_cannot_return_the_other_file(tmp_path, monkeypatch):
    path, other = tmp_path / 'record', tmp_path / 'other'
    path.write_bytes(b'first')
    other.write_bytes(b'other')
    original = Path.lstat

    def replace(target, *args, **kwargs):
        info = original(target, *args, **kwargs)
        if target.name == path.name and other.exists():
            os.replace(other, path)
        return info

    monkeypatch.setattr(Path, 'lstat', replace)
    with pytest.raises(OSError, match='changed'):
        file_read.read_bounded_regular(path, max_bytes=64)


def test_disappearance_at_open_preserves_file_not_found_error(tmp_path, monkeypatch):
    path = tmp_path / 'record'
    path.write_bytes(b'initial')
    original = Path.lstat

    def remove(target, *args, **kwargs):
        info = original(target, *args, **kwargs)
        if target.name == path.name:
            target.unlink()
        return info

    monkeypatch.setattr(Path, 'lstat', remove)
    with pytest.raises(FileNotFoundError):
        file_read.read_bounded_regular(path, max_bytes=64)


def test_link_is_refused_before_open(tmp_path, monkeypatch):
    target, link = tmp_path / 'target', tmp_path / 'link'
    target.write_bytes(b'private')
    try:
        link.symlink_to(target)
    except OSError as exc:
        pytest.skip(f'host cannot create symbolic links: {exc}')
    monkeypatch.setattr(os, 'read', lambda *_: pytest.fail('link reached read'))
    with pytest.raises(OSError, match='regular file'):
        file_read.read_bounded_regular(link, max_bytes=64)


@pytest.mark.skipif(os.name == 'nt', reason='POSIX FIFO replacement')
def test_fifo_swapped_at_open_does_not_wait_for_a_writer(tmp_path, monkeypatch):
    path = tmp_path / 'record'
    path.write_bytes(b'first')
    original = Path.lstat
    replaced = False

    def replace(target, *args, **kwargs):
        nonlocal replaced
        info = original(target, *args, **kwargs)
        if target.name == path.name and not replaced:
            replaced = True
            path.unlink()
            os.mkfifo(path)
        return info

    monkeypatch.setattr(Path, 'lstat', replace)
    with pytest.raises(OSError, match='regular file'):
        file_read.read_bounded_regular(path, max_bytes=64)


def test_copy_refuses_redirected_output_parent_before_writing(tmp_path):
    from tests.core.test_rooted_file_read import _alias

    source, outside, alias = tmp_path / 'source', tmp_path / 'outside', tmp_path / 'alias'
    source.write_bytes(b'approved source bytes')
    outside.mkdir()
    _alias(alias, outside)
    with pytest.raises(OSError):
        file_read.copy_bounded_regular(source, alias / 'output', max_bytes=64)
    assert list(outside.iterdir()) == []


def test_copy_keeps_its_output_directory_until_finished(tmp_path, monkeypatch):
    import hashlib

    from tests.core.test_rooted_file_read import _alias

    source = tmp_path / 'source'
    content = b'copied bytes'
    source.write_bytes(content)
    selected, moved, outside = tmp_path / 'selected', tmp_path / 'moved', tmp_path / 'outside'
    selected.mkdir()
    outside.mkdir()
    read = os.read
    changed = []

    def swap(fd, size):
        if not changed:
            changed.append(True)
            if os.name == 'nt':
                with pytest.raises(OSError):
                    selected.rename(moved)
            else:
                selected.rename(moved)
                _alias(selected, outside)
        return read(fd, size)

    monkeypatch.setattr(os, 'read', swap)
    assert file_read.copy_bounded_regular(source, selected / 'output', max_bytes=64) == hashlib.sha256(content).hexdigest()
    assert changed
    assert ((selected if os.name == 'nt' else moved) / 'output').read_bytes() == content
    assert list(outside.iterdir()) == []
