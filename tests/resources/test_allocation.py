"""Real filesystem allocation remains distinct from file length and reclamation."""
import os
import stat
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

from daecore.resources import measure_resources


@pytest.mark.parametrize('as_root', [False, True])
def test_symbolic_link_metadata_is_counted_without_expanding_a_root(tmp_path, monkeypatch, as_root):
    # Supply POSIX lstat metadata on hosts that cannot create native symlinks.
    # The walk and allocation query still run through the public census.
    link = tmp_path / 'python'
    link.write_bytes(b'/outside/python')
    original = Path.lstat

    def link_metadata(path):
        info = original(path)
        if path != link:
            return info
        fields = {name: getattr(info, name) for name in dir(info) if name.startswith('st_')}
        return SimpleNamespace(**{**fields, 'st_mode': stat.S_IFLNK | 0o777, 'st_file_attributes': 0})

    monkeypatch.setattr(Path, 'lstat', link_metadata)
    result, _ = measure_resources((('Runtimes', link if as_root else tmp_path),))
    if as_root:
        assert result['state'] == 'partial' and result['files'] == 0
        assert result['issues'] == ['linked entries excluded']
    else:
        assert result['state'] == 'available' and result['issues'] == []
        assert result['unique_file_bytes'] == len(b'/outside/python')
        assert result['logical_file_bytes'] == len(b'/outside/python')
        assert result['files'] == result['file_paths'] == 1


@pytest.mark.skipif(os.name == 'nt', reason='native POSIX symbolic-link allocation')
@pytest.mark.parametrize('target_kind', ['file', 'directory', 'missing'])
def test_posix_census_counts_the_link_object_and_never_its_target(tmp_path, target_kind):
    root = tmp_path / 'owned'
    root.mkdir()
    target = tmp_path / 'outside'
    if target_kind == 'directory':
        target.mkdir()
        (target / 'payload').write_bytes(b'x' * 100_000)
    elif target_kind == 'file':
        target.write_bytes(b'x' * 100_000)
    link = root / 'python'
    link.symlink_to(target, target_is_directory=target_kind == 'directory')
    info = link.lstat()
    result, _ = measure_resources((('Runtimes', root),))
    assert result['state'] == 'available' and result['issues'] == []
    assert result['files'] == result['file_paths'] == 1
    assert result['unique_file_bytes'] == result['logical_file_bytes'] == info.st_size
    assert result['allocated_bytes'] == info.st_blocks * 512
    assert result['shared_allocated_bytes'] == 0


def test_file_allocation_uses_native_storage_instead_of_logical_length(tmp_path):
    path = tmp_path / 'sparse'
    path.touch()
    if os.name == 'nt':
        result = subprocess.run(['fsutil', 'sparse', 'setflag', str(path)], capture_output=True, timeout=10)
        if result.returncode:
            pytest.skip('test filesystem cannot create a sparse file: ' + result.stderr.decode(errors='replace'))
    with path.open('r+b') as handle:
        handle.seek(8 * 1024 * 1024)
        handle.write(b'x')
    result, _ = measure_resources((('Installation', tmp_path),))
    assert result['state'] == 'available'
    assert result['logical_file_bytes'] == 8 * 1024 * 1024 + 1
    if os.name == 'nt':
        # FSCTL_SET_SPARSE above explicitly establishes sparse storage.
        assert 0 < result['allocated_bytes'] < result['unique_file_bytes']
    else:
        # POSIX permits a filesystem to allocate the unwritten gap. Its native
        # block count, not an assumed sparse layout, is the allocation oracle.
        assert 0 < result['allocated_bytes'] == path.stat().st_blocks * 512
        assert result['allocated_bytes'] != result['unique_file_bytes']
    assert result['shared_allocated_bytes'] == 0


def test_linked_ancestor_cannot_pull_an_external_tree_into_measurement(tmp_path):
    source = tmp_path / 'outside'
    (source / 'nested').mkdir(parents=True)
    (source / 'nested' / 'file').write_bytes(b'preserve')
    alias = tmp_path / 'alias'
    if os.name == 'nt':
        subprocess.run(['cmd', '/d', '/c', 'mklink', '/J', str(alias), str(source)],
                       capture_output=True, check=True, timeout=10)
    else:
        alias.symlink_to(source, target_is_directory=True)
    result, _ = measure_resources((('Installation', alias / 'nested'),))
    assert result['state'] == 'partial'
    assert result['files'] == 0
    assert 'linked ancestor' in '; '.join(result['issues'])
    assert (source / 'nested' / 'file').read_bytes() == b'preserve'


@pytest.mark.skipif(os.name != 'nt', reason='Windows compressed-file allocation')
def test_compressed_file_uses_storage_allocation_instead_of_length(tmp_path):
    path = tmp_path / 'compressed'
    body = b'repeated text\n' * 100_000
    path.write_bytes(body)
    subprocess.run(['compact', '/C', '/Q', str(path)], capture_output=True, check=True, timeout=10)
    if not path.stat().st_file_attributes & 0x800:
        pytest.skip('test filesystem does not support file compression')
    result, _ = measure_resources((('Installation', tmp_path),))
    assert result['state'] == 'available'
    assert result['unique_file_bytes'] == len(body)
    assert 0 < result['allocated_bytes'] < len(body)
    assert path.read_bytes() == body
