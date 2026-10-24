"""Real filesystem allocation remains distinct from file length and reclamation."""
import os
import subprocess

import pytest

from daecore.resources import measure_resources


def test_sparse_file_allocation_is_not_its_logical_length(tmp_path):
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
    assert 0 < result['allocated_bytes'] < result['unique_file_bytes']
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
