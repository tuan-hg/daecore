"""Tree digests are durable journal values, and copies are proved before their identity is rebound."""

import pytest

from daecore.operations.tree_snapshot import tree_snapshot_sha256, verify_tree_copy
from daecore.private_files import create_private_directory
from daecore.tree_copy import copy_private_tree


def test_the_digest_recipe_stays_exact(tmp_path):
    """Update and relocation journals persist these values, so a changed recipe strands their recovery."""
    (tmp_path / 'a' / 'empty').mkdir(parents=True)
    (tmp_path / 'a' / 'one.txt').write_bytes(b'one')
    (tmp_path / 'top.bin').write_bytes(b'\x00\x01')

    assert tree_snapshot_sha256(tmp_path, label='tree') == (
        '2755519c6f4fd18f65e124b3a63686c8c33b5f722095f84be81f6dfd9e71ee50'
    )
    assert tree_snapshot_sha256(tmp_path, label='tree', excluded_relative_paths={'a/empty'}) == (
        '6dbbd6213e450165bdb15aede602296c8c129eb7987ce661b0aafc08aaaf6015'
    )


def test_verified_copy_binds_original_and_destination_file_identities(tmp_path):
    source, target = tmp_path / 'source', tmp_path / 'target'
    source.mkdir()
    create_private_directory(target)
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
    source, target = tmp_path / 'source', tmp_path / 'target'
    source.mkdir()
    target.mkdir()
    (source / 'record').write_bytes(b'original')
    (target / 'record').write_bytes(b'changed!')
    with pytest.raises(RuntimeError, match='does not match'):
        verify_tree_copy(source, target)
