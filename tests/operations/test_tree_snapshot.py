"""Tree digests are durable journal values, and a copy is described by the one pass that makes it."""

import pytest

from daecore.operations.tree_snapshot import (
    copy_tree_recorded,
    tree_entries_sha256,
    tree_snapshot_entries,
    tree_snapshot_sha256,
)
from daecore.private_files import create_private_directory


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


def _tree(root):
    (root / 'nested' / 'empty').mkdir(parents=True)
    (root / 'nested' / 'two.bin').write_bytes(b'\x00two')
    (root / 'record').write_bytes(b'original bytes')
    (root / 'skipped').write_bytes(b'left behind')
    return root


def test_a_recorded_copy_describes_the_source_exactly_as_a_walk_of_it_does(tmp_path):
    """The entries stand in for a second read of the source, so they must be what that read would find."""
    source, target = _tree(tmp_path / 'source'), tmp_path / 'target'
    create_private_directory(target)

    copied, entries = copy_tree_recorded(source, target, excluded=frozenset({'skipped'}))

    assert entries == tree_snapshot_entries(source, label='source', excluded_relative_paths={'skipped'})
    assert entries == tree_snapshot_entries(target, label='target')
    assert tree_entries_sha256(entries, label='entries') == tree_snapshot_sha256(target, label='target')
    assert tree_entries_sha256(entries, label='entries', excluded_relative_paths={'nested'}) == (
        tree_snapshot_sha256(target, label='target', excluded_relative_paths={'nested'}))
    before = (source / 'record').stat()
    expected = (before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns)
    after = (target / 'record').stat()
    assert copied.copied_identity('record', expected) == (
        after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns)
    (target / 'record').write_bytes(b'changed bytes')
    with pytest.raises(RuntimeError, match='changed after verification'):
        copied.copied_identity('record', expected)


def test_a_recorded_copy_hashes_the_bytes_it_copies_and_opens_nothing_twice(tmp_path, monkeypatch):
    """One pass: every digest comes from the copy itself, and the file hasher is never called."""
    import hashlib

    from daecore.operations import tree_snapshot

    source, target = _tree(tmp_path / 'source'), tmp_path / 'target'
    create_private_directory(target)
    rereads = []
    monkeypatch.setattr(tree_snapshot, 'sha256_file', lambda path: rereads.append(path))

    _copied, entries = copy_tree_recorded(source, target)

    assert rereads == []
    files = {entry.relative_path: (entry.size, entry.content_sha256) for entry in entries if entry.kind == 'file'}
    assert files == {relative: (len(body), hashlib.sha256(body).hexdigest()) for relative, body in (
        ('nested/two.bin', b'\x00two'), ('record', b'original bytes'), ('skipped', b'left behind'))}


def test_a_recorded_copy_reports_its_bytes_as_it_goes_and_ends_at_the_total(tmp_path):
    """A progress bar fed from it rises with each file and reaches its end, skipped files left out."""
    source, target = _tree(tmp_path / 'source'), tmp_path / 'target'
    create_private_directory(target)
    reports = []

    copy_tree_recorded(source, target, excluded=frozenset({'skipped'}),
                       copied_bytes=lambda done, total: reports.append((done, total)))

    total = len(b'\x00two') + len(b'original bytes')
    assert [done for done, _total in reports] == sorted(done for done, _total in reports)
    assert {seen for _done, seen in reports} == {total} and reports[-1] == (total, total)


def test_a_copy_that_reached_the_disk_differently_is_caught_by_reading_it_back(tmp_path):
    source, target = _tree(tmp_path / 'source'), tmp_path / 'target'
    create_private_directory(target)
    _copied, entries = copy_tree_recorded(source, target)

    (target / 'record').write_bytes(b'original bytez')

    assert tree_snapshot_entries(target, label='target') != entries
