"""Traversal completeness is an index-publication invariant."""
from __future__ import annotations

import os
import shutil
from pathlib import Path
from types import SimpleNamespace

import pytest

from daecore.admission.discovery import (
    DiscoveryContentSnapshotStore,
    discover_candidates_with_report,
)
from daecore.admission.receipt import receipt_for_workspace
from daecore.eligibility import expand_paths
from daecore.filesystem_walk import (
    TraversalIncompleteError,
    TraversalLimits,
    logical_path,
    walk_files,
)
from daecore.retrieval.build import discovery


def _write_documents(root, count: int) -> None:
    for index in range(count):
        (root / f'document-{index}.md').write_text(
            f'# Document {index}',
            encoding='utf-8',
        )


def test_convention_file_limit_returns_an_incomplete_counted_receipt(tmp_path):
    _write_documents(tmp_path, 2)

    candidates, excluded, traversal = discover_candidates_with_report(
        tmp_path,
        limits=TraversalLimits(files=1, directories=10),
    )

    assert len(candidates) == 1
    assert traversal.complete is False
    assert traversal.error == 'TraversalFileLimitExceeded'
    assert traversal.files_seen == 2
    assert traversal.files_returned == 1
    assert any('file safety limit exceeded' in item.reason for item in excluded)


def test_directory_enumeration_is_bounded_before_sorting(tmp_path, monkeypatch):
    from contextlib import contextmanager

    from daecore import filesystem_walk

    consumed = []

    @contextmanager
    def many_entries(_path):
        def entries():
            for number in range(10000):
                consumed.append(number)
                yield SimpleNamespace(name=f'file-{number}')
        yield entries()

    monkeypatch.setattr(filesystem_walk.os, 'scandir', many_entries)
    result = walk_files(tmp_path, recursive=True, limits=TraversalLimits(files=2, directories=2))
    assert not result.report.complete
    assert result.report.error == 'TraversalEntryLimitExceeded'
    assert len(consumed) == 5


@pytest.mark.skipif(os.name == 'nt', reason='POSIX non-UTF8 filename')
def test_unencodable_source_name_is_an_explicit_incomplete_walk(tmp_path):
    fd = os.open(os.fsencode(tmp_path) + b'/invalid-\xff.md', os.O_CREAT | os.O_WRONLY, 0o600)
    os.close(fd)
    result = walk_files(tmp_path, recursive=True)
    assert not result.report.complete
    assert result.report.error == 'TraversalNameEncodingError'


def test_convention_directory_limit_is_not_reported_as_a_complete_empty_tree(tmp_path):
    nested = tmp_path / 'one' / 'two'
    nested.mkdir(parents=True)
    (nested / 'knowledge.md').write_text('# Knowledge', encoding='utf-8')

    candidates, _excluded, traversal = discover_candidates_with_report(
        tmp_path,
        limits=TraversalLimits(files=10, directories=1),
    )

    assert candidates == []
    assert traversal.complete is False
    assert traversal.error == 'TraversalDirectoryLimitExceeded'
    assert traversal.directories_seen == 2


def test_incomplete_admission_inventory_blocks_authoritative_publication(
    tmp_path, monkeypatch,
):
    from daecore import filesystem_walk

    _write_documents(tmp_path, 2)
    monkeypatch.setattr(filesystem_walk, 'MAX_TRAVERSAL_FILES', 1)

    report = receipt_for_workspace(tmp_path)

    assert report.discovery_inventory is not None
    assert report.discovery_inventory.complete is False
    assert report.discovery_inventory.error == 'TraversalFileLimitExceeded'
    assert report.discovery_inventory.files_seen == 2
    config = SimpleNamespace(
        discovery_inventory=report.discovery_inventory,
        discovery_snapshot_required=True,
    )
    with pytest.raises(
        discovery.DiscoveryInputsChangedError,
        match='admission snapshot is incomplete',
    ):
        discovery.require_complete_discovery_snapshot(config)


def test_a_file_that_cannot_be_read_blocks_authoritative_publication(tmp_path, monkeypatch):
    """A failed read leaves the capture incomplete under its own error; the build refuses that plan."""
    from daecore import source_capture

    _write_documents(tmp_path, 2)
    unreadable = tmp_path / 'document-0.md'
    original = source_capture.open_checked_regular

    def failing_open(path, **kwargs):
        if Path(path) == unreadable:
            raise OSError('read refused')
        return original(path, **kwargs)

    monkeypatch.setattr(source_capture, 'open_checked_regular', failing_open)

    report = receipt_for_workspace(tmp_path, capture_content_snapshot=True)
    try:
        inventory = report.discovery_inventory
        assert (inventory.complete, inventory.error) == (False, 'OSError')
        assert [item.rel_path for item in inventory.candidates] == ['document-1.md']
        config = SimpleNamespace(discovery_inventory=inventory, discovery_snapshot_required=True)
        with pytest.raises(discovery.DiscoveryInputsChangedError, match='admission snapshot is incomplete'):
            discovery.require_complete_discovery_snapshot(config)
    finally:
        report.content_snapshot_store.close()


def test_invalid_utf8_repo_ignore_file_is_inert(tmp_path):
    # Repository-local `.daecoreignore` is never read under the single
    # configuration authority: invalid bytes there no longer abort
    # admission. (The authority-side invalid-document analog is pinned in
    # tests/admission/test_ignore_policy_io.py.)
    (tmp_path / ".daecoreignore").write_bytes(b"docs/**\n\xff")
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "guide.md").write_text(
        "# Guide\n\nProse body with enough sentences to admit normally.\n",
        encoding="utf-8",
    )

    report = receipt_for_workspace(tmp_path)
    assert "docs/guide.md" in {v.rel_path for v in report.admitted}


def test_declared_recursive_limit_raises_instead_of_returning_partial_files(
    tmp_path, monkeypatch,
):
    from daecore import filesystem_walk
    from daecore.eligibility import visit_source_files

    _write_documents(tmp_path, 2)
    monkeypatch.setattr(filesystem_walk, 'MAX_TRAVERSAL_FILES', 1)

    with pytest.raises(TraversalIncompleteError) as raised:
        list(expand_paths('.', ('*.md',), tmp_path))

    assert raised.value.report.complete is False
    assert raised.value.report.files_seen == 2
    # Declared members stream to their visitor instead of collecting in the walk's
    # result, so only the member within the limit arrives before the walk fails.
    visited = []
    with pytest.raises(TraversalIncompleteError):
        visit_source_files('.', ('*.md',), tmp_path, visited.append)
    assert len(visited) == 1


def test_unreadable_subtree_does_not_stop_sibling_enumeration(tmp_path, monkeypatch):
    from daecore import filesystem_walk

    unreadable = tmp_path / "a-unreadable"
    readable = tmp_path / "z-readable"
    unreadable.mkdir()
    readable.mkdir()
    (unreadable / "hidden.md").write_text("# Hidden", encoding="utf-8")
    (readable / "visible.md").write_text("# Visible", encoding="utf-8")
    real_scandir = filesystem_walk.os.scandir

    def _scandir(path):
        if logical_path(path) == unreadable.resolve():
            raise PermissionError("blocked for traversal test")
        return real_scandir(path)

    monkeypatch.setattr(filesystem_walk.os, "scandir", _scandir)

    result = walk_files(tmp_path, recursive=True)

    assert [item.rel_path for item in result.files] == ["z-readable/visible.md"]
    assert result.report.complete is False
    assert result.report.error == "PermissionError"
    assert any(item.rel_path == "a-unreadable" for item in result.report.issues)


def test_policy_prune_is_reported_without_making_traversal_incomplete(tmp_path):
    pruned = tmp_path / "eval" / "private"
    pruned.mkdir(parents=True)
    (pruned / "labels.md").write_text("# Private labels", encoding="utf-8")
    visible = tmp_path / "eval" / "results"
    visible.mkdir(parents=True)
    (visible / "report.md").write_text("# Public findings", encoding="utf-8")

    result = walk_files(
        tmp_path,
        recursive=True,
        directory_prune_reason=lambda rel_path: (
            "ignore policy excludes this directory"
            if rel_path == "eval/private"
            else None
        ),
    )

    assert [item.rel_path for item in result.files] == ["eval/results/report.md"]
    assert result.report.complete is True
    assert result.report.error is None
    assert len(result.report.issues) == 1
    issue = result.report.issues[0]
    assert issue.rel_path == "eval/private"
    assert issue.reason == "ignore policy excludes this directory"
    assert issue.affects_completeness is False


def test_kept_files_are_returned_while_every_visited_file_counts(tmp_path):
    (tmp_path / 'notes.md').write_text('a', encoding='utf-8')
    (tmp_path / 'data').mkdir()
    for index in range(3):
        (tmp_path / 'data' / f'row{index}.json').write_text('{}', encoding='utf-8')

    result = walk_files(tmp_path, recursive=True, keep_file=lambda rel_path: rel_path.endswith('.md'))

    assert [item.rel_path for item in result.files] == ['notes.md']
    assert result.report.files_seen == 4
    assert result.report.files_returned == 1
    assert result.report.complete


def test_files_left_out_still_count_toward_the_file_limit(tmp_path):
    for index in range(3):
        (tmp_path / f'row{index}.json').write_text('{}', encoding='utf-8')

    result = walk_files(
        tmp_path, recursive=True, limits=TraversalLimits(files=2, directories=10),
        keep_file=lambda rel_path: False,
    )

    assert not result.report.complete
    assert result.report.error == 'TraversalFileLimitExceeded'
    assert result.files == ()


def test_distinct_hardlink_paths_are_both_returned(tmp_path):
    first = tmp_path / "first.md"
    second = tmp_path / "second.md"
    first.write_text("# Shared bytes", encoding="utf-8")
    try:
        os.link(first, second)
    except OSError as exc:
        pytest.skip(f"hardlinks unavailable: {exc}")

    result = walk_files(tmp_path, recursive=True)

    assert [item.rel_path for item in result.files] == ["first.md", "second.md"]
    assert result.report.complete is True


def test_long_source_snapshot_manifest_keeps_prefix_free_logical_paths(tmp_path):
    long_dir = tmp_path / 'docs' / ('long-segment-' + 'x' * 180)
    logical_source = long_dir / 'knowledge.md'
    physical_source = (
        Path(f'\\\\?\\{logical_source}')
        if os.name == 'nt'
        else logical_source
    )
    store = DiscoveryContentSnapshotStore()
    try:
        physical_source.parent.mkdir(parents=True)
        physical_source.write_text('# Knowledge', encoding='utf-8')
        sources = tuple(expand_paths('docs', ('*.md',), tmp_path))

        store.freeze_source_plan(tmp_path, {'knowledge': sources})
        exported = store.export_to(tmp_path / 'exported')

        expected = f'docs/{long_dir.name}/knowledge.md'
        assert store.source_inventory[0].rel_path == expected
        assert exported['files'][0]['original_path'].endswith(
            expected.replace('/', os.sep)
        )
        assert '\\\\?\\' not in exported['files'][0]['original_path']
    finally:
        store.close()
        if os.name == 'nt':
            shutil.rmtree(Path(f'\\\\?\\{tmp_path}'), ignore_errors=True)


@pytest.mark.parametrize('persistent', [False, True])
def test_a_document_changing_while_it_is_read_never_stops_admission(tmp_path, monkeypatch, persistent):
    """One more read follows a change; a file still changing is left to the next sync."""
    from daecore import source_capture
    from daecore.file_read import FileChangedError

    _write_documents(tmp_path, 2)
    capture = source_capture.capture_source
    reads = []

    def changing(path, **kwargs):
        if Path(path).name == 'document-0.md':
            reads.append(path)
            if persistent or len(reads) == 1:
                raise FileChangedError('input changed while it was read')
        return capture(path, **kwargs)

    monkeypatch.setattr(source_capture, 'capture_source', changing)
    report = receipt_for_workspace(tmp_path, capture_content_snapshot=True)
    store = report.content_snapshot_store
    try:
        inventory = report.discovery_inventory
        assert inventory.complete and inventory.error is None
        assert len(reads) == 2
        expected = {'document-1.md'} if persistent else {'document-0.md', 'document-1.md'}
        assert {item.rel_path for item in inventory.candidates} == expected
        assert set(report.admitted_paths) == expected
        assert (store.snapshot_for(tmp_path, tmp_path / 'document-0.md') is None) is persistent
    finally:
        store.close()
