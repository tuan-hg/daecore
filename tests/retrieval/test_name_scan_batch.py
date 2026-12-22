"""Check the discovery shortcut against individual observations in a real workspace."""
from __future__ import annotations

import json
import os
from contextlib import closing

import pytest

from daecore._walk_scratch import WINDOW
from daecore._windows_directory import ordinary_files
from daecore.config import SourceConfig
from daecore.file_read import regular_file_stamp
from daecore.filesystem_walk import physical_path
from daecore.retrieval import name_scan
from daecore.storage.index.name_inventory import read_scan
from tests.core.test_rooted_file_read import _alias
from tests.retrieval.test_name_scan import files, observe, write

pytest_plugins = ('tests.retrieval.test_name_scan',)
windows = pytest.mark.skipif(os.name != 'nt', reason='Windows directory metadata')


def _resolved_files(monkeypatch):
    original = name_scan.resolved_logical_path
    seen = set()

    def resolve(path):
        if path.is_file():
            seen.add(path.name)
        return original(path)

    monkeypatch.setattr(name_scan, 'resolved_logical_path', resolve)
    return seen


@pytest.mark.parametrize('count', [0, 1, WINDOW - 1, WINDOW, WINDOW + 1, WINDOW * 2 + 5])
def test_exact_inventory_at_the_directory_limit(workspace, monkeypatch, count):
    root, _ = workspace
    folder = root / ('résumé-' + '段' * (202 if os.name == 'nt' else 60))
    folder.mkdir()
    for i in range(count):
        write(folder, f'{i:04}-λ.txt', str(i).encode())
    seen = _resolved_files(monkeypatch)
    scan = observe(workspace)
    assert scan.complete and scan.files_seen == count
    rows = files(workspace, scan)
    assert len(rows) == count
    if os.name == 'nt' and count >= WINDOW - 1:
        assert len(seen) < count // 2
        if count > WINDOW:
            assert f'{count - 1:04}-λ.txt' not in seen
            assert ordinary_files(str(physical_path(folder)), WINDOW) == {}
    else:
        assert len(seen) == count
    monkeypatch.setattr(name_scan.NameDirectory, 'list_files', lambda *_: {})
    individual = observe(workspace)
    assert individual.complete and scan.coverage == individual.coverage
    assert rows == files(workspace, individual)


@windows
def test_only_ordinary_discovery_can_skip_resolution(workspace, monkeypatch):
    root, _ = workspace
    for i in range(8):
        write(root, f'{i}.txt')
    write(root, 'hidden.txt')
    write(root, 'declared.txt')
    write(root, 'source.py')
    write(root, 'z.txt')
    seen = _resolved_files(monkeypatch)
    scan = observe(workspace, ignore_patterns=('hidden.txt', 'declared.txt'),
                   declared_sources=(SourceConfig(name='explicit', path='declared.txt'),))
    assert scan.complete
    assert scan.coverage.hidden == (('hidden.txt', 'hidden.txt', 'file'),)
    # Only a declared file needs its folder resolved again once the folder was listed; code is as ordinary as text.
    assert 'declared.txt' in seen and not {'source.py', 'z.txt'} & seen
    rows = files(workspace, scan)
    assert len(rows) == 11 and {'source.py', 'declared.txt'} <= set(rows)
    assert 'declared.txt' in rows and 'hidden.txt' not in rows


def _after_listing(monkeypatch, action):
    original = name_scan.NameDirectory.list_files
    calls = []

    def read(directory, folder):
        items = original(directory, folder)
        assert 0 < len(items) <= WINDOW
        calls.append(folder)
        action()
        return items

    monkeypatch.setattr(name_scan.NameDirectory, 'list_files', read)
    return calls


@windows
def test_replacement_and_removal_after_listing(workspace, monkeypatch):
    root, _ = workspace
    for i in range(10):
        write(root, f'{i}.txt')
    target = root / '8.txt'

    def change():
        target.unlink()
        target.write_bytes(b'replacement')
        (root / '9.txt').unlink()

    calls = _after_listing(monkeypatch, change)
    scan = observe(workspace)
    assert scan.complete and len(calls) == 1
    rows = files(workspace, scan)
    assert '9.txt' not in rows
    assert tuple(json.loads(rows['8.txt'].signature)[2]) == regular_file_stamp(target.stat())


@windows
def test_folder_replaced_by_an_outside_junction_cannot_supply_names(workspace, monkeypatch):
    root, _ = workspace
    folder = root / 'data'
    for i in range(10):
        write(folder, f'{i}.txt')

    def swap():
        moved = root.parent / 'moved'
        folder.rename(moved)
        _alias(folder, moved)

    calls = _after_listing(monkeypatch, swap)
    scan = observe(workspace)
    assert scan.complete and len(calls) == 1
    assert 'data/9.txt' not in files(workspace, scan)
    assert ('data/9.txt', 'outside') in scan.coverage.excluded


@windows
def test_cancellation_while_listing_prevents_publication(workspace, monkeypatch):
    root, conn = workspace
    for i in range(10):
        write(root, f'{i}.txt')
    calls = _after_listing(monkeypatch, lambda: None)
    with pytest.raises(InterruptedError):
        observe(workspace, cancelled=lambda: bool(calls))
    scan = read_scan(conn, 'ws-example')
    assert not scan.complete and scan.error == 'InterruptedError'


@windows
def test_ancestor_redirect_after_first_use_refuses_publication(workspace, monkeypatch):
    root, _ = workspace
    for i in range(8):
        write(root, f'parent/data/{i}.txt')
    put = name_scan.InventoryWriter.put
    moved = root.parent / 'renamed'

    def redirect(writer, item):
        put(writer, item)
        if item.path == 'parent/data/5.txt':
            (root / 'parent').rename(moved)
            _alias(root / 'parent', moved)

    monkeypatch.setattr(name_scan.InventoryWriter, 'put', redirect)
    scan = observe(workspace)
    assert moved.is_dir() and not scan.complete
    assert scan.error == 'FileChangedError' and scan.coverage is None


@windows
def test_a_denied_directory_hint_falls_back_to_individual_checks(workspace, monkeypatch):
    root, _ = workspace
    for i in range(8):
        write(root, f'{i}.txt')
    first = observe(workspace)
    expected = files(workspace, first)
    seen = _resolved_files(monkeypatch)

    def denied(*_):
        raise PermissionError

    monkeypatch.setattr(name_scan.NameDirectory, 'list_files', denied)
    scan = observe(workspace)
    assert scan.complete and files(workspace, scan) == expected
    assert seen == set(expected)


@windows
def test_late_listing_error_rechecks_remaining_paths(workspace, monkeypatch):
    root, _ = workspace
    for i in range(WINDOW + 5):
        write(root, f'{i:04}.txt')
    expected = files(workspace, observe(workspace))
    original = name_scan.NameDirectory.list_pages
    closed = []

    def interrupted(directory):
        with closing(original(directory)) as pages:
            try:
                yield next(pages)
                raise PermissionError
            finally:
                closed.append(directory.folder)

    monkeypatch.setattr(name_scan.NameDirectory, 'list_pages', interrupted)
    seen = _resolved_files(monkeypatch)
    scan = observe(workspace)
    assert scan.complete and files(workspace, scan) == expected
    assert closed == [''] and '0008.txt' not in seen
    assert {f'{i:04}.txt' for i in range(WINDOW, WINDOW + 5)} <= seen


@windows
def test_parent_move_after_first_page_rejects_the_listing(workspace, monkeypatch):
    root, _ = workspace
    for i in range(WINDOW + 5):
        write(root, f'parent/data/{i:04}.txt')
    moved = root.parent / 'moved'
    original = name_scan.NameDirectory.list_pages

    def redirect(directory):
        with closing(original(directory)) as pages:
            yield next(pages)
            (root / 'parent').rename(moved)
            _alias(root / 'parent', moved)
            yield from pages

    monkeypatch.setattr(name_scan.NameDirectory, 'list_pages', redirect)
    scan = observe(workspace)
    assert moved.is_dir() and not scan.complete
    assert scan.error == 'FileChangedError' and scan.coverage is None
