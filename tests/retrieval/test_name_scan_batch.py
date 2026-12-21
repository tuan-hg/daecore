"""Check the discovery shortcut against individual observations in a real workspace."""
from __future__ import annotations

import json
import os

import pytest

from daecore._walk_scratch import WINDOW
from daecore.config import SourceConfig
from daecore.file_read import regular_file_stamp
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


@pytest.mark.parametrize('count', [0, 1, WINDOW - 1, WINDOW, WINDOW + 1])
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
    if os.name == 'nt' and count in (WINDOW - 1, WINDOW):
        assert len(seen) < count // 2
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
    assert scan.complete and scan.files_read == 1
    assert scan.coverage.hidden == (('hidden.txt', 'hidden.txt', 'file'),)
    assert {'source.py', 'declared.txt'} <= seen and 'z.txt' not in seen
    rows = files(workspace, scan)
    assert len(rows) == 11 and rows['source.py'].code_state == 'tokens'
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
