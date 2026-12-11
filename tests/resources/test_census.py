"""What the disk census counts, where its budget stops it, and what it says it could not read."""
from __future__ import annotations

import contextlib
import os
import re
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from daecore import resources
from daecore.artifact_observation import ArtifactObservation, DatabaseObservation

INDEX_FILES = re.compile(r'index\.db\.gen-\d{4}(-wal|-shm)?')


def _write(path: Path, size: int) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b'x' * size)
    return path


def _artifact(path: Path, *, database: bool = False) -> ArtifactObservation:
    return ArtifactObservation(
        path=str(path), owner='owner', purpose='purpose', role='role', identity='identity',
        compatibility_reason='reason', retention_reason='reason', next_action='none',
        database=DatabaseObservation(usage=None, reclamation='unknown', detail='detail') if database else None)


def _answering(monkeypatch, name: str, answer) -> None:
    """Let ``answer(info, calls)`` decide what reading the file called NAME reports."""
    real, calls = Path.lstat, []

    def lstat(path):
        if path.name != name:
            return real(path)
        calls.append(path)
        info = real(path)
        return answer({key: getattr(info, key) for key in dir(info) if key.startswith('st_')}, len(calls))

    monkeypatch.setattr(Path, 'lstat', lstat)


def test_a_spent_budget_stops_the_walk_and_leaves_later_roots_unfinished(tmp_path):
    first, second, third = (tmp_path / name for name in ('first', 'second', 'third'))
    _write(first / 'a', 5)
    _write(second / 'b', 7)
    _write(third / 'c', 9)
    disk, sizes = resources.measure_resources(
        (('Models', first), ('Recovery', second), ('Runtimes', third)),
        artifacts=tuple(_artifact(root) for root in (first, second, third)), max_entries=2)
    assert disk['issues'] == ['measurement budget exhausted in Recovery']
    assert disk['categories'] == {'Models': 5} and disk['entries'] == 2
    assert [item.size.complete for item in sizes] == [True, False, False]
    assert [item.size.logical for item in sizes] == [5, None, None]


def test_time_running_out_inside_a_root_stops_there_and_names_that_root_alone(tmp_path, monkeypatch):
    first, second = tmp_path / 'first', tmp_path / 'second'
    for index in range(4):
        _write(first / f'file{index}', 5)
    _write(second / 'b', 7)
    now, real = [0.0], Path.lstat

    def slow(path):
        if path.parent == first:
            now[0] = 1000.0  # reading any of these files takes longer than the whole budget
        return real(path)

    monkeypatch.setattr(time, 'monotonic', lambda: now[0])
    monkeypatch.setattr(Path, 'lstat', slow)
    disk, sizes = resources.measure_resources(
        (('Models', first), ('Recovery', second)), artifacts=(_artifact(first), _artifact(second)), seconds=10)
    assert disk['issues'] == ['measurement budget exhausted in Models'] and disk['entries'] == 2
    # One of the four files was read: its bytes are known, and known to be only part.
    assert (sizes[0].size.logical, sizes[0].size.complete) == (5, False)
    assert (sizes[1].size.logical, sizes[1].size.complete) == (None, False)


def test_a_database_file_absent_from_a_walk_the_budget_cut_short_is_unknown(tmp_path):
    store = _write(tmp_path / 'memory' / 'store.enc', 4096)
    _write(tmp_path / 'later' / 'a', 1)
    _, sizes = resources.measure_resources(
        (('Memory', tmp_path / 'memory'), ('Recovery', tmp_path / 'later')),
        artifacts=(_artifact(store, database=True),), max_entries=2)
    database = sizes[0].database
    assert (database.main.logical, database.main.complete) == (4096, True)
    assert (database.wal.logical, database.wal.complete) == (None, False)


def test_the_entry_budget_counts_entries_found_and_not_yet_read(tmp_path, monkeypatch):
    for index in range(6):
        _write(tmp_path / f'file{index}', 10 ** index)
    real = os.scandir  # the filesystem chooses the listing order; this test lists in name order
    monkeypatch.setattr(os, 'scandir', lambda path: contextlib.nullcontext(sorted(real(path), key=lambda e: e.name)))
    disk, _ = resources.measure_resources((('Models', tmp_path),), max_entries=3)
    # The folder and the first two names it lists use the budget; the names after them are never queued.
    assert disk['entries'] == 3
    assert disk['unique_file_bytes'] == 1 + 10


def test_opening_empty_directories_respects_the_time_budget(tmp_path, monkeypatch):
    from contextlib import closing

    for i in range(12):
        (tmp_path / str(i)).mkdir()
    now = [0.0]
    scandir = os.scandir
    def open_directory(path):
        if Path(path).parent == tmp_path:
            now[0] += 1.0
        return scandir(path)
    monkeypatch.setattr(time, 'monotonic', lambda: now[0])
    monkeypatch.setattr(os, 'scandir', open_directory)
    with closing(resources.measure_resource_slices((('Models', tmp_path),), seconds=2)) as samples:
        first, _ = next(samples)
        assert first['state'] == 'partial' and first['duration_ms'] == 2000
        last, _ = list(samples)[-1]
        assert last['state'] == 'available' and last['entries'] == 13


def test_a_time_budget_of_nothing_reads_nothing(tmp_path, monkeypatch):
    _write(tmp_path / 'a', 5)
    monkeypatch.setattr(time, 'monotonic', lambda: 100.0)
    disk, _ = resources.measure_resources((('Models', tmp_path),), seconds=0)
    assert disk['entries'] == 0 and disk['issues'] == ['measurement budget exhausted in Models']


def test_a_root_below_a_missing_folder_is_passed_over_without_a_read(tmp_path):
    _write(tmp_path / 'a', 5)
    disk, _ = resources.measure_resources((('Models', tmp_path / 'no' / 'such' / 'root'), ('Recovery', tmp_path)))
    assert disk['state'] == 'available' and disk['entries'] == 2


def test_an_artifact_above_a_root_owns_what_the_root_holds(tmp_path):
    _write(tmp_path / 'home' / 'models' / 'weights', 40)
    _, sizes = resources.measure_resources((('Models', tmp_path / 'home' / 'models'),),
                                           artifacts=(_artifact(tmp_path / 'home'),))
    assert sizes[0].size.logical == 40 and sizes[0].size.complete


@pytest.mark.parametrize(('failure', 'issue'), [
    (PermissionError, 'some entries could not be read'),
    (FileNotFoundError, 'files changed during measurement'),
])
def test_an_entry_that_cannot_be_read_is_reported_and_the_walk_goes_on(tmp_path, monkeypatch, failure, issue):
    _write(tmp_path / 'one', 5)
    _write(tmp_path / 'other', 5)
    real, refused = Path.lstat, []

    def lstat(path):
        if path.parent == tmp_path and not refused:
            refused.append(path)  # whichever file the walk reads first, so the other is still to come
            raise failure(path.name)
        return real(path)

    monkeypatch.setattr(Path, 'lstat', lstat)
    disk, sizes = resources.measure_resources((('Models', tmp_path),), artifacts=(_artifact(tmp_path),))
    assert disk['issues'] == [issue] and disk['state'] == 'partial'
    assert disk['unique_file_bytes'] == 5
    assert sizes[0].size.logical == 5 and not sizes[0].size.complete


def test_a_file_without_an_identity_is_left_out_and_reported(tmp_path, monkeypatch):
    _write(tmp_path / 'kept', 5)
    _write(tmp_path / 'nameless', 7)
    _answering(monkeypatch, 'nameless', lambda fields, _calls: SimpleNamespace(**{**fields, 'st_ino': 0}))
    disk, _ = resources.measure_resources((('Models', tmp_path),))
    assert disk['issues'] == ['file identity unavailable'] and disk['unique_file_bytes'] == 5


def test_a_root_listed_twice_is_counted_once(tmp_path):
    _write(tmp_path / 'tree' / 'a', 5)
    single = _write(tmp_path / 'single', 3)
    pair = _write(tmp_path / 'pair', 11)
    os.link(pair, tmp_path / 'other-name')
    roots = (('Models', tmp_path / 'tree'), ('Recovery', single), ('Other backups', pair))
    once, _ = resources.measure_resources(roots)
    twice, _ = resources.measure_resources(roots + roots)
    for key in ('logical_file_bytes', 'unique_file_bytes', 'categories', 'files', 'file_paths', 'issues'):
        assert twice[key] == once[key], key
    assert once['logical_file_bytes'] == 19 and once['files'] == 3
    # The second time round each root is looked at and nothing below it is read again.
    assert (once['entries'], twice['entries']) == (4, 7)


def test_a_file_whose_link_count_changes_mid_walk_keeps_its_bytes_in_the_logical_total(tmp_path, monkeypatch):
    _write(tmp_path / 'a', 10)
    _write(tmp_path / 'b', 10)
    first = (tmp_path / 'a').lstat()
    _answering(monkeypatch, 'b', lambda fields, _calls: SimpleNamespace(
        **{**fields, 'st_dev': first.st_dev, 'st_ino': first.st_ino, 'st_nlink': 2}))
    disk, _ = resources.measure_resources((('Models', tmp_path),))
    assert disk['logical_file_bytes'] == 20 and disk['file_paths'] == 2 and disk['unique_file_bytes'] == 10


def test_a_linked_file_that_changes_between_its_paths_loses_its_allocation(tmp_path, monkeypatch):
    _write(tmp_path / 'a', 10)
    os.link(tmp_path / 'a', tmp_path / 'b')
    _answering(monkeypatch, 'b', lambda fields, _calls: SimpleNamespace(**{**fields, 'st_size': fields['st_size'] + 1}))
    disk, sizes = resources.measure_resources((('Models', tmp_path),), artifacts=(_artifact(tmp_path),))
    assert disk['issues'] == ['files changed during measurement', 'some file allocations could not be measured']
    assert disk['allocated_bytes'] is None and disk['shared_allocated_bytes'] is None
    assert sizes[0].size.allocated is None and sizes[0].size.shared is None and not sizes[0].size.complete


def test_an_allocation_that_cannot_be_measured_is_unknown_not_zero(tmp_path, monkeypatch):
    _write(tmp_path / 'known', 5)
    _write(tmp_path / 'unknown', 7)

    def unmeasurable(fields, calls):
        # No block count where the platform reads one, and a size that moves where it rereads the file.
        fields = {key: value for key, value in fields.items() if key != 'st_blocks'}
        return SimpleNamespace(**{**fields, 'st_size': fields['st_size'] + (calls > 1)})

    _answering(monkeypatch, 'unknown', unmeasurable)
    disk, sizes = resources.measure_resources((('Models', tmp_path),), artifacts=(_artifact(tmp_path),))
    assert disk['issues'] == ['some file allocations could not be measured']
    assert disk['allocated_bytes'] is None and disk['shared_allocated_bytes'] is None
    assert disk['unique_file_bytes'] == 12
    assert sizes[0].size.logical == 12 and sizes[0].size.allocated is None and not sizes[0].size.complete


def test_shared_bytes_are_those_with_a_link_the_walk_never_reached(tmp_path):
    root = tmp_path / 'root'
    both_here = _write(root / 'pair' / 'both-here', 4096)
    os.link(both_here, root / 'pair' / 'second-name')
    reaching_out = _write(root / 'single' / 'one-here', 8192)
    (tmp_path / 'elsewhere').mkdir()
    os.link(reaching_out, tmp_path / 'elsewhere' / 'other-name')
    disk, sizes = resources.measure_resources(
        (('Models', root),), artifacts=(_artifact(root), _artifact(root / 'pair'), _artifact(root / 'single')))
    whole, pair, single = (item.size for item in sizes)
    assert disk['files'] == 2 and disk['file_paths'] == 3
    assert whole.logical == 4096 * 2 + 8192 and whole.unique == 4096 + 8192
    # Only the file with a name the walk never reached shares its bytes.
    assert pair.shared == 0 and 0 < single.shared == single.allocated
    assert disk['shared_allocated_bytes'] == whole.shared == single.shared


def test_a_database_file_that_is_absent_is_zero_only_when_the_walk_was_clean(tmp_path, monkeypatch):
    store = _write(tmp_path / 'store.enc', 4096)
    _write(tmp_path / 'lost', 1)
    observed = (_artifact(store, database=True),)
    _, sizes = resources.measure_resources((('Memory', tmp_path),), artifacts=observed)
    database = sizes[0].database
    assert (database.main.logical, database.main.shared, database.main.complete) == (4096, 0, True)
    assert (database.wal.logical, database.wal.allocated, database.wal.shared, database.wal.complete) == (0, 0, 0, True)

    def refuse(_fields, _calls):
        raise PermissionError('lost')

    _answering(monkeypatch, 'lost', refuse)
    _, sizes = resources.measure_resources((('Memory', tmp_path),), artifacts=observed)
    database = sizes[0].database
    assert database.main.logical == 4096 and not database.main.complete
    assert (database.wal.logical, database.wal.allocated, database.wal.shared, database.wal.complete) == (None, None, None, False)


def test_an_empty_artifact_is_measured_only_by_a_clean_walk(tmp_path, monkeypatch):
    (tmp_path / 'empty').mkdir()
    _write(tmp_path / 'lost', 1)
    observed = (_artifact(tmp_path / 'empty'),)
    _, sizes = resources.measure_resources((('Models', tmp_path),), artifacts=observed)
    assert (sizes[0].size.logical, sizes[0].size.complete) == (0, True)

    def refuse(_fields, _calls):
        raise PermissionError('lost')

    _answering(monkeypatch, 'lost', refuse)
    _, sizes = resources.measure_resources((('Models', tmp_path),), artifacts=observed)
    assert (sizes[0].size.logical, sizes[0].size.complete) == (None, False)


def test_the_index_folder_is_read_name_by_name(tmp_path):
    home = tmp_path / 'home'
    _write(home / 'state', 1)
    folder = tmp_path / 'indexes'
    _write(folder / 'index.db.gen-0001', 100)
    _write(folder / 'index.db-journal', 10)
    _write(folder / 'unrelated.txt', 1000)
    disk, _ = resources.measure_resources((('Installation', home),), index_family=(folder / 'index.db', INDEX_FILES))
    assert disk['categories'] == {'Logs and state': 1, 'Indexes': 100}
    assert disk['issues'] == ['unrecognized index artifacts excluded']
    # The home, its file, the index folder, its three names, and the one file read from it.
    assert disk['entries'] == 7
    assert disk['roots'] == [str(home), f"{folder / 'index.db'} (index family)"]


@pytest.mark.skipif(os.name == 'nt', reason='Windows has no named pipes in a folder')
def test_an_entry_that_is_neither_file_nor_folder_is_left_out_and_reported(tmp_path):
    _write(tmp_path / 'kept', 5)
    os.mkfifo(tmp_path / 'pipe')
    disk, _ = resources.measure_resources((('Models', tmp_path),))
    assert disk['issues'] == ['nonregular entries excluded'] and disk['unique_file_bytes'] == 5
