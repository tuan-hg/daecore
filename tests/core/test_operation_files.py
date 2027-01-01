"""Work lifetimes survive process death without making old age an authority."""

from __future__ import annotations

import contextlib
import errno
import hashlib
import json
import os
import shutil
import stat
import subprocess
import sys
import textwrap
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from daecore import lock_wait
from daecore._exclusive_lock import LockHeldError
from daecore.file_replace import PreimageChanged, replace_file
from daecore.filesystem_walk import logical_path
from daecore.operation_files import collection, publication, work_area
from daecore.operation_files.results import WorkError
from daecore.operation_files.work_area import WorkArea
from tests._helpers import renames
from tests._helpers.private_folders import private_mkdir
from tests._helpers.scanner import only_windows_refuses


def _child(home: Path, body: str, *, wait: bool = True):
    script = """
import os
from pathlib import Path
from daecore.operation_files.work_area import WorkArea
home = Path(os.environ['TEST_WORK_HOME'])
area = WorkArea(home)
""" + textwrap.dedent(body)
    if not wait:
        return subprocess.Popen(
            [sys.executable, '-c', script],
            env={**os.environ, 'TEST_WORK_HOME': str(home)},
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
        )
    return subprocess.run(
        [sys.executable, "-c", script],
        env={**os.environ, "TEST_WORK_HOME": str(home)},
        capture_output=True,
        text=True,
        timeout=20,
    )


def _payload_groups(area):
    return sorted(p for p in area.root.iterdir() if not p.name.startswith("."))


@pytest.mark.parametrize('home', [Path('Q:/absent/home'), Path('//offline-host/absent-share/home')])
def test_publication_refuses_an_unavailable_home_volume_without_looping(tmp_path, monkeypatch, home):
    home = home.absolute()
    missing = {home, *home.parents}
    stat_path = Path.stat
    probes = []

    def available(path, *args, **kwargs):
        if path in missing:
            probes.append(path)
            assert len(probes) <= len(missing), 'parent walk repeated the unavailable volume root'
            raise FileNotFoundError(errno.ENOENT, 'test volume is absent', str(path))
        return stat_path(path, *args, **kwargs)

    monkeypatch.setattr(Path, 'stat', available)
    with pytest.raises(WorkError, match='home volume is unavailable'):
        WorkArea.for_publication(home, tmp_path / 'snapshot')
    assert probes


def test_allocation_guard_keeps_one_unchanged_lock_file(tmp_path):
    area = WorkArea(tmp_path)
    with area.allocate('snapshot', reason='first snapshot'):
        pass
    guard = area.root / '.allocation.lock'
    before = guard.stat()
    assert guard.read_bytes() == b''
    with area.allocate('snapshot', reason='second snapshot'):
        pass
    after = guard.stat()
    assert (after.st_dev, after.st_ino, after.st_mtime_ns, after.st_size) == (
        before.st_dev, before.st_ino, before.st_mtime_ns, before.st_size,
    )


def test_small_cleanup_pages_report_progress_for_zero_byte_payloads(tmp_path):
    area = WorkArea(tmp_path)
    with area.allocate('snapshot', reason='released copy', cleanup_on_exit=False) as group:
        group.payload.mkdir()
        for index in range(8):
            (group.payload / str(index)).touch()
    progress = []
    for _ in range(8):
        outcomes = collection.collect_area(area, max_entries=4)
        progress.extend(item for item in outcomes if item.path == group.path)
        if not group.path.exists():
            break
    assert not group.path.exists()
    assert any(item.status == 'deferred' and item.entries_removed for item in progress)
    assert sum(item.bytes_removed for item in progress) == 0
    assert sum(item.entries_removed for item in progress) == 9  # Eight files and their payload directory.


def test_the_smallest_pass_still_reaches_a_deep_file(tmp_path):
    """Only a removal costs an entry. Charging for the folders on the way kept such a file forever."""
    area = WorkArea(tmp_path)
    with area.allocate('snapshot', reason='released copy', cleanup_on_exit=False) as group:
        (group.payload / 'a' / 'b' / 'c').mkdir(parents=True)
        (group.payload / 'a' / 'b' / 'c' / 'file').write_bytes(b'x')
    removed = [collection.collect_area(area, max_entries=1)[0].entries_removed for _ in range(5)]
    assert removed == [1] * 5 and not group.path.exists()


def test_a_preview_skips_an_entry_that_is_removed_meanwhile(tmp_path, monkeypatch):
    """Cleanup of another process is no reason to call this one incomplete."""
    area = WorkArea(tmp_path)
    with area.allocate('snapshot', reason='released copy', cleanup_on_exit=False) as group:
        pass
    staged = area.root / f'atomic-file-{"a" * 32}.tmp'
    staged.write_bytes(b'left by a dead process')
    assert {removal.path for removal in collection.preview(tmp_path)[0]} == {group.path, staged}

    def removed_after_listing(path):
        shutil.rmtree(path.parent) if path.parent == group.path else path.unlink()
        return False

    monkeypatch.setattr(collection, 'exclusive_lock_held', removed_after_listing)
    assert collection.preview(tmp_path) == ([], [])


def test_a_folder_that_another_process_makes_anew_meanwhile_is_no_failure(tmp_path, monkeypatch):
    home, target = tmp_path / 'home', tmp_path / 'exports' / 'x'
    target.parent.mkdir()

    def outside():
        return WorkArea.for_publication(home, target, in_destination=True)

    with outside().allocate('export', reason='released copy', cleanup_on_exit=False) as group:
        pass
    collect_area = collection.collect_area

    def after_another_process(area, **budget):
        monkeypatch.setattr(collection, 'collect_area', collect_area)
        # Linux can give a new folder the number of one just removed, but not while that one is open.
        with contextlib.nullcontext() if os.name == 'nt' else os.scandir(area.root):
            assert outside().collect_released(group.path).status == 'removed'
            assert not area.root.exists()
            with outside().allocate('export', state='retained', reason='new work'):
                pass
        return collect_area(area, **budget)

    monkeypatch.setattr(collection, 'collect_area', after_another_process)
    assert collection.collect_external(home) == ()
    assert [result.status for result in collection.collect_external(home)] == ['retained']


def test_collection_defers_within_its_budget_while_allocation_is_owned(tmp_path):
    import time

    from daecore._exclusive_lock import acquire_lease

    area = WorkArea(tmp_path)
    with area.allocate('snapshot', state='retained', reason='an operation still needs this copy') as group:
        group.payload.write_bytes(b'keep')
    with acquire_lease(area.root / '.allocation.lock', exclusive=True):
        before = time.monotonic()
        [result] = collection.collect_area(area, seconds=0.02)
        assert time.monotonic() - before < 0.5
        assert result.status == 'deferred'
        assert group.payload.read_bytes() == b'keep'


def test_failed_lease_handle_setup_closes_the_raw_descriptor(tmp_path, monkeypatch):
    from daecore._exclusive_lock import acquire_lease

    descriptors = []

    def fail_open(descriptor, *_args, **_kwargs):
        descriptors.append(descriptor)
        raise OSError('file wrapper failed')

    monkeypatch.setattr(os, 'fdopen', fail_open)
    with pytest.raises(OSError, match='file wrapper failed'):
        with acquire_lease(tmp_path / 'lease.lock', exclusive=True):
            pytest.fail('failed handle setup admitted work')
    assert len(descriptors) == 1
    with pytest.raises(OSError):
        os.fstat(descriptors[0])


def test_an_overfull_area_can_reclaim_interrupted_allocations_and_accept_new_work(tmp_path):
    area = WorkArea(tmp_path)
    private_mkdir(area.root)
    # Empty generated groups represent a crash before control publication.
    # Exceed the former 4100-entry scan ceiling using real directory entries.
    for number in range(4101):
        private_mkdir(area.root / f'snapshot-{number:032x}')
    unknown = area.root / 'keep.txt'
    unknown.write_bytes(b'not owned by the collector')
    with pytest.raises(WorkError, match='full'):
        with area.allocate('snapshot', reason='must not exceed capacity'):
            pytest.fail('an overfull work area accepted new work')
    assert collection.preview_area(area) == ()  # Orphan recovery is owned by collect.
    for _ in range(12):
        # Group count is the deterministic bound here. Deadline behavior has a
        # separate contention test; filesystem speed must not decide capacity.
        results = collection.collect_area(area, max_groups=512, seconds=30)
        assert all(item.status in {'removed', 'deferred'} for item in results)
        if not results:
            break
    assert unknown.read_bytes() == b'not owned by the collector'
    assert _payload_groups(area) == [unknown]
    with area.allocate('snapshot', reason='capacity recovered') as group:
        group.payload.write_bytes(b'new work')
    assert group.cleanup.status == 'removed'


def test_inventory_timeout_preserves_completed_cleanup_and_reports_deferral(tmp_path, monkeypatch):
    area = WorkArea(tmp_path)
    private_mkdir(area.root)
    temporary = area.root / '..publication-roots.json.interrupted.tmp'
    temporary.write_bytes(b'{}')

    def incomplete(*_patterns, **_options):
        raise TimeoutError('inventory budget exhausted')

    monkeypatch.setattr(area.folder, 'names', incomplete)
    results = collection.collect_area(area)
    assert [(item.path, item.status, item.bytes_removed) for item in results] == [
        (temporary, 'removed', 2), (area.root, 'deferred', 0),
    ]
    assert not temporary.exists()


def test_normal_completion_removes_nested_empty_directories(tmp_path):
    area = WorkArea(tmp_path)
    with area.allocate("snapshot", reason="temporary snapshot") as group:
        (group.payload / "empty" / "nested").mkdir(parents=True)
        (group.payload / "memory.enc").write_bytes(b"encrypted")
        result = collection.collect_area(area)
        assert [item.status for item in result] == ["deferred"]
        assert group.path.exists()
    assert group.cleanup.status == "removed"
    assert group.cleanup.bytes_removed == len(b"encrypted")
    assert _payload_groups(area) == []


@pytest.mark.skipif(os.name != 'nt', reason='classic Windows path limit')
@pytest.mark.parametrize('collect', [False, True], ids=['owner-exit', 'scheduled-collection'])
@pytest.mark.parametrize('directory_length', [240, 257, 284],
                         ids=['long-leaf', 'enumeration-boundary', 'long-directory'])
def test_released_payloads_beyond_the_windows_path_limit_are_removed(tmp_path, collect, directory_length):
    from daecore.filesystem_walk import physical_path

    outside = tmp_path / 'keep'
    outside.write_bytes(b'outside the released work')
    area = WorkArea(tmp_path / 'home')
    with area.allocate('runtime-prune', reason='retired runtime', cleanup_on_exit=not collect) as group:
        # Moving a runtime into work makes previously reachable leaves longer.
        directory = group.payload / ('a' * (240 - len(str(group.payload)) - 1))
        if directory_length > 240:
            directory /= 'b' * (directory_length - 241)
        assert len(str(directory)) == directory_length
        target = physical_path(directory / 'compiled-module.cpython-312.pyc')
        assert len(str(directory / target.name)) > 260
        target.parent.mkdir(parents=True)
        target.write_bytes(b'released bytecode')
        target.chmod(stat.S_IREAD)
    results = collection.collect_area(area) if collect else (group.cleanup,)
    assert [(result.status, result.bytes_removed) for result in results] == [('removed', 17)]
    assert not group.path.exists()
    assert outside.read_bytes() == b'outside the released work'


@pytest.mark.skipif(os.name != 'nt', reason='Windows directory attributes')
def test_released_readonly_directories_are_removed(tmp_path):
    area = WorkArea(tmp_path)
    with area.allocate('snapshot', reason='released input') as group:
        nested = group.payload / 'nested'
        nested.mkdir(parents=True)
        (nested / 'content').write_bytes(b'released')
        (nested / 'content').chmod(stat.S_IREAD)
        nested.chmod(stat.S_IREAD)
        group.payload.chmod(stat.S_IREAD)
    assert group.cleanup.status == 'removed', group.cleanup
    assert not group.path.exists()


@pytest.mark.skipif(os.name != 'nt', reason='Windows readonly-attribute recovery')
def test_readonly_recovery_refuses_a_file_replaced_after_inspection(tmp_path, monkeypatch):
    area = WorkArea(tmp_path)
    replacement = tmp_path / 'replacement'
    replacement.write_bytes(b'keep replacement')
    replacement.chmod(stat.S_IREAD)
    saved = tmp_path / 'original'
    unlink = Path.unlink
    changed = False
    with area.allocate('snapshot', reason='released copy') as group:
        group.payload.write_bytes(b'disposable')
        group.payload.chmod(stat.S_IREAD)

        def exchange(path, *args, **kwargs):
            nonlocal changed
            if logical_path(path) == group.payload and not changed:
                changed = True
                path.rename(saved)
                replacement.rename(path)
                raise PermissionError('entry changed at removal')
            return unlink(path, *args, **kwargs)

        monkeypatch.setattr(Path, 'unlink', exchange)
    assert group.cleanup.status == 'failed'
    assert 'changed before readonly' in group.cleanup.reason
    assert group.payload.read_bytes() == b'keep replacement'
    assert group.payload.lstat().st_file_attributes & stat.FILE_ATTRIBUTE_READONLY


@pytest.mark.skipif(os.name != 'nt', reason='Windows case-insensitive paths')
def test_another_spelling_of_the_same_home_can_finish_released_work(tmp_path):
    area = WorkArea(tmp_path / 'MixedCaseHome')
    with area.allocate('snapshot', reason='released input', cleanup_on_exit=False) as group:
        group.payload.write_bytes(b'released')
    other = WorkArea(Path(str(area.home).swapcase()))
    assert other.root == area.root
    assert other.retention(group.path) == 'ready'
    assert other.collect_released(group.path).status == 'removed'
    assert not group.path.exists()


def _junction(path, target):
    def quote(value):
        return "'" + str(value).replace("'", "''") + "'"

    created = subprocess.run([
        'powershell', '-NoProfile', '-NonInteractive', '-Command',
        f'New-Item -ItemType Junction -Path {quote(path)} -Target {quote(target)} | Out-Null',
    ], capture_output=True, text=True, timeout=20)
    assert created.returncode == 0, created.stderr


@pytest.mark.skipif(os.name != 'nt', reason='Windows directory junctions')
def test_removing_a_readonly_junction_never_changes_its_target(tmp_path):
    import ctypes
    from ctypes import wintypes

    outside = tmp_path / 'outside'
    outside.mkdir()
    (outside / 'keep').write_bytes(b'unrelated data')
    before = outside.stat()
    area = WorkArea(tmp_path / 'home')
    with area.allocate('snapshot', reason='released copy') as group:
        group.payload.mkdir()
        link = group.payload / 'link'
        _junction(link, outside)
        set_attributes = ctypes.WinDLL('kernel32', use_last_error=True).SetFileAttributesW
        set_attributes.argtypes = [wintypes.LPCWSTR, wintypes.DWORD]
        set_attributes.restype = wintypes.BOOL
        assert set_attributes(str(link), link.lstat().st_file_attributes | stat.FILE_ATTRIBUTE_READONLY)
        assert link.lstat().st_file_attributes & stat.FILE_ATTRIBUTE_READONLY
    assert group.cleanup.status == 'removed', group.cleanup
    after = outside.stat()
    assert (after.st_dev, after.st_ino, after.st_file_attributes) == (
        before.st_dev, before.st_ino, before.st_file_attributes,
    )
    assert (outside / 'keep').read_bytes() == b'unrelated data'


@pytest.mark.skipif(os.name != 'nt', reason='Windows directory junctions')
def test_home_aliases_use_one_work_owner_and_publication_boundary(tmp_path, monkeypatch):
    from daecore import _atomic_file, paths

    physical = tmp_path / 'physical'
    physical.mkdir()
    alias = tmp_path / 'alias'
    _junction(alias, physical)
    monkeypatch.setattr(paths, 'home', lambda: alias)
    try:
        assert _atomic_file.publication_area(physical / 'state').home == physical
        with WorkArea(alias).allocate('snapshot', state='retained', reason='same physical owner') as group:
            group.payload.write_bytes(b'keep until release')
        with WorkArea(physical).open(group.path) as reopened:
            assert reopened.payload.read_bytes() == b'keep until release'
            reopened.release()
        assert not group.path.exists()
    finally:
        alias.rmdir()


@pytest.mark.parametrize("state", ["resumable", "retained"])
def test_a_deadline_that_another_release_recorded_does_not_release_a_dependency(tmp_path, state):
    area = WorkArea(tmp_path)
    with area.allocate("receive", state=state, reason="approved receive") as group:
        group.payload.write_bytes(b"encrypted")
    control = group.path / 'control.json'
    control.write_text(json.dumps({**json.loads(control.read_bytes()), 'deadline': 0}), encoding='utf-8')
    assert collection.collect_area(area)[0].status == "retained"
    with area.open(group.path) as reader:
        assert reader.payload.read_bytes() == b"encrypted"
        assert collection.collect_area(area)[0].status == "deferred"
    assert group.payload.read_bytes() == b"encrypted"
    with area.open(group.path) as owner:
        owner.release()
    assert not group.path.exists()


@pytest.mark.parametrize("boundary", ["before-record", "record-temporary", "after-payload"])
def test_real_process_death_at_allocation_and_publication_is_reclaimed(tmp_path, boundary):
    before = """
import tempfile
create_temporary = tempfile.mkstemp
def before_record(*args, **kwargs):
    if kwargs.get('prefix') == '.control.json.':
        os._exit(77)
    return create_temporary(*args, **kwargs)
tempfile.mkstemp = before_record
"""
    temporary = """
replace = os.replace
def before_replace(source, destination, **kwargs):
    if Path(destination).name == 'control.json':
        os._exit(77)
    return replace(source, destination, **kwargs)
os.replace = before_replace
"""
    setup = (
        before
        if boundary == "before-record"
        else temporary
        if boundary == "record-temporary"
        else ""
    )
    child = _child(
        tmp_path,
        setup
        + """
with area.allocate('snapshot', reason='scratch') as group:
    group.payload.mkdir()
    (group.payload / 'result.enc').write_bytes(b'encrypted')
    os._exit(77)
""",
    )
    assert child.returncode == 77, child.stderr
    area = WorkArea(tmp_path)
    [group] = _payload_groups(area)
    assert (group / 'payload').exists() is (boundary == 'after-payload')
    assert (group / 'control.json').exists() is (boundary == 'after-payload')
    temporaries = list(group.glob('.control.json.*.tmp'))
    assert bool(temporaries) is (boundary == 'record-temporary')
    assert {item.status for item in collection.collect_area(area)} == {"removed"}
    assert _payload_groups(area) == []


def test_a_folder_without_a_record_or_a_payload_is_not_a_group(tmp_path):
    """Creation and removal both pass through that state, so a process that died can leave it."""
    area, name = WorkArea(tmp_path), 'a' * 32
    with area.allocate('import', work_id=name, state='retained', reason='x', reference='old') as group:
        pass
    (group.path / 'control.json').unlink()
    assert not area.holds(group.path)
    assert area.retained_references('import', deadline=time.monotonic() + 5) == set()
    with area.allocate('import', work_id=name, state='retained', reason='again', reference='new'):
        assert area.holds(group.path)
    assert area.retained_references('import', deadline=time.monotonic() + 5) == {'new'}


def _area_outside(tmp_path):
    (tmp_path / 'exports').mkdir(exist_ok=True)
    return WorkArea.for_publication(tmp_path / 'home', tmp_path / 'exports' / 'x', in_destination=True)


@pytest.mark.parametrize('place', [WorkArea, _area_outside])
def test_a_creation_that_fails_leaves_no_folder(tmp_path, monkeypatch, place):
    area, name = place(tmp_path), 'a' * 32
    with monkeypatch.context() as full:
        full.setattr(work_area, 'write_record', lambda *_: (_ for _ in ()).throw(WorkError('no space left')))
        with pytest.raises(WorkError, match='no space left'), area.allocate('import', work_id=name, reason='x'):
            pytest.fail('a group without a record was handed out')
    if place is WorkArea:
        assert _payload_groups(area) == []
    else:
        assert not area.root.exists() and area.external_areas() == ()


def test_a_payload_without_a_record_is_never_replaced(tmp_path):
    area, name = WorkArea(tmp_path), 'a' * 32
    with area.allocate('import', work_id=name, state='retained', reason='x') as group:
        group.payload.write_bytes(b'keep')
    (group.path / 'control.json').unlink()
    with pytest.raises(FileExistsError), area.allocate('import', work_id=name, reason='x'):
        pytest.fail('a payload without an owner was replaced')
    with pytest.raises(WorkError, match='no retention record'):
        area.retained_references('import', deadline=time.monotonic() + 5)
    assert group.payload.read_bytes() == b'keep'


def test_opening_waits_for_the_present_owner_and_lets_it_finish(tmp_path, monkeypatch):
    area = WorkArea(tmp_path)
    with area.allocate('import', state='retained', reason='x') as group:
        group.payload.write_bytes(b'x')
    present = contextlib.ExitStack()
    present.enter_context(area.open(group.path))
    with pytest.raises(LockHeldError), area.open(group.path, timeout=0):
        pytest.fail('two owners hold one group')
    # The owner's own end needs the allocation lock, so the wait must not keep it.
    monkeypatch.setattr(lock_wait, 'time', SimpleNamespace(monotonic=time.monotonic, sleep=lambda _seconds: present.close()))
    with area.open(group.path, timeout=5) as opened:
        assert opened.payload.read_bytes() == b'x'


def test_real_process_death_during_deletion_keeps_the_removal_record(tmp_path):
    child = _child(
        tmp_path,
        """
original_unlink = Path.unlink
def crash_midway(path, *args, **kwargs):
    result = original_unlink(path, *args, **kwargs)
    if path.name == 'one.enc':
        os._exit(77)
    return result
with area.allocate('snapshot', reason='scratch') as group:
    group.payload.mkdir()
    (group.payload / 'one.enc').write_bytes(b'one')
    (group.payload / 'two.enc').write_bytes(b'two')
    Path.unlink = crash_midway
""",
    )
    assert child.returncode == 77, child.stderr
    area = WorkArea(tmp_path)
    (group,) = _payload_groups(area)
    assert (group / "control.json").exists()
    assert collection.collect_area(area)[0].status == "removed"
    assert not group.exists()


def test_missing_or_invalid_ownership_preserves_payload_and_other_files(tmp_path):
    area = WorkArea(tmp_path)
    with area.allocate("receive", state="resumable", reason="pending") as group:
        group.payload.write_bytes(b"keep")
    control = group.path / "control.json"
    original = control.read_bytes()
    control.unlink()
    assert collection.collect_area(area)[0].status == "retained"
    for record in [b"{broken", original.replace(b'"resumable"', b"[]")]:
        control.write_bytes(record)
        assert collection.collect_area(area)[0].status == "failed"
        assert group.payload.read_bytes() == b"keep"
    control.write_bytes(original)
    unrelated = tmp_path / "queries.jsonl.archive" / "old.partial"
    unrelated.parent.mkdir()
    unrelated.write_bytes(b"history")
    assert collection.collect_area(area)[0].status == "retained"
    assert unrelated.read_bytes() == b"history"


def test_bounded_removal_retries_without_losing_the_owner(tmp_path):
    assert (
        _child(
            tmp_path,
            """
with area.allocate('snapshot', reason='scratch') as group:
    group.payload.mkdir()
    for i in range(20):
        (group.payload / f'{i}.enc').write_bytes(b'x')
    os._exit(77)
""",
        ).returncode
        == 77
    )
    area = WorkArea(tmp_path)
    (path,) = _payload_groups(area)
    result = collection.collect_area(area, max_entries=5)
    assert result[0].status == "deferred"
    assert (path / "control.json").exists()
    assert len(list((path / "payload").iterdir())) < 20
    for _ in range(10):
        collection.collect_area(area, max_entries=5)
        if not path.exists():
            break
    assert not path.exists()


def test_collection_cursor_does_not_starve_later_groups(tmp_path):
    area = WorkArea(tmp_path)
    for _ in range(6):
        with area.allocate("receive", state="resumable", reason="pending") as group:
            group.payload.write_bytes(b"keep")
    seen = set()
    for _ in range(3):
        # A fresh collector models a daemon restart between passes.
        seen.update(result.path for result in collection.collect_area(WorkArea(tmp_path), max_groups=2))
    assert seen == set(_payload_groups(area))


def test_an_external_root_must_be_supplied_by_the_owner(tmp_path):
    import hashlib

    home = tmp_path / 'home'
    name = '.daecore-work-' + hashlib.sha256(os.path.normcase(str(home)).encode('utf-8')).hexdigest()[:16]
    area = WorkArea.for_publication(home, tmp_path / 'publication' / 'x', in_destination=True)
    assert area.root == tmp_path / 'publication' / name
    with area.allocate("snapshot", state="retained", reason="publication") as group:
        group.payload.write_bytes(b"keep")
    assert collection.collect_area(WorkArea(home)) == ()
    record = json.loads((group.path / "control.json").read_bytes())
    record["payload"] = str(tmp_path / "do-not-touch")
    (group.path / "control.json").write_text(json.dumps(record), encoding="utf-8")
    assert collection.collect_area(area)[0].status == "failed"
    assert group.payload.read_bytes() == b"keep"


@pytest.mark.parametrize('boundary', ['create', 'remove'])
def test_external_io_cannot_hold_up_home_work(tmp_path, monkeypatch, boundary):
    import threading
    from concurrent.futures import ThreadPoolExecutor

    from daecore._atomic_file import atomic_write_bytes

    home = tmp_path / 'home'
    home.mkdir()
    monkeypatch.setenv('DAECORE_HOME', str(home))
    area = WorkArea.for_publication(home, tmp_path / 'exports' / 'x', in_destination=True)
    entered, release = threading.Event(), threading.Event()
    mkdir, unlink = Path.mkdir, Path.unlink

    def slow_mkdir(path, *args, **kwargs):
        if boundary == 'create' and path == area.root:
            entered.set()
            assert release.wait(10), 'test did not release the external volume'
        return mkdir(path, *args, **kwargs)

    def slow_unlink(path, *args, **kwargs):
        if boundary == 'remove' and logical_path(path).parent.parent == area.root and path.name == 'payload':
            entered.set()
            assert release.wait(10), 'test did not release the external volume'
        return unlink(path, *args, **kwargs)

    monkeypatch.setattr(Path, 'mkdir', slow_mkdir)
    monkeypatch.setattr(Path, 'unlink', slow_unlink)

    def external_work():
        with area.allocate('snapshot', reason='external publication') as group:
            group.payload.write_bytes(b'external bytes')
        return group.cleanup

    def home_work():
        assert atomic_write_bytes(home / 'state.json', b'home remains available')
        with WorkArea(home).allocate('snapshot', reason='independent home work', timeout=0.5) as group:
            group.payload.write_bytes(b'independent')
        return group.cleanup

    with ThreadPoolExecutor(max_workers=2) as pool:
        external = pool.submit(external_work)
        try:
            assert entered.wait(5), 'foreign I/O was not reached'
            independent = pool.submit(home_work)
            assert independent.result(timeout=5).status == 'removed'
            assert (home / 'state.json').read_bytes() == b'home remains available'
        finally:
            release.set()
        assert external.result(timeout=5).status == 'removed'
    assert not area.root.exists()
    assert WorkArea(home).external_areas() == ()


def test_external_publication_crash_is_collected_without_repeating_the_export(tmp_path):
    result = _child(tmp_path / 'home', '''
area = WorkArea.for_publication(home, home.parent / 'exports' / 'x', in_destination=True)
with area.allocate('checkpoint', reason='unpublished checkpoint scratch') as group:
    (group.payload / 'empty' / 'nested').mkdir(parents=True)
    (group.payload / 'store.enc').write_bytes(b'encrypted checkpoint copy')
    print(area.root, flush=True)
    os._exit(77)
''')
    assert result.returncode == 77, result.stderr
    root = Path(result.stdout.strip())
    preserved = root.parent / 'user-export.enc'
    preserved.write_bytes(b'user-owned export')
    area = WorkArea(tmp_path / 'home')
    assert len(area.external_areas()) == 1
    results = collection.collect_external(area.home)
    assert any(item.status == 'removed' and item.bytes_removed for item in results)
    assert not root.exists()
    assert area.external_areas() == ()
    assert collection.collect_external(area.home) == ()
    assert preserved.read_bytes() == b'user-owned export'


def test_publication_recovers_when_retirement_registry_write_fails(tmp_path, monkeypatch):
    home = tmp_path / 'home'
    destination = tmp_path / 'exports' / 'state.json'
    area = WorkArea.for_publication(home, destination.parent / 'x', in_destination=True)
    replace = os.replace
    failed = []

    def interrupt_retirement(source, destination, **directories):
        registry = Path(destination).name == '.publication-roots.json'
        if registry and not json.loads(renames.source_bytes(source, **directories))['roots'] and not failed:
            failed.append(True)
            raise OSError('publication registry write failed')
        return replace(source, destination, **directories)

    monkeypatch.setattr(os, 'replace', interrupt_retirement)
    assert publication.publish_bytes(area, destination, b'first')
    assert failed, 'the failure must occur after directory removal'
    assert publication.publish_bytes(area, destination, b'second')
    assert destination.read_bytes() == b'second'
    assert collection.collect_external(home) == ()


def test_publication_can_restore_its_lost_registry_without_losing_retained_work(tmp_path):
    home = tmp_path / 'home'
    destination = tmp_path / 'exports' / 'state.json'
    area = WorkArea.for_publication(home, destination, in_destination=True)
    with area.allocate('snapshot', state='retained', reason='a recovery copy') as group:
        group.payload.write_bytes(b'keep')
    (home / 'work' / '.publication-roots.json').unlink()
    restarted = WorkArea.for_publication(home, destination, in_destination=True)
    assert publication.publish_bytes(restarted, destination, b'complete')
    assert destination.read_bytes() == b'complete'
    assert group.payload.read_bytes() == b'keep'
    assert WorkArea(home).external_areas()[0].root == area.root
    with restarted.open(group.path) as owner:
        owner.release()
    assert not area.root.exists()


def test_a_reused_area_can_publish_after_another_collector_retires_its_root(tmp_path):
    home = tmp_path / 'home'
    destination = tmp_path / 'exports' / 'state.json'
    area = WorkArea.for_publication(home, destination.parent / 'x', in_destination=True)
    with area.allocate('snapshot', reason='released copy', cleanup_on_exit=False) as group:
        group.payload.write_bytes(b'old')
    assert any(result.status == 'removed' for result in collection.collect_external(home))
    assert not area.root.exists()
    assert publication.publish_bytes(area, destination, b'new')
    assert destination.read_bytes() == b'new'


def test_external_registration_crash_before_directory_creation_leaves_no_residue(tmp_path):
    result = _child(tmp_path / 'home', '''
area = WorkArea.for_publication(home, home.parent / 'exports' / 'x', in_destination=True)
mkdir = Path.mkdir
def die_at_external_creation(path, *args, **kwargs):
    if path == area.root:
        os._exit(78)
    return mkdir(path, *args, **kwargs)
Path.mkdir = die_at_external_creation
with area.allocate('checkpoint', reason='unpublished export'):
    raise AssertionError('creation crash did not run')
''')
    assert result.returncode == 78, result.stderr
    area = WorkArea(tmp_path / 'home')
    assert collection.collect_external(area.home)[0].status == 'removed'
    assert collection.collect_external(area.home) == ()


def test_external_registration_recovers_after_ownership_precedes_the_final_registry_write(tmp_path):
    result = _child(tmp_path / 'home', '''
import json
from tests._helpers.renames import source_bytes
area = WorkArea.for_publication(home, home.parent / 'exports' / 'x', in_destination=True)
replace = os.replace
def interrupt_identity(source, destination, **directories):
    if Path(destination).name == '.publication-roots.json':
        roots = json.loads(source_bytes(source, **directories))['roots']
        if any(identity is not None for identity in roots.values()):
            os._exit(78)
    return replace(source, destination, **directories)
os.replace = interrupt_identity
with area.allocate('checkpoint', reason='unpublished export'):
    raise AssertionError('registration interruption did not occur')
''')
    assert result.returncode == 78, result.stderr
    area = WorkArea(tmp_path / 'home')
    collection.collect_area(area)
    results = collection.collect_external(area.home)
    assert all(item.status not in {'failed', 'deferred'} for item in results), results
    assert area.external_areas() == ()
    assert not list((tmp_path / 'exports').iterdir())
    assert not list(area.root.glob('publication-lock-*.tmp'))


def test_full_external_registry_preserves_dependencies_and_home_publication(tmp_path, monkeypatch):
    from daecore._atomic_file import atomic_write_bytes

    home = tmp_path / 'home'
    monkeypatch.setenv('DAECORE_HOME', str(home))
    groups = []
    for index in range(64):
        area = WorkArea.for_publication(home, tmp_path / str(index) / 'x', in_destination=True)
        with area.allocate('snapshot', state='retained', reason='required recovery copy') as group:
            group.payload.write_bytes(b'keep')
        groups.append(group)
    extra = WorkArea.for_publication(home, tmp_path / 'extra' / 'x', in_destination=True)
    with pytest.raises(WorkError, match='too many unfinished publication'):
        with extra.allocate('snapshot', reason='capacity exhausted'):
            pytest.fail('a full registry admitted another root')
    assert atomic_write_bytes(home / 'state.json', b'home is still available')
    assert len(WorkArea(home).external_areas()) == 64
    assert not extra.root.exists()
    assert all(group.payload.read_bytes() == b'keep' for group in groups)
    assert all(item.status == 'removed' for item in collection.collect_area(WorkArea(home)))
    assert not list((home / 'work').glob('publication-lock-*.tmp'))


@pytest.mark.skipif(os.name != 'nt', reason='only Windows retries a replace a sharing violation blocked')
def test_a_save_made_while_a_replace_waits_to_retry_is_kept(tmp_path, monkeypatch):
    """The destination is compared before every attempt, not once: an editor
    that held the file open, blocking the first attempt, may save before the
    retry, and that save must survive."""
    destination = tmp_path / 'config.json'
    destination.write_bytes(b'approved\n')
    staged = tmp_path / 'staged'
    staged.write_bytes(b'replacement\n')
    saved = b'saved by the editor that held the file\n'
    replace = os.replace
    attempts = []

    def blocked_while_saving(source, target):
        attempts.append(target)
        if len(attempts) == 1:
            Path(target).write_bytes(saved)
            raise PermissionError(errno.EACCES, 'the file is open in another process')
        return replace(source, target)

    monkeypatch.setattr(os, 'replace', blocked_while_saving)

    with pytest.raises(PreimageChanged) as raised:
        replace_file(staged, destination, replaces=hashlib.sha256(b'approved\n').hexdigest())

    assert raised.value.subject == 'content' and len(attempts) == 1
    assert destination.read_bytes() == saved and staged.exists()


def test_published_external_bytes_do_not_wait_for_registry_cleanup(tmp_path, monkeypatch):
    from contextlib import ExitStack
    from time import monotonic

    from daecore._exclusive_lock import acquire_lease

    home = tmp_path / 'home'
    area = WorkArea.for_publication(home, tmp_path / 'exports' / 'x', in_destination=True)
    destination = area.root.parent / 'snapshot'
    replace_file = publication.replace_file
    with ExitStack() as blocker:
        def publish_then_contend(source, target, **options):
            replace_file(source, target, **options)
            if target == destination:
                blocker.enter_context(acquire_lease(home / 'work' / '.publication.lock', exclusive=True))

        monkeypatch.setattr(publication, 'replace_file', publish_then_contend)
        started = monotonic()
        assert publication.publish_bytes(area, destination, b'published')
        assert monotonic() - started < 5.0  # A wait for that lock lasts ten seconds.
        assert destination.read_bytes() == b'published'
    outcomes = collection.collect(home)
    assert all(item.status not in {'failed', 'deferred'} for item in outcomes), outcomes
    assert not area.root.exists()
    assert not list((home / 'work').glob('publication-lock-*.tmp'))


def test_a_replaced_external_publication_root_is_preserved(tmp_path):
    home = tmp_path / 'home'
    area = WorkArea.for_publication(home, tmp_path / 'exports' / 'x', in_destination=True)
    with area.allocate('snapshot', state='retained', reason='retained export') as group:
        group.payload.write_bytes(b'original snapshot')
    old = area.root.with_name('preserved-original')
    area.root.rename(old)
    area.root.mkdir()
    unknown = area.root / 'keep'
    unknown.write_bytes(b'other files')
    results = collection.collect_external(home)
    assert all(item.status == 'failed' for item in results)
    assert unknown.read_bytes() == b'other files'
    assert (old / group.path.name / 'payload').read_bytes() == b'original snapshot'


@only_windows_refuses
def test_a_file_that_another_program_reads_delays_the_removal_of_its_group(tmp_path, scanner):
    with WorkArea(tmp_path / 'home').allocate('snapshot', reason='finished') as group:
        group.payload.mkdir()
        (group.payload / 'copy').write_bytes(b'new')
        scanner.open(group.payload / 'copy', lets='read write')
    assert group.cleanup.status == 'removed' and scanner.waited > 0
    assert not group.path.exists()


@only_windows_refuses
def test_a_file_that_stays_open_leaves_its_group_for_the_next_cleanup(tmp_path, scanner):
    scanner.stuck = True
    area = WorkArea(tmp_path / 'home')
    with area.allocate('snapshot', reason='finished') as group:
        group.payload.write_bytes(b'new')
        scanner.open(group.payload, lets='read write')
    assert group.cleanup.status == 'failed' and group.payload.exists()
    scanner.close()
    assert [result.status for result in collection.collect_area(area)] == ['removed']


@only_windows_refuses
def test_a_finished_file_that_another_program_reads_still_gets_its_new_name_and_can_be_withdrawn(tmp_path, scanner):
    home, target = tmp_path / 'home', tmp_path / 'export'
    area = WorkArea.for_publication(home, target, in_destination=True)
    with publication.staged_file(area) as staged:
        staged.write(b'export')
        scanner.open(staged.path, lets='read write')
        assert staged.publish_new([target]) == target
        waited = scanner.waited
        assert waited > 0 and target.read_bytes() == b'export'
        scanner.open(target, lets='read write')
        assert staged.withdraw_published(sha256=hashlib.sha256(b'export').hexdigest())
    assert scanner.waited > waited and not list(tmp_path.glob('export*'))


def test_a_group_replaced_since_lease_acquisition_is_rejected(tmp_path):
    area = WorkArea(tmp_path)
    with area.allocate("receive", state="resumable", reason="pending") as group:
        before = group.path.with_name(group.path.name + "-kept")
        if os.name == 'nt':
            with pytest.raises(PermissionError):
                group.path.rename(before)
            assert group.path.exists()
            return
        group.path.rename(before)
        group.path.mkdir()
        (group.path / "control.json").write_bytes((before / "control.json").read_bytes())
        group.payload.write_bytes(b"foreign replacement")
        with pytest.raises(WorkError, match="identity changed"):
            group.release()
    assert group.cleanup.status == "failed"
    assert group.payload.read_bytes() == b"foreign replacement"


def test_a_reader_remains_protected_after_its_writer_exits(tmp_path):
    producer = _child(tmp_path, '''
with area.allocate('receive', state='resumable', reason='approved request', work_id='a' * 64) as group:
    group.payload.write_bytes(b'encrypted')
''')
    assert producer.returncode == 0, producer.stderr
    reader = _child(tmp_path, '''
with area.open(area.root / ('receive-' + 'a' * 64)) as group:
    print('leased', flush=True)
    input()
    assert group.payload.read_bytes() == b'encrypted'
''', wait=False)
    try:
        assert reader.stdout.readline().strip() == 'leased'
        assert collection.collect(tmp_path)[0].status == 'deferred'
        out, err = reader.communicate('\n', timeout=20)
        assert reader.returncode == 0, out + err
    finally:
        if reader.poll() is None:
            reader.kill()
            reader.wait(timeout=10)
    with WorkArea(tmp_path).open(tmp_path / 'work' / ('receive-' + 'a' * 64)) as owner:
        owner.release()
    assert _payload_groups(WorkArea(tmp_path)) == []


def test_concurrent_allocators_have_independent_lifetimes(tmp_path):
    children = [_child(tmp_path, '''
with area.allocate('snapshot', reason='scratch') as group:
    group.payload.write_bytes(b'encrypted')
    print('leased', flush=True)
    input()
''', wait=False) for _ in range(4)]
    try:
        for child in children:
            assert child.stdout.readline().strip() == 'leased'
        assert [r.status for r in collection.collect(tmp_path)] == ['deferred'] * 4
        for child in children:
            out, err = child.communicate('\n', timeout=20)
            assert child.returncode == 0, out + err
    finally:
        for child in children:
            if child.poll() is None:
                child.kill()
                child.wait(timeout=10)
    assert _payload_groups(WorkArea(tmp_path)) == []
    assert sorted(p.name for p in (tmp_path / 'work').iterdir()) == ['.allocation.lock', '.cursor', '.publication.lock']


def test_death_after_final_lease_removal_leaves_only_reapable_empty_allocation(tmp_path):
    child = _child(tmp_path, '''
original = Path.unlink
def die_after_lock(path, *args, **kwargs):
    result = original(path, *args, **kwargs)
    if path.name == '.lease.lock':
        os._exit(77)
    return result
with area.allocate('snapshot', reason='scratch') as group:
    group.payload.write_bytes(b'encrypted')
    Path.unlink = die_after_lock
''')
    assert child.returncode == 77, child.stderr
    assert collection.collect(tmp_path)[0].status == 'removed'
    assert _payload_groups(WorkArea(tmp_path)) == []


def test_preview_cannot_delete_a_new_group_at_the_old_path(tmp_path):
    assert _child(tmp_path, '''
with area.allocate('snapshot', reason='scratch') as group:
    group.payload.write_bytes(b'old')
    os._exit(77)
''').returncode == 77
    area = WorkArea(tmp_path)
    (candidate,) = collection.preview_area(area)
    original = candidate.path.with_name(candidate.path.name + '-original')
    candidate.path.rename(original)
    private_mkdir(candidate.path)
    (candidate.path / 'control.json').write_bytes((original / 'control.json').read_bytes())
    (candidate.path / 'payload').write_bytes(b'new')
    assert collection.remove(area.home, candidate).status == 'changed'
    assert (candidate.path / 'payload').read_bytes() == b'new'
    assert (original / 'payload').read_bytes() == b'old'


def test_a_reader_does_not_release_its_owner(tmp_path):
    area = WorkArea(tmp_path)
    with area.allocate('receive', state='resumable', reason='pending') as group:
        group.payload.write_bytes(b'keep')
        with WorkArea(tmp_path).read_payload(group.path) as payload:
            assert payload.read_bytes() == b'keep'
        assert collection.collect_area(area)[0].status == 'deferred'
        assert group.payload.read_bytes() == b'keep'
    assert collection.collect_area(area)[0].status == 'retained'


def test_reader_exit_does_not_wait_for_unrelated_collection(tmp_path):
    import time

    from daecore._exclusive_lock import acquire_lease

    area = WorkArea(tmp_path)
    with area.allocate('receive', state='resumable', reason='pending') as group:
        group.payload.write_bytes(b'keep')
    reader = area.read_payload(group.path)
    assert reader.__enter__().read_bytes() == b'keep'
    with acquire_lease(area.root / '.allocation.lock', exclusive=True):
        started = time.monotonic()
        reader.__exit__(None, None, None)
        assert time.monotonic() - started < 1.0
    with area.pin('external-read', 'd' * 32, reason='reader finished'):
        reader = area.pin('external-read', 'd' * 32, reason='reader finished')
        reader.__enter__()
        with acquire_lease(area.root / '.allocation.lock', exclusive=True):
            started = time.monotonic()
            reader.__exit__(None, None, None)
            assert time.monotonic() - started < 1.0
    with area.open(group.path) as owner:
        owner.release()
    assert not group.path.exists()


def test_readers_can_join_a_live_writer_and_outlive_its_release(tmp_path):
    area = WorkArea(tmp_path)
    with area.allocate('receive', state='resumable', reason='pending', work_id='a' * 32) as group:
        group.payload.write_bytes(b'keep')
        reader = _child(tmp_path, '''
with area.read_payload(area.root / ('receive-' + 'a' * 32)) as payload:
    assert payload.read_bytes() == b'keep'
    print('reading', flush=True)
    input()
    assert payload.read_bytes() == b'keep'
''', wait=False)
        try:
            assert reader.stdout.readline().strip() == 'reading'
            group.release()
        except BaseException:
            reader.kill()
            reader.wait(timeout=10)
            raise
    try:
        assert group.cleanup.status == 'deferred'
        assert group.payload.read_bytes() == b'keep'
        assert collection.collect_area(area)[0].status == 'deferred'
        output, error = reader.communicate('\n', timeout=20)
        assert reader.returncode == 0, output + error
        assert not group.path.exists()
    finally:
        if reader.poll() is None:
            reader.kill()
            reader.wait(timeout=10)
