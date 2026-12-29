"""A move on one drive renames the home folder: nothing is copied, and nothing is left behind."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pytest

from daecore import home_pointer
from daecore.daemon.relocation import coordinator, mover, planning
from daecore.daemon.relocation import retirement as relocation_retirement
from daecore.daemon.relocation.copy import read_relocation_record, relocation_record_path
from daecore.daemon.relocation.outcome import SERVICE_ON_DEMAND, SERVICE_RUNNING
from daecore.relay_support import home_location, identity
from tests._helpers.renames import lands_at


def _home(tmp_path, monkeypatch):
    source = tmp_path / 'source-home'
    source.mkdir()
    (source / 'operator-note').write_bytes(b'preserve')
    home_pointer.record_home(source)
    monkeypatch.setattr(identity, 'tcp_alive', lambda *_a, **_k: False)
    monkeypatch.setattr(coordinator, 'restart_daemon', lambda _target: pytest.fail('an inactive daemon was started'))
    return source


def _folder_identity(path: Path) -> list[int]:
    info = path.lstat()
    return [info.st_dev, info.st_ino]


def _last_record() -> dict:
    _home, journal = home_pointer.recorded_move()
    return read_relocation_record(journal)


def _collect():
    from daecore.operations.contract import Initiator
    from daecore.operations.registry import BACKGROUND_ENTRYPOINT_OPERATION_TYPES
    from daecore.operations.runtime import operation_scope

    with operation_scope(BACKGROUND_ENTRYPOINT_OPERATION_TYPES['artifact-prune'], initiator=Initiator.SCHEDULER):
        return relocation_retirement.collect_relocation_artifacts()


def _barrier_cleared() -> bool:
    from daecore.daemon.maintenance.intent import read_maintenance_intent
    from daecore.daemon.maintenance.manifest import read_maintenance_manifest

    return read_maintenance_intent() is None and read_maintenance_manifest() is None


def test_a_move_on_one_drive_renames_the_folder_and_leaves_nothing_behind(tmp_path, monkeypatch):
    from daecore.daemon.relocation.last_move import old_folder

    source = _home(tmp_path, monkeypatch)
    before, flushed = _folder_identity(source), []
    target = tmp_path / 'moved' / 'daecore'
    monkeypatch.setattr(mover, 'sync_parent', lambda path: flushed.append((path, path.exists())))

    plan = planning.plan_relocate_home(source, target)
    assert plan.allowed and plan.method == 'rename', plan.reason
    result = coordinator.relocate_home(plan)

    assert result.successful, result.detail
    assert result.service == SERVICE_ON_DEMAND and result.rename_refused is None
    # A power loss right after the move finds both the folder and the record of it.
    assert flushed == [(target, True), (home_location.home_pointer_path(), True)]
    # The folder itself moved: the same directory, under its new name.
    assert not source.exists()
    assert _folder_identity(target) == before
    assert (target / 'operator-note').read_bytes() == b'preserve'
    assert not (target / 'daecore.retired.json').exists()
    assert home_location.daecore_home() == target
    assert 'DAECORE_HOME' not in os.environ
    assert _barrier_cleared()
    record = _last_record()
    assert (record['method'], record['phase'], record['removable']) == ('rename', 'activated', None)

    # Cleanup has nothing to remove, keeps the move remembered, and never touches the home.
    _collect()
    assert (target / 'operator-note').read_bytes() == b'preserve'
    assert relocation_record_path(record['journal_id']).exists()
    assert read_relocation_record(record['journal_id'])['retirement']['released'] is True
    assert relocation_retirement.left_by_moves() == ()
    # A folder some program makes later at the old name is not something the move left.
    source.mkdir()
    (source / 'stray.log').write_bytes(b'x')
    assert old_folder() is None


@pytest.mark.parametrize('models', ['inside', 'outside'])
def test_a_renamed_home_finds_its_runtime_and_models_at_the_new_name(tmp_path, monkeypatch, models):
    """What names a path inside the home is written again for the new name, including model ownership."""
    from daecore.daemon import candidate_checks
    from daecore.inference.model.cache import record_runtime_lease
    from daecore.inference.profile import load_state
    from daecore.paths import models_home
    from daecore.relay_support.runtime_selection import read_runtime_pointer, select_runtime
    from tests._helpers.execution_profile import write_execution_profile
    from tests._helpers.runtime_targets import make_runtime_target

    if models == 'inside':
        monkeypatch.delenv('DAECORE_MODELS_HOME', raising=False)
    else:
        monkeypatch.setenv('DAECORE_MODELS_HOME', str(tmp_path / 'shared-models'))
    source = _home(tmp_path, monkeypatch)
    runtime = make_runtime_target(source, 'daecore-test')
    with (runtime / 'pyvenv.cfg').open('a') as settings:
        settings.write('relocatable = true\n')  # Only a relocatable runtime can move with its home.
    record_runtime_lease((), runtime_path=runtime)
    (runtime.parent / 'current').write_text(str(runtime))
    write_execution_profile(runtime_target=runtime)
    # Full package validation has its own installed drill; this checks the renamed runtime is the one selected.
    monkeypatch.setattr(candidate_checks, 'validate_runtime_candidate', lambda _root: None)
    target = tmp_path / 'target-home'

    result = coordinator.relocate_home(planning.plan_relocate_home(source, target))

    assert result.successful, result.detail
    assert _last_record()['method'] == 'rename'
    moved = target / 'runtime' / 'daecore-test'
    assert read_runtime_pointer(target / 'runtime' / 'current') == moved
    assert select_runtime(target).target == moved
    # Boot compares this with the running runtime; the old name would mark the profile suspect.
    assert load_state(target).record.active_runtime['runtime_target'] == str(moved)
    leases = [json.loads(path.read_bytes()) for path in (models_home() / 'leases').glob('*.json')]
    # The old lease moved with its runtime; none is left naming a path that no longer exists.
    assert [entry['runtime_path'] for entry in leases] == [str(moved.resolve())]


def test_a_refused_rename_is_undone_and_the_home_is_copied_instead(tmp_path, monkeypatch):
    source = _home(tmp_path, monkeypatch)
    before = _folder_identity(source)
    target = tmp_path / 'target-home'
    plan = planning.plan_relocate_home(source, target)
    assert plan.method == 'rename'
    refused_journal = []
    rename = os.rename

    def busy(old, new):
        if Path(old) == source:
            refused_journal.append(home_pointer.recorded_move())
            raise PermissionError(13, 'injected: a file in the home is open')
        return rename(old, new)

    monkeypatch.setattr(os, 'rename', busy)
    result = coordinator.relocate_home(plan)

    assert result.successful, result.detail
    assert 'injected: a file in the home is open' in result.rename_refused
    assert result.plan.method == 'copy'
    assert home_location.daecore_home() == target
    assert 'DAECORE_HOME' not in os.environ
    assert _barrier_cleared()
    # A copy: a new folder at the target, and the old one marked or already removed.
    assert _folder_identity(target) != before
    assert (target / 'operator-note').read_bytes() == b'preserve'
    assert not source.exists() or (source / 'daecore.retired.json').is_file()
    assert _last_record()['method'] == 'copy'
    # The undone rename's record is released by cleanup, not kept.
    journals = [path.name.removeprefix('relocation-') for path in relocation_record_path('0' * 32).parent.iterdir()
                if path.name.startswith('relocation-') and not path.name.startswith('relocation-prune-')]
    assert len(journals) == 2
    undone = next(journal for journal in journals if journal != _last_record()['journal_id'])
    assert read_relocation_record(undone)['phase'] == 'rolled-back'
    _collect()
    assert not relocation_record_path(undone).exists()


def test_a_location_that_cannot_be_recorded_renames_the_folder_back_and_copies(tmp_path, monkeypatch):
    source = _home(tmp_path, monkeypatch)
    before = _folder_identity(source)
    target = tmp_path / 'target-home'
    real_replace = os.replace
    seen = []

    def refuse_first_record(staged, destination, **directories):
        # The rename commits by putting its staged location record in place; the copy writes its own.
        if lands_at(destination, home_location.home_pointer_path(), **directories):
            seen.append((target.exists(), source.exists()))
            if len(seen) == 1:
                raise PermissionError(13, 'injected: the control folder refused the write')
        return real_replace(staged, destination, **directories)

    monkeypatch.setattr(os, 'replace', refuse_first_record)
    result = coordinator.relocate_home(planning.plan_relocate_home(source, target))

    # The record failed right after the rename, with the folder at its new name; it was renamed back.
    assert seen[0] == (True, False)
    assert result.successful, result.detail
    assert 'could not be recorded' in result.rename_refused
    assert result.plan.method == 'copy'
    assert home_location.daecore_home() == target
    assert (target / 'operator-note').read_bytes() == b'preserve'
    assert _folder_identity(target) != before
    assert not source.exists() or (source / 'daecore.retired.json').is_file()
    assert _barrier_cleared()


def _service_running(monkeypatch) -> list[Path]:
    """Make the move find a running service, and list the folders it is started at."""
    from daecore.daemon import fence as fence_module
    from daecore.daemon.maintenance_client import DaemonStopResult

    starts: list[Path] = []
    monkeypatch.setattr(fence_module, 'daemon_service_was_running', lambda: True)
    monkeypatch.setattr(fence_module, 'quiesce_and_stop_daemon',
                        lambda _intent, *, timeout_sec: DaemonStopResult(True, 'stopped'))
    monkeypatch.setattr(fence_module, 'restart_daemon', lambda: starts.append(home_location.daecore_home()) or True)
    monkeypatch.setattr(coordinator, 'restart_daemon', lambda target: starts.append(target) or True)
    return starts


@pytest.mark.parametrize('copy', ['possible', 'refused'])
def test_a_running_service_is_running_again_after_a_refused_rename(tmp_path, monkeypatch, copy):
    """The undo restarts the service it stopped; a copy that goes ahead restarts it at the new folder."""
    from daecore.daemon.relocation import capacity

    source = _home(tmp_path, monkeypatch)
    starts = _service_running(monkeypatch)
    target = tmp_path / 'target-home'
    plan = planning.plan_relocate_home(source, target)
    rename = os.rename
    monkeypatch.setattr(os, 'rename', lambda old, new: (_ for _ in ()).throw(PermissionError(13, 'injected busy'))
                        if Path(old) == source else rename(old, new))
    if copy == 'refused':
        from daecore.disk_capacity import CapacityAssessment, VolumeCapacity

        real_assess = capacity.assess_relocation_capacity

        def no_room_for_a_copy(src, dst, *, renaming=False):
            assessed, payload = real_assess(src, dst, renaming=renaming)
            if renaming:
                return assessed, payload
            return CapacityAssessment((VolumeCapacity(dst.parent, 2 ** 60, 1),)), payload

        monkeypatch.setattr(capacity, 'assess_relocation_capacity', no_room_for_a_copy)

    result = coordinator.relocate_home(plan)

    if copy == 'possible':
        assert result.successful and result.service == SERVICE_RUNNING, result.detail
        assert starts == [source, target]
        assert home_location.daecore_home() == target
    else:
        assert not result.storage_moved and result.rename_refused, result.detail
        assert starts == [source]
        assert home_location.daecore_home() == source
        assert (source / 'operator-note').read_bytes() == b'preserve' and not target.exists()
    assert _barrier_cleared()


def test_a_running_service_is_restarted_at_the_renamed_folder(tmp_path, monkeypatch):
    source = _home(tmp_path, monkeypatch)
    starts = _service_running(monkeypatch)
    target = tmp_path / 'target-home'

    result = coordinator.relocate_home(planning.plan_relocate_home(source, target))

    assert result.successful and result.service == SERVICE_RUNNING, result.detail
    assert result.plan.method == 'rename' and starts == [target]


def test_a_folder_on_another_filesystem_or_holding_this_program_is_copied(tmp_path, monkeypatch):
    source = _home(tmp_path, monkeypatch)
    target = tmp_path / 'elsewhere' / 'daecore'
    assert planning.rename_route(source, target) == planning.RENAME_HERE
    # A program running from the home would look for its own modules at the old name after a rename.
    with monkeypatch.context() as running_inside:
        running_inside.setattr(sys, 'prefix', str(source / 'runtime' / 'daecore-test'))
        assert planning.rename_route(source, target) is None
    real_stat = Path.stat

    def other_device(path, *args, **kwargs):
        info = real_stat(path, *args, **kwargs)
        if path == tmp_path:
            return os.stat_result((info.st_mode, info.st_ino, info.st_dev + 1, *tuple(info)[3:]))
        return info

    with monkeypatch.context() as two_filesystems:
        two_filesystems.setattr(Path, 'stat', other_device)
        assert planning.rename_route(source, target) is None


def test_work_bookkeeping_outside_the_home_survives_a_rename(tmp_path, monkeypatch):
    from daecore.operation_files import collection
    from daecore.operation_files.work_area import WorkArea

    source = _home(tmp_path, monkeypatch)
    target = tmp_path / 'target-home'
    area = WorkArea.for_publication(source, tmp_path / 'export' / 'x', in_destination=True)
    with area.allocate('snapshot', reason='completed export') as group:
        group.payload.write_bytes(b'disposable')

    result = coordinator.relocate_home(planning.plan_relocate_home(source, target))

    assert result.successful and result.plan.method == 'rename', result.detail
    moved = WorkArea(target)
    assert moved.external_areas() == ()
    assert all(item.status not in {'failed', 'deferred'} for item in collection.collect_external(target))
    with moved.allocate('snapshot', reason='work in the new home') as group:
        group.payload.write_bytes(b'new')
    assert group.cleanup.status == 'removed'


def test_a_home_copied_and_then_renamed_remembers_only_the_rename(tmp_path, monkeypatch):
    """A rename carries what the earlier copy left in the home, such as its receipt, and nothing mistakes it."""
    from daecore.daemon.relocation.last_move import last_move_record, old_folder

    first = _home(tmp_path, monkeypatch)
    copied, renamed = tmp_path / 'copied', tmp_path / 'renamed'
    with monkeypatch.context() as copying:
        copying.setattr(planning, 'rename_route', lambda *_a: None)
        assert coordinator.relocate_home(planning.plan_relocate_home(first, copied)).successful
    copy_journal = _last_record()['journal_id']
    assert (copied / 'relocation.json').is_file()

    result = coordinator.relocate_home(planning.plan_relocate_home(copied, renamed))

    assert result.successful and result.plan.method == 'rename', result.detail
    assert home_location.daecore_home() == renamed and not copied.exists()
    assert (renamed / 'operator-note').read_bytes() == b'preserve'
    # The last move is the rename: Doctor looks for entries naming the folder it renamed, and no
    # old folder is reported.
    assert (last_move_record()['method'], Path(last_move_record()['source'])) == ('rename', copied)
    assert old_folder() is None
    # The copy's old folder went when that move finished; no longer the last move, its record goes too.
    assert not first.exists()
    assert relocation_record_path(copy_journal).exists()
    _collect()
    assert not relocation_record_path(copy_journal).exists()


def _real_runtime(source: Path, tmp_path, monkeypatch) -> Path:
    """A runtime uv builds inside the home, with the console commands runtime selection looks for."""
    from daecore.daemon import candidate_checks
    from daecore.daemon.runtime import enroll_runtime, record_runtime_outcome
    from daecore.package_install import create_runtime, install_packages, runtime_executable
    from tests._helpers.wheels import minimal_wheel

    runtime = source / 'runtime' / 'daecore-test'
    create_runtime(runtime, initialize=enroll_runtime)
    wheel = minimal_wheel(tmp_path / 'wheels', 'daecore', '0.0.0', files={
        'daecore/probe.py': 'def main():\n    print("probe")\n',
        'daecore-0.0.0.dist-info/entry_points.txt':
            '[console_scripts]\ndaecore = daecore.probe:main\ndaecore-mcp = daecore.probe:main\n',
    })
    install_packages(str(runtime_executable(runtime, 'python')), (str(wheel),))
    record_runtime_outcome(runtime, verified=True)
    (runtime.parent / 'current').write_text(str(runtime))
    # Full installed package validation has its own drill; these tests start the runtime itself.
    monkeypatch.setattr(candidate_checks, 'validate_runtime_candidate', lambda _root: None)
    return runtime


def test_a_real_runtime_starts_from_the_renamed_home(tmp_path, monkeypatch):
    import subprocess

    from daecore.package_install import runtime_executable
    from daecore.subprocesses import no_window_kwargs

    source = _home(tmp_path, monkeypatch)
    _real_runtime(source, tmp_path, monkeypatch)
    target = tmp_path / 'target-home'

    result = coordinator.relocate_home(planning.plan_relocate_home(source, target))

    assert result.successful and result.plan.method == 'rename', result.detail
    moved = target / 'runtime' / 'daecore-test'
    ran = subprocess.run([str(runtime_executable(moved, 'python')), '-I', '-c',
                          'import sys, daecore.probe; print(sys.prefix)'],
                         capture_output=True, text=True, timeout=60, **no_window_kwargs())
    assert ran.returncode == 0, ran.stderr
    assert Path(ran.stdout.strip()).resolve() == moved.resolve()


def test_a_program_running_from_the_home_makes_the_move_copy(tmp_path, monkeypatch):
    """A rename would move that program's files out from under it, so the home is copied and it keeps working."""
    import subprocess

    from daecore.package_install import runtime_executable
    from daecore.subprocesses import no_window_kwargs

    source = _home(tmp_path, monkeypatch)
    runtime = _real_runtime(source, tmp_path, monkeypatch)
    target = tmp_path / 'target-home'
    child = subprocess.Popen(
        [str(runtime_executable(runtime, 'python')), '-I', '-c',
         'print("ready", flush=True); input(); import daecore.probe; print("still running", flush=True)'],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, **no_window_kwargs(),
    )
    try:
        assert child.stdout.readline().strip() == 'ready'
        result = coordinator.relocate_home(planning.plan_relocate_home(source, target))
        assert result.successful, result.detail
        assert result.plan.method == 'copy' and 'a program is running from' in result.rename_refused
        assert home_location.daecore_home() == target
        output, errors = child.communicate('\n', timeout=30)
        assert child.returncode == 0 and output.strip() == 'still running', errors
    finally:
        if child.poll() is None:
            child.kill()
        child.wait(timeout=10)
