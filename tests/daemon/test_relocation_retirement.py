"""Real completion, process-use and retry boundaries for relocation cleanup."""
import os
import zipfile
from pathlib import Path

import pytest

from daecore import home_pointer
from daecore.daemon.relocation import coordinator, mover, planning
from daecore.daemon.relocation import retirement as relocation_retirement
from daecore.daemon.relocation.copy import read_relocation_record, relocation_work_home
from daecore.operation_files.work_area import WorkArea
from tests._helpers.work_records import held_until_found_busy

# These tests are about the copy; on one drive a move renames the folder unless told otherwise.
pytestmark = pytest.mark.usefixtures('moves_copy')


def _removal_finished(journal) -> bool:
    """Whether the old folder's removal is done; the record itself is kept while its move is the last one."""
    return read_relocation_record(journal)['retirement']['released'] is True


def _unfinished(outcomes):
    """Cleanup results that say something is stuck; the record kept to remember the last move is not one."""
    from daecore.daemon.relocation.last_move import REMEMBERED

    return [item for item in outcomes
            if item.status == 'failed' or (item.status == 'retained' and item.reason != REMEMBERED)]


def _as_cleanup(call):
    from daecore.operations.contract import Initiator
    from daecore.operations.registry import BACKGROUND_ENTRYPOINT_OPERATION_TYPES
    from daecore.operations.runtime import operation_scope

    with operation_scope(BACKGROUND_ENTRYPOINT_OPERATION_TYPES['artifact-prune'], initiator=Initiator.SCHEDULER):
        return call()


def _collect():
    return _as_cleanup(relocation_retirement.collect_relocation_artifacts)


def _purge():
    return _as_cleanup(relocation_retirement.remove_for_purge)


def _source_home(tmp_path, monkeypatch, *, source_name='source'):
    from daecore.relay_support import identity
    from daecore.security.key_material import home_identity

    source = tmp_path / source_name
    source.mkdir()
    (source / 'accepted').write_bytes(b'original accepted data')
    (source / 'disabled').touch()
    home_pointer.record_home(source)
    home_identity(create=True, home=source)
    monkeypatch.setattr(identity, 'tcp_alive', lambda *_a, **_k: False)
    return source


def _move(tmp_path, monkeypatch, *, runtime=False, internal_models=False, source_name='source', notes=0):
    from daecore.daemon import candidate_checks
    from daecore.daemon.runtime import enroll_runtime, record_runtime_outcome
    from daecore.package_install import create_runtime, install_packages, runtime_executable

    source = _source_home(tmp_path, monkeypatch, source_name=source_name)
    if notes:
        (source / 'notes').mkdir()
        for index in range(notes):
            (source / 'notes' / f'{index}').write_bytes(b'n')
    target = tmp_path / 'target'
    if internal_models:
        monkeypatch.delenv('DAECORE_MODELS_HOME', raising=False)
    if runtime:
        root = source / 'runtime/daecore-test'
        create_runtime(root, initialize=enroll_runtime)
        wheel = tmp_path / 'daecore-0.0.0-py3-none-any.whl'
        files = {
            'daecore/__init__.py': '',
            'daecore/probe.py': 'def main():\n print("lifetime fixture")\n',
            'daecore-0.0.0.dist-info/METADATA': 'Metadata-Version: 2.1\nName: daecore\nVersion: 0.0.0\n',
            'daecore-0.0.0.dist-info/WHEEL': 'Wheel-Version: 1.0\nRoot-Is-Purelib: true\nTag: py3-none-any\n',
            'daecore-0.0.0.dist-info/entry_points.txt': '[console_scripts]\ndaecore = daecore.probe:main\ndaecore-mcp = daecore.probe:main\n',
        }
        files['daecore-0.0.0.dist-info/RECORD'] = ''.join(f'{name},,\n' for name in [*files, 'daecore-0.0.0.dist-info/RECORD'])
        with zipfile.ZipFile(wheel, 'w') as archive:
            for name, text in files.items():
                archive.writestr(name, text)
        install_packages(str(runtime_executable(root, 'python')), (str(wheel),))
        record_runtime_outcome(root, verified=True)
        from daecore.inference.model.cache import record_runtime_lease

        record_runtime_lease((), runtime_path=root)
        (root.parent / 'current').write_text(str(root))
        # This fixture exercises process lifetime with a real small interpreter.
        # Full installed package validation has its separate installed drill.
        monkeypatch.setattr(candidate_checks, 'validate_runtime_candidate', lambda _root: None)
    rename = Path.rename

    def busy(path, destination):
        # Removal takes the old folder's entries out one by one; holding them keeps the folder.
        if source in path.parents:
            raise PermissionError('injected busy original copy')
        return rename(path, destination)

    with monkeypatch.context() as held:
        held.setattr(Path, 'rename', busy)
        result = coordinator.relocate_home(planning.plan_relocate_home(source, target))
    assert result.successful and source.exists(), result.detail
    records = [path for path in WorkArea(relocation_work_home()).root.iterdir()
               if path.name.startswith('relocation-') and not path.name.startswith('relocation-prune-')]
    assert len(records) == 1
    return source, target, records[0].name.removeprefix('relocation-')


def test_completion_cleanup_preserves_later_accepted_data(tmp_path, monkeypatch):
    source, target, journal = _move(tmp_path, monkeypatch)
    (target / 'accepted').write_bytes(b'later accepted data')
    outcomes = _collect()
    assert not source.exists(), outcomes
    assert (target / 'accepted').read_bytes() == b'later accepted data'
    assert any(item.status == 'removed' for item in outcomes)
    assert _removal_finished(journal)
    assert not _unfinished(_collect())


def _listing(root):
    return sorted(path.relative_to(root).as_posix() for path in root.rglob('*'))


def _alias(path, target):
    if os.name == 'nt':
        import _winapi
        _winapi.CreateJunction(str(target), str(path))
    else:
        path.symlink_to(target, target_is_directory=True)


def test_a_complete_move_leaves_nothing_at_the_old_place_and_never_hashes_it(tmp_path, monkeypatch):
    """Nothing held the old folder, so the move's own completion removes it; and removal goes by the
    list of what the move carried, so no file in the old folder is opened to be compared."""
    from daecore.operations import tree_snapshot

    source = _source_home(tmp_path, monkeypatch)
    (source / 'memory').mkdir()
    (source / 'memory' / 'records.jsonl').write_bytes(b'{}\n')
    (source / 'relocation.json').write_bytes(b'the receipt an earlier move left here')
    target = tmp_path / 'target'
    hashed, real_hash = [], tree_snapshot.sha256_file

    def hash_file(path):
        if Path(path).is_relative_to(source):
            hashed.append(Path(path).relative_to(source).as_posix())
        return real_hash(path)

    monkeypatch.setattr(tree_snapshot, 'sha256_file', hash_file)

    result = coordinator.relocate_home(planning.plan_relocate_home(source, target))

    assert result.successful and not source.exists(), result.detail
    assert hashed == []
    assert (target / 'memory' / 'records.jsonl').read_bytes() == b'{}\n'


def test_a_file_that_appeared_after_the_move_is_left_and_everything_carried_is_removed(tmp_path, monkeypatch):
    """Removal deletes only what the new folder already has. A changed copy of a carried file is still
    Daecore's and goes; a file nobody carried stays where it is, in a folder that stays set aside."""
    from daecore.storage.database import probe_path_safety

    source, target, journal = _move(tmp_path, monkeypatch)
    (source / 'accepted').write_bytes(b'changed in the old folder after the move')
    (source / 'daemon_events.jsonl.1').write_bytes(b'a log roll written during the move')
    (source / 'unique').write_bytes(b'preserve this')
    (source / 'later').mkdir()
    (source / 'later' / 'deep').write_bytes(b'and this')

    outcomes = _collect()

    assert _listing(source) == ['daecore.retired.json', 'later', 'later/deep', 'unique'], outcomes
    assert (source / 'unique').read_bytes() == b'preserve this'
    assert (source / 'later' / 'deep').read_bytes() == b'and this'
    assert probe_path_safety(source).rule == 'retired-marker'
    assert (target / 'accepted').read_bytes() == b'original accepted data'
    assert not _unfinished(outcomes), outcomes
    # Removal is finished: later passes neither retry it nor touch what was left.
    _collect()
    assert _listing(source) == ['daecore.retired.json', 'later', 'later/deep', 'unique']


def test_the_last_move_is_remembered_until_the_next_one(tmp_path, monkeypatch):
    """Its record outlives the old folder, so the folder can still be named; the next move takes its place."""
    from daecore.daemon.relocation.copy import relocation_record_path
    from daecore.daemon.relocation.last_move import REMEMBERED, last_move_record, old_folder

    source, middle, first = _move(tmp_path, monkeypatch)
    _collect()
    assert not source.exists() and _removal_finished(first)
    assert last_move_record()['source'] == str(source)
    with WorkArea(relocation_work_home()).open(relocation_record_path(first), timeout=0) as group:
        assert group.reason == REMEMBERED
    assert old_folder().visible is False
    assert not _unfinished(_collect())

    final = tmp_path / 'final'
    result = coordinator.relocate_home(planning.plan_relocate_home(middle, final))
    assert result.successful and not middle.exists(), result.detail
    _collect()

    assert read_relocation_record(first) is None
    assert last_move_record()['source'] == str(middle)
    assert not middle.exists() and (final / 'accepted').read_bytes() == b'original accepted data'


def test_setup_recording_the_location_again_ends_the_memory_of_the_move(tmp_path, monkeypatch):
    from daecore.daemon.relocation.last_move import last_move_record, old_folder

    _source, target, journal = _move(tmp_path, monkeypatch)
    _collect()
    assert last_move_record() is not None

    home_pointer.record_home(target)
    _collect()

    assert last_move_record() is None and old_folder() is None
    assert read_relocation_record(journal) is None


def test_the_old_folder_is_reported_while_it_is_being_removed_and_while_it_holds_other_files(
    tmp_path, monkeypatch,
):
    import shutil

    from daecore.daemon.relocation import last_move
    from daecore.daemon.relocation.copy import relocation_record_path

    source, target, journal = _move(tmp_path, monkeypatch)

    waiting = last_move.old_folder()
    assert (waiting.path, waiting.moved_to, waiting.removed, waiting.visible) == (source, target, False, True)
    assert waiting.waiting == 'injected busy original copy'
    assert waiting.payload_bytes >= len(b'original accepted data') and waiting.left == ()
    with held_until_found_busy(monkeypatch, WorkArea(relocation_work_home()), relocation_record_path(journal)) as busy:
        assert last_move.old_folder() == waiting
    assert busy, 'cleanup held the record, as it does while the service starts'

    for index in range(3):
        (source / f'mine-{index}').write_bytes(b'not part of Daecore')
    _collect()
    left = last_move.old_folder()
    assert (left.removed, left.waiting, left.left, left.more, left.visible) == (
        True, None, ('mine-0', 'mine-1', 'mine-2'), False, True)

    # The listing is bounded: a folder someone filled is not read to its end.
    for index in range(3, 12):
        (source / f'mine-{index}').write_bytes(b'not part of Daecore')
    crowded = last_move.old_folder()
    assert len(crowded.left) == last_move.LEFT_NAMES_SHOWN and crowded.more is True

    # A drive that is not reachable now reads as nothing to report, never as an error.
    with monkeypatch.context() as unplugged:
        unplugged.setattr(last_move.os, 'scandir', lambda _path: (_ for _ in ()).throw(OSError('device not ready')))
        assert last_move.old_folder().visible is False

    shutil.rmtree(source)
    assert last_move.old_folder().visible is False


def test_a_purge_removes_the_old_folder_in_one_go_and_forgets_the_move(tmp_path, monkeypatch):
    """Nothing runs after a purge, so it repeats passes until the folder is gone, then drops the record."""
    import time

    from daecore.daemon.relocation.last_move import last_move_record, old_folder

    source, target, journal = _move(tmp_path, monkeypatch, notes=12)
    assert relocation_retirement.left_by_moves() == (
        relocation_retirement.LeftFolder(source, 'injected busy original copy', True),)
    unlink, collect, passes = Path.unlink, relocation_retirement.collect_relocation_artifacts, []

    def slow(path, *args, **kwargs):
        if path.parent.name == 'notes':
            time.sleep(0.25)  # One pass deletes for two seconds at most, as the service's passes do.
        return unlink(path, *args, **kwargs)

    def counted(**kwargs):
        passes.append(kwargs)
        return collect(**kwargs)

    with monkeypatch.context() as slowed:
        slowed.setattr(Path, 'unlink', slow)
        slowed.setattr(relocation_retirement, 'collect_relocation_artifacts', counted)
        assert _purge() == ()

    assert len(passes) >= 3, 'deleting the folder took more than one pass'
    assert not source.exists() and read_relocation_record(journal) is None
    assert last_move_record() is None and old_folder() is None
    assert len(list((target / 'notes').iterdir())) == 12


def test_a_purge_names_what_a_file_in_use_kept_and_finishes_when_retried(tmp_path, monkeypatch):
    source, _target, journal = _move(tmp_path, monkeypatch)
    rename = Path.rename

    def in_use(path, destination):
        if path == source / 'disabled':
            raise PermissionError('injected: the file is open in another program')
        return rename(path, destination)

    with monkeypatch.context() as held:
        held.setattr(Path, 'rename', in_use)
        left = _purge()

    # What sorts before the busy file was already taken out, into the removal's own folder beside the old one.
    job = Path(read_relocation_record(journal)['retirement']['job'])
    assert {(folder.path, folder.moved_from) for folder in left} == {(source, True), (job, True)}
    assert all('open in another program' in folder.reason for folder in left)
    assert read_relocation_record(journal) is not None, 'a retry still needs the list of what the move carried'

    assert _purge() == ()
    assert not source.exists() and not job.exists() and read_relocation_record(journal) is None


def test_a_move_through_the_command_reports_all_four_parts(tmp_path, monkeypatch, capsys):
    """Run as a person runs it, so each part is read under the move's own operation, not a test's."""
    import json
    import sys

    from daecore.cli.entry import main

    source = _source_home(tmp_path, monkeypatch)
    (source / 'disabled').unlink()
    target = tmp_path / 'target'
    monkeypatch.setattr(sys, 'argv', ['daecore', 'relocate', str(target), '--yes', '--json'])

    with pytest.raises(SystemExit) as stopped:
        main()

    payload = json.loads(capsys.readouterr().out)
    assert stopped.value.code == 0, payload
    # The service was not running, so an agent app starts it at the new folder when it needs it.
    assert (payload['storage'], payload['service'], payload['connections'], payload['connections_error']) == (
        'moved', 'on_demand', [], None)
    assert (payload['old_copy']['path'], payload['old_copy']['removed']) == (str(source), True)
    assert not source.exists() and (target / 'accepted').read_bytes() == b'original accepted data'


def test_a_disabled_daecore_is_not_moved(tmp_path, monkeypatch, capsys):
    """The kill switch lets through only what shows or lifts it; enabling first is the way to move."""
    import sys

    from daecore import exit_codes
    from daecore.cli.entry import main

    source = _source_home(tmp_path, monkeypatch)
    target = tmp_path / 'target'
    monkeypatch.setattr(sys, 'argv', ['daecore', 'relocate', str(target), '--yes'])

    with pytest.raises(SystemExit) as stopped:
        main()

    assert stopped.value.code == exit_codes.DISABLED
    assert 'daecore enable' in capsys.readouterr().err
    assert (source / 'accepted').read_bytes() == b'original accepted data' and not target.exists()


def test_a_real_purge_removes_the_folder_the_move_left_and_its_record(tmp_path, monkeypatch, capsys):
    """Through the uninstall command, so the removal runs with the authority and at the point a purge gives it."""
    import argparse

    from daecore.cli.commands import uninstall as uninstall_command
    from daecore.daemon import activation
    from daecore.security import key_material

    source, target, journal = _move(tmp_path, monkeypatch)
    assert source.exists(), 'the old folder is still being removed when the purge starts'
    monkeypatch.setattr(activation, 'request_daemon_stop', lambda: True)
    monkeypatch.setattr(key_material, 'credential_backend_available', lambda: True)
    # The key store is the operating system's; this test is about the folder the move left.
    monkeypatch.setattr(key_material, 'plan_key_deletion', lambda **_kwargs: key_material.KeyDeletionPlan(None, ()))
    monkeypatch.setattr(key_material, 'execute_key_deletion',
                        lambda _plan: key_material.KeyDeletionOutcome((), complete=True))
    monkeypatch.setattr(key_material, 'revalidate_key_deletion_plan', lambda _plan, **_kwargs: None)

    code = uninstall_command.cmd_uninstall(argparse.Namespace(
        project_root=str(tmp_path), dry_run=False, purge=True, yes=True, confirm_purge='PURGE'))

    said = capsys.readouterr()
    assert code == 0, said.out + said.err
    assert not source.exists() and not target.exists()
    assert read_relocation_record(journal) is None


def test_removal_stopped_by_a_file_in_use_goes_on_from_there_on_the_next_pass(tmp_path, monkeypatch):
    source, target, _journal = _move(tmp_path, monkeypatch)
    (target / 'accepted').write_bytes(b'accepted after the move')
    rename = Path.rename

    def in_use(path, destination):
        if path == source / 'disabled':
            raise PermissionError('injected: the file is open in another program')
        return rename(path, destination)

    with monkeypatch.context() as held:
        held.setattr(Path, 'rename', in_use)
        outcomes = _collect()
    # The pass stops at the file it could not take: what sorts before it is gone, the rest waits.
    partial = _listing(source)
    assert 'accepted' not in partial and {'daecore.retired.json', 'disabled'} <= set(partial), outcomes
    assert any('open in another program' in item.reason for item in outcomes)

    outcomes = _collect()

    assert not source.exists(), outcomes
    assert (target / 'accepted').read_bytes() == b'accepted after the move'


def test_a_carried_name_that_is_there_again_after_it_was_taken_is_left(tmp_path, monkeypatch):
    """Its original is already out of the folder, so what holds the name now appeared after the move."""
    source, _target, _journal = _move(tmp_path, monkeypatch)
    rename = Path.rename

    def in_use(path, destination):
        if path == source / 'disabled':
            raise PermissionError('injected: the file is open in another program')
        return rename(path, destination)

    with monkeypatch.context() as held:
        held.setattr(Path, 'rename', in_use)
        _collect()
    (source / 'accepted').write_bytes(b'written here by someone else, after the original was taken')

    outcomes = _collect()

    assert _listing(source) == ['accepted', 'daecore.retired.json'], outcomes
    assert (source / 'accepted').read_bytes() == b'written here by someone else, after the original was taken'


@pytest.mark.parametrize('replaced', ['file', 'folder'])
def test_removal_takes_a_link_itself_and_never_what_it_points_at(tmp_path, monkeypatch, replaced):
    """A carried path that is now a link to somewhere outside is removed as a link."""
    source = _source_home(tmp_path, monkeypatch)
    (source / 'memory').mkdir()
    (source / 'memory' / 'records.jsonl').write_bytes(b'{}\n')
    outside = tmp_path / 'outside'
    outside.mkdir()
    (outside / 'precious').write_bytes(b'not part of Daecore')
    target = tmp_path / 'target'
    rename = Path.rename

    def busy(path, destination):
        if source in path.parents and not swapped:
            raise PermissionError('injected busy original copy')
        return rename(path, destination)

    swapped = False
    monkeypatch.setattr(Path, 'rename', busy)
    result = coordinator.relocate_home(planning.plan_relocate_home(source, target))
    assert result.successful and source.exists(), result.detail
    if replaced == 'folder':
        (source / 'memory' / 'records.jsonl').unlink()
        (source / 'memory').rmdir()
        _alias(source / 'memory', outside)
    else:
        (source / 'accepted').unlink()
        try:
            (source / 'accepted').symlink_to(outside / 'precious')
        except OSError:
            pytest.skip('this account cannot create a file symlink')
    swapped = True

    outcomes = _collect()

    assert not source.exists(), outcomes
    assert (outside / 'precious').read_bytes() == b'not part of Daecore'
    assert _listing(outside) == ['precious']


def test_unrenderable_copy_metadata_keeps_its_verified_measurement_root(tmp_path, monkeypatch):
    from daecore.artifact_observation import ObservationBudget
    from daecore.daemon.relocation.copy import relocation_record_path

    source, target, journal = _move(tmp_path, monkeypatch)
    area = WorkArea(relocation_work_home())
    with area.open(relocation_record_path(journal), timeout=0) as group:
        group.retain('retained', reason='r' * 4097, reference=group.reference)
    budget = ObservationBudget(seconds=10)
    observations, roots = relocation_retirement.observe_relocation_artifacts(budget)
    assert any(root == source for _, root in roots)
    assert not any(item.owner == 'relocation' for item in observations)
    assert source.is_dir() and (target / 'accepted').read_bytes() == b'original accepted data'


@pytest.mark.parametrize('internal_models', [False, True], ids=['external-models', 'internal-models'])
def test_runtime_pin_blocks_then_releases_original_copy(tmp_path, monkeypatch, internal_models):
    from daecore import runtime_use
    from daecore.paths import models_home

    source, target, _journal = _move(tmp_path, monkeypatch, runtime=True, internal_models=internal_models)
    with runtime_use.RuntimeUsePin(source / 'runtime/daecore-test'):
        _collect()
        assert source.exists()
    outcomes = _collect()
    assert not source.exists(), outcomes
    assert (target / 'runtime/daecore-test/pyvenv.cfg').exists()
    leases = list((models_home() / 'leases').glob('*.json'))
    assert len(leases) == 1
    import json

    assert json.loads(leases[0].read_bytes())['runtime_path'] == str((target / 'runtime/daecore-test').resolve())


def test_detachment_retry_preserves_a_new_source_path_occupant(tmp_path, monkeypatch):
    from daecore.testing import crashpoints

    source, target, _journal = _move(tmp_path, monkeypatch, runtime=True)

    def fail(name):
        if name == 'relocation-copy-detached':
            raise RuntimeError('injected interruption after detachment')

    with monkeypatch.context() as fault:
        fault.setattr(crashpoints, 'crashpoint', fail)
        _collect()
    assert not source.exists()
    source.mkdir()
    (source / 'new-owner').write_bytes(b'keep the successor')
    outcomes = _collect()
    assert (source / 'new-owner').read_bytes() == b'keep the successor', outcomes
    assert (target / 'accepted').read_bytes() == b'original accepted data'
    assert not _unfinished(outcomes), outcomes


def test_missing_completion_proof_keeps_original_copy(tmp_path, monkeypatch):
    source, _target, _journal = _move(tmp_path, monkeypatch)
    area = WorkArea(relocation_work_home())
    proof, = area.root.glob('maintenance-release-*')
    with area.open(proof) as group:
        group.release(reason='test removes exact completion proof')
    _collect()
    assert source.exists()


@pytest.mark.parametrize('internal_models', [False, True])
def test_detached_retry_keeps_recorded_model_custody(tmp_path, monkeypatch, internal_models):
    import json

    from daecore.paths import models_home
    from daecore.testing import crashpoints

    source, target, journal = _move(tmp_path, monkeypatch, runtime=True, internal_models=internal_models)
    cache = models_home()
    lease, = [path for path in (cache / 'leases').glob('*.json')
              if json.loads(path.read_bytes())['runtime_path'] == str(source / 'runtime/daecore-test')]

    def interrupted(name):
        if name == 'relocation-copy-detached':
            raise RuntimeError('injected interruption before model custody release')

    with monkeypatch.context() as fault:
        fault.setattr(crashpoints, 'crashpoint', interrupted)
        _collect()
    assert not source.exists() and lease.exists()
    job = Path(read_relocation_record(journal)['retirement']['job'])
    with monkeypatch.context() as changed:
        changed.setenv('DAECORE_MODELS_HOME', str(tmp_path / 'new-cache'))
        outcomes = _collect()
    assert job.exists() and lease.exists() and not _removal_finished(journal)
    assert any('recorded model cache' in item.reason for item in outcomes), outcomes
    outcomes = _collect()
    assert not job.exists() and not lease.exists() and _removal_finished(journal), outcomes
    assert (target / 'accepted').read_bytes() == b'original accepted data'


@pytest.mark.parametrize('boundary', ['model-lease', 'physical-removal'])
def test_detached_cleanup_retries_without_losing_its_dependencies(tmp_path, monkeypatch, boundary):
    from daecore.inference.model import cache

    source, target, journal = _move(tmp_path, monkeypatch, runtime=True)
    with monkeypatch.context() as fault:
        if boundary == 'model-lease':
            def blocked(*_args, **_kwargs):
                raise OSError('injected model lease release failure')
            fault.setattr(cache, 'release_retired_runtime_lease', blocked)
        else:
            unlink = Path.unlink

            def blocked(path, *args, **kwargs):
                if path.name == 'accepted' and 'relocation-prune-' in str(path):
                    raise PermissionError('injected physical removal failure')
                return unlink(path, *args, **kwargs)
            fault.setattr(Path, 'unlink', blocked)
        outcomes = _collect()
    record = read_relocation_record(journal)
    assert record is not None and record['retirement']['released'] is False, outcomes
    assert Path(record['retirement']['job']).exists()
    assert not source.exists()
    assert (target / 'accepted').read_bytes() == b'original accepted data'
    outcomes = _collect()
    assert _removal_finished(journal), outcomes
    assert (target / 'accepted').read_bytes() == b'original accepted data'


def test_changed_retirement_marker_preserves_original_copy(tmp_path, monkeypatch):
    source, _target, _journal = _move(tmp_path, monkeypatch)
    (source / 'daecore.retired.json').write_bytes(b'{broken')
    outcomes = _collect()
    assert source.exists() and (source / 'accepted').read_bytes() == b'original accepted data'
    assert any(item.status == 'retained' for item in outcomes)


def test_a_second_move_does_not_strand_the_first_copy(tmp_path, monkeypatch):
    source, middle, _journal = _move(tmp_path, monkeypatch)
    final = tmp_path / 'final'
    rename = Path.rename

    def busy(path, destination):
        if middle in path.parents:
            raise PermissionError('second copy is temporarily busy')
        return rename(path, destination)

    with monkeypatch.context() as fault:
        fault.setattr(Path, 'rename', busy)
        result = coordinator.relocate_home(planning.plan_relocate_home(middle, final))
    assert result.successful
    (final / 'accepted').write_bytes(b'accepted after both moves')
    outcomes = _collect()
    assert not source.exists() and not middle.exists(), outcomes
    assert (final / 'accepted').read_bytes() == b'accepted after both moves'


def test_another_installation_cannot_release_this_copy(tmp_path, monkeypatch):
    from daecore.security.key_material import home_identity

    source, _target, _journal = _move(tmp_path, monkeypatch)
    unrelated = tmp_path / 'another-installation'
    unrelated.mkdir()
    home_identity(create=True, home=unrelated)
    monkeypatch.setenv('DAECORE_HOME', str(unrelated))
    outcomes = _collect()
    assert source.exists()
    assert any('active installation does not own' in item.reason for item in outcomes)


def test_existing_short_scheduler_pass_retries_completed_relocation(tmp_path, monkeypatch):
    import threading
    from types import SimpleNamespace

    from daecore.config import UpdatesConfig
    from daecore.daemon_process.services import start_scheduler

    source, target, _journal = _move(tmp_path, monkeypatch)
    (target / 'disabled').unlink()
    monkeypatch.delenv('DAECORE_ARTIFACT_PRUNE_DISABLED', raising=False)

    class OneDueTask:
        def __init__(self, _path):
            self.tasks = {}
            self.ran = False

        def register(self, name, interval, callback, **_kwargs):
            self.tasks[name] = interval, callback

        def has_overdue(self):
            return not self.ran

        def replay_overdue(self):
            self.ran = True
            interval, callback = self.tasks['released_work_prune']
            assert interval == 300.0
            callback()
            return ['released_work_prune']

    monkeypatch.setattr('daecore.daemon.scheduler.Scheduler', OneDueTask)
    stop = threading.Event()
    stop.set()
    start_scheduler(config=SimpleNamespace(updates=UpdatesConfig(check=False)), stop_event=stop)
    assert not source.exists()
    assert (target / 'accepted').read_bytes() == b'original accepted data'


def test_retirement_rejects_changed_directory_identity(tmp_path, monkeypatch):
    source, _target, _journal = _move(tmp_path, monkeypatch)
    saved = source.with_name('operator-preserved')
    assert source.resolve().is_relative_to(tmp_path.resolve())
    assert saved.resolve().is_relative_to(tmp_path.resolve())
    source.rename(saved)
    source.mkdir()
    (source / 'unique').write_bytes(b'new owner')
    outcomes = _collect()
    assert (source / 'unique').read_bytes() == b'new owner'
    assert saved.exists() and any('replaced' in item.reason for item in outcomes)


def test_external_measurement_uses_only_recorded_locations(tmp_path, monkeypatch):
    from daecore.artifact_observation import ObservationBudget

    source, _target, _journal = _move(tmp_path, monkeypatch)
    sibling = source.with_name('source.backup-unowned')
    sibling.mkdir()
    (sibling / 'unique').write_bytes(b'unowned')
    observations, roots = relocation_retirement.observe_relocation_artifacts(ObservationBudget(seconds=10))
    assert source in [root for _, root in roots]
    assert sibling not in [root for _, root in roots]
    assert all(item.path != str(sibling) for item in observations)


def test_external_observation_is_bounded_and_does_not_change_evidence(tmp_path, monkeypatch):
    from daecore.artifact_observation import ObservationBudget
    from daecore.daemon.relocation.copy import relocation_record_path

    source, _target, journal = _move(tmp_path, monkeypatch)
    payload = relocation_record_path(journal) / 'payload'
    # A record larger than an observation may read, whatever it holds.
    with payload.open('r+b') as stream:
        stream.truncate(1024 * 1024 + 1)
    original = payload.read_bytes()
    budget = ObservationBudget(seconds=10)
    observations, roots = relocation_retirement.observe_relocation_artifacts(budget)
    assert budget.issues
    assert not any(item.owner == 'relocation' for item in observations)
    assert source not in [root for _, root in roots]
    assert payload.read_bytes() == original and source.exists()


def test_interrupted_staging_is_included_in_external_footprint(tmp_path, monkeypatch):
    from daecore.artifact_observation import ObservationBudget
    from daecore.daemon.relocation import state as relocation_state

    source, target = tmp_path / 'source', tmp_path / 'target'
    source.mkdir()
    (source / 'accepted').write_bytes(b'preserve')
    home_pointer.record_home(source)

    def interrupted(_source, staging, **_kwargs):
        (staging / 'partial').write_bytes(b'partial copy')
        raise OSError('injected interrupted copy')

    monkeypatch.setattr(relocation_state, 'copy_relocation_payload', interrupted)
    with pytest.raises(OSError, match='interrupted copy'):
        mover.move_home_payload(planning.plan_relocate_home(source, target))
    observations, roots = relocation_retirement.observe_relocation_artifacts(ObservationBudget(seconds=10))
    staging = relocation_state.relocation_staging_path(target)
    assert {str(source), str(staging)} <= {item.path for item in observations if item.owner == 'relocation'}
    assert {source, staging} <= {path for _, path in roots}
    assert (staging / 'partial').read_bytes() == b'partial copy'


def test_live_local_update_reference_keeps_the_copy(tmp_path, monkeypatch):
    import json

    from daecore.daemon.update.state import UpdateState, update_state_payload

    source, target, _journal = _move(tmp_path, monkeypatch)
    state = UpdateState('local', '0.2.0', str(tmp_path / 'external-runtime'),
                        source_path=str(source), source_hash='a' * 64)
    path = target / 'update-state.json'
    path.write_text(json.dumps(update_state_payload(state)), encoding='utf-8')
    outcomes = _collect()
    assert source.exists() and any('local update source' in item.reason for item in outcomes)
    path.unlink()
    outcomes = _collect()
    assert not source.exists(), outcomes


@pytest.mark.parametrize('available', [0, None])
def test_low_or_unknown_space_refuses_before_cutover(tmp_path, monkeypatch, available):
    from daecore import disk_capacity

    source, target = tmp_path / 'source', tmp_path / 'target'
    source.mkdir()
    (source / 'accepted').write_bytes(b'original')
    home_pointer.record_home(source)

    def free(_path):
        if available is None:
            raise OSError('injected unavailable volume')
        return available

    monkeypatch.setattr(disk_capacity, 'free_bytes', free)
    plan = planning.plan_relocate_home(source, target)
    assert not plan.allowed and ('capacity is unknown' in plan.reason or 'the move needs' in plan.reason)
    assert (source / 'accepted').read_bytes() == b'original'
    assert not target.exists() and not (source / 'daecore.retired.json').exists()


@pytest.mark.parametrize('mode', ['dry-run', 'freed', 'still-short'])
def test_relocation_capacity_cleanup_runs_only_on_approved_apply(tmp_path, monkeypatch, capsys, mode):
    import argparse
    import json

    from daecore import disk_capacity, exit_codes
    from daecore.cli.commands.relocate import cmd_relocate_home
    from daecore.daemon.maintenance.status import read_maintenance_status

    source = _source_home(tmp_path, monkeypatch)
    target = tmp_path / 'target'
    errors = source / 'update-errors'
    errors.mkdir()
    logs = [errors / f'failure-{number:020d}.log' for number in range(7)]
    for log in logs:
        log.write_bytes(b'completed failure diagnostics')
    monkeypatch.setattr(disk_capacity, 'free_bytes',
                        lambda _path: (1 << 40) if mode == 'freed' and not logs[0].exists() else 0)
    code = cmd_relocate_home(argparse.Namespace(path=str(target), to=None, dry_run=mode == 'dry-run', json=True,
                                                     yes=True))
    result = json.loads(capsys.readouterr().out)
    assert result['plan']['capacity']['sufficient'] is (mode == 'freed')
    if mode == 'freed':
        assert code == exit_codes.OK and result['ok']
        assert (target / 'accepted').read_bytes() == b'original accepted data'
        assert not source.exists()
    else:
        assert code == exit_codes.FAILED and not result['ok']
        assert (source / 'accepted').read_bytes() == b'original accepted data'
        assert not target.exists() and not (source / 'daecore.retired.json').exists()
        assert logs[0].exists() is (mode == 'dry-run')
        assert not read_maintenance_status().active


def test_shared_volume_capacity_aggregates_exact_additional_demand(tmp_path, monkeypatch):
    from daecore import disk_capacity
    from daecore.daemon.relocation.capacity import assess_relocation_capacity
    from daecore.daemon.relocation.state import (
        RELOCATION_METADATA_MAX_BYTES,
    )

    source, target = tmp_path / 'source', tmp_path / 'target'
    source.mkdir()
    (source / 'data').write_bytes(b'x' * 51)
    required = 2 * 1024 * 1024 + 4096 + 51 + 4 * RELOCATION_METADATA_MAX_BYTES + 65536
    calls = []
    monkeypatch.setattr(disk_capacity, 'free_bytes', lambda path: calls.append(path) or required)
    assert assess_relocation_capacity(source, target)[0].sufficient is True
    assert len(calls) == 1
    monkeypatch.setattr(disk_capacity, 'free_bytes', lambda _path: required - 1)
    assert assess_relocation_capacity(source, target)[0].sufficient is False


@pytest.mark.parametrize('short_volume', ['source', 'control'])
def test_separate_metadata_volumes_must_fit_too(tmp_path, monkeypatch, short_volume):
    import os

    from daecore import disk_capacity
    from daecore.daemon.relocation.capacity import assess_relocation_capacity

    source, target = tmp_path / 'source-volume/source', tmp_path / 'target'
    source.mkdir(parents=True)
    (source / 'data').write_bytes(b'copy')
    control = relocation_work_home()
    assert control.resolve().is_relative_to(tmp_path.parent.resolve())
    control.mkdir(parents=True)
    selected = source.parent if short_volume == 'source' else control
    original = Path.stat

    def different_volume(path, *args, **kwargs):
        observed = original(path, *args, **kwargs)
        if path == selected:
            fields = list(observed)
            fields[2] += 1
            return os.stat_result(fields)
        return observed

    monkeypatch.setattr(Path, 'stat', different_volume)
    monkeypatch.setattr(disk_capacity, 'free_bytes', lambda path: 0 if path == selected else 1024**4)
    capacity, _payload = assess_relocation_capacity(source, target)
    assert capacity.sufficient is False and capacity.shortfall.path == selected
    assert not target.exists()


@pytest.mark.parametrize('kind', ['absolute-internal', 'relative-external', 'relative-internal', 'absolute-external',
                                 'relative-reentry'])
def test_copy_preflight_discloses_location_dependent_links(tmp_path, monkeypatch, kind):
    source, target = tmp_path / 'source', tmp_path / 'new-parent/target'
    source.mkdir()
    (source / 'data').write_bytes(b'accepted')
    (tmp_path / 'external').write_bytes(b'external data')
    link = {'absolute-internal': source / 'data', 'relative-external': Path('../external'),
            'relative-internal': Path('data'), 'absolute-external': tmp_path / 'external',
            'relative-reentry': Path('../source/data')}[kind]
    try:
        (source / 'link').symlink_to(link)
    except (OSError, NotImplementedError) as exc:
        pytest.skip(f'this host cannot create the required symbolic link: {exc}')
    home_pointer.record_home(source)
    plan = planning.plan_relocate_home(source, target)
    assert plan.allowed is (kind in {'relative-internal', 'absolute-external'}), plan.reason
    if not plan.allowed:
        assert 'link depends on the original home location' in plan.reason
    assert not target.exists() and (source / 'data').read_bytes() == b'accepted'


@pytest.mark.parametrize('relative,link,allowed', [
    ('link', 'data', True), ('sub/link', '../data', True),
    ('link', '../source/data', False), ('sub/link', '../../source/data', False),
    ('link', '../external', True),
])
def test_link_mapping_requires_the_same_referent_after_relocation(tmp_path, relative, link, allowed):
    from daecore.daemon.relocation.capacity import link_survives_relocation

    source, target = tmp_path / 'source', tmp_path / 'target'
    assert link_survives_relocation(source / relative, Path(link), source=source, target=target) is allowed


@pytest.mark.skipif(os.name != 'nt', reason='extended-length paths are a Windows spelling')
@pytest.mark.parametrize('inside,allowed', [(True, False), (False, True)])
def test_an_extended_length_link_is_judged_by_its_plain_location(tmp_path, inside, allowed):
    from daecore.daemon.relocation.capacity import link_survives_relocation

    source, target = tmp_path / 'source', tmp_path / 'target'
    referent = source / 'data' if inside else tmp_path / 'external'
    link = Path('\\\\?\\' + str(referent))
    assert link_survives_relocation(source / 'link', link, source=source, target=target) is allowed
