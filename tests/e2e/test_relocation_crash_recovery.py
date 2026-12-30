"""A home move killed at any point is undone before its new location is recorded, and finished after."""
from __future__ import annotations

import textwrap

import pytest

from tests.e2e._drill_harness import assert_crashed, result, run_driver

_DRIVER = textwrap.dedent('''
    import json
    import os
    import sys
    from pathlib import Path

    from daecore import home_pointer
    from daecore.daemon.relocation import coordinator, mover, planning
    from daecore.daemon.automatic_recovery import attempt_automatic_maintenance_recovery
    from daecore.daemon.fence import OfflineMaintenanceFence
    from daecore.daemon.maintenance.manifest import read_maintenance_manifest
    from daecore.relay_support import home_location, identity
    from daecore.security.key_material import _bootstrap as key_bootstrap
    from tests._helpers.renames import lands_at

    source = Path(sys.argv[1])
    target = source.parent / 'target'
    action = sys.argv[2]
    # A move starts from the recorded location, and every later process finds the home
    # through that record: none of them sets the variable.
    os.environ.pop('DAECORE_HOME')
    if home_location.read_home_pointer() is None:
        home_pointer.record_home(source, journal='0' * 32)
    def recorded_journal():
        return json.loads(home_location.home_pointer_path().read_bytes())['journal']

    if action == 'lose-evidence':
        from daecore.daemon.relocation.copy import relocation_record_path

        (relocation_record_path(recorded_journal()) / 'payload').unlink()
    os.environ['DAECORE_ENCRYPT_AT_REST_ALLOW_WEAK'] = '1'
    key_bootstrap.provisioning_order = tuple
    identity.tcp_alive = lambda *_a, **_k: False
    if not action.startswith('rename-'):
        # These drills are about the copy; on one drive a move renames the folder instead.
        planning.rename_route = lambda *_a, **_k: None

    if action == 'occupied-before-start':
        from daecore.daemon import fence as fence_module
        approved = planning.plan_relocate_home(source, target)
        assert approved.allowed
        target.mkdir()
        (target / 'foreign').write_bytes(b'keep foreign data')

        def no_maintenance(*args, **kwargs):
            raise AssertionError('an occupied target entered maintenance')

        fence_module.enter_offline_maintenance = no_maintenance
        refused = coordinator.relocate_home(approved)
        print('RESULT ' + json.dumps({'moved': refused.moved, 'detail': refused.detail,
                                      'barrier': read_maintenance_manifest() is not None}))
        raise SystemExit(0)
    if action.startswith('refuse-'):
        from daecore.daemon import fence as fence_module
        approved = planning.plan_relocate_home(source, target)
        assert approved.allowed
        enter = fence_module.enter_offline_maintenance

        def occupy_then_enter(*args, **kwargs):
            # Foreign data that appears after the preflight is refused inside
            # maintenance; data present before it is refused without entering.
            target.mkdir()
            (target / 'foreign').write_bytes(b'keep foreign data')
            return enter(*args, **kwargs)

        fence_module.enter_offline_maintenance = occupy_then_enter
        if action == 'refuse-verification':
            def fail_verification(*args, **kwargs):
                raise RuntimeError('cannot verify cancellation now')
            OfflineMaintenanceFence.verify_frozen_and_reopen = fail_verification
        if action == 'refuse-entry':
            emit = fence_module.emit_maintenance_event
            def fail_fenced_event(kind, *args, **kwargs):
                if kind == 'maintenance.fenced':
                    raise RuntimeError('late entry failure')
                return emit(kind, *args, **kwargs)
            fence_module.emit_maintenance_event = fail_fenced_event
        try:
            coordinator.relocate_home(approved)
        except RuntimeError:
            if action in {'refuse-verification', 'refuse-entry'}:
                os._exit(97)
            raise
        raise AssertionError('refusal did not reach the requested crash boundary')
    if action == 'recover-original-again':
        OfflineMaintenanceFence.reopen = lambda self: os._exit(97)
    if action == 'recover-original-adopted':
        def crash_before_selection(self, *args, **kwargs):
            manifest = read_maintenance_manifest()
            assert manifest.phase.value == 'recovery_required'
            assert manifest.selected_identity is None
            assert manifest.recovery_lineage[0].prior_phase.value == 'fenced'
            assert all(item.resume_phase.value == 'verifying'
                       for item in manifest.recovery_lineage)
            os._exit(97)

        OfflineMaintenanceFence.resume_recovery = crash_before_selection
    if action == 'before-payload':
        def crash_before_payload(*args, **kwargs):
            os._exit(97)

        mover.move_home_payload = crash_before_payload
        coordinator.relocate_home(planning.plan_relocate_home(source, target))
        raise AssertionError('move never reached its fenced payload stage')
    if action.startswith('move-'):
        from daecore.daemon.relocation import recovery
        from daecore.daemon.relocation import state as relocation_state

        if action == 'move-copy':
            # Killed inside the one copy pass: the staging directory holds its marker and nothing else.
            relocation_state.copy_relocation_payload = lambda *_a, **_k: os._exit(97)
        elif action == 'move-published':
            # Killed with the copy verified and renamed into place, the location not yet recorded.
            def crash_before_recording(home, **_kwargs):
                assert home == target and (target / 'relocation.json').is_file()
                os._exit(97)

            home_pointer.record_home = crash_before_recording
        elif action == 'move-recorded':
            # Killed right after the commit, before the old copy is marked.
            def crash_after_recording(*_a, **_k):
                assert home_location.read_home_pointer() == target
                os._exit(97)

            recovery.finish_committed_move = crash_after_recording
        else:
            # Killed with the old copy marked, before the fence reopens.
            def crash_before_reopen(fence):
                assert home_location.read_home_pointer() == target
                assert (source / 'daecore.retired.json').is_file()
                os._exit(97)

            OfflineMaintenanceFence.reopen = crash_before_reopen
        coordinator.relocate_home(planning.plan_relocate_home(source, target))
        raise AssertionError('move never reached its crash point')
    if action.startswith('rename-'):
        from daecore.daemon.relocation import recovery

        if action == 'rename-renamed':
            # Killed with the folder renamed, its staged location record not yet in place.
            real_replace = os.replace

            def crash_before_recording(staged, destination, **directories):
                if lands_at(destination, home_location.home_pointer_path(), **directories):
                    assert target.is_dir() and not source.exists()
                    os._exit(97)
                return real_replace(staged, destination, **directories)

            os.replace = crash_before_recording
        else:
            # Killed right after the commit, before the renamed home is finished.
            def crash_after_recording(*_a, **_k):
                assert home_location.read_home_pointer() == target and not source.exists()
                os._exit(97)

            recovery.finish_committed_move = crash_after_recording
        plan = planning.plan_relocate_home(source, target)
        assert plan.method == 'rename', plan.reason
        coordinator.relocate_home(plan)
        raise AssertionError('rename never reached its crash point')
    if action.startswith('forward-'):
        from daecore.daemon.relocation import recovery
        real_finish = recovery.finish_committed_move

        def interrupted_finish(*args, **kwargs):
            if action == 'forward-before':
                os._exit(97)
            real_finish(*args, **kwargs)
            os._exit(97)

        recovery.finish_committed_move = interrupted_finish
    if action in {'admit', 'admit-from-old-folder'}:
        # The way every command starts: admission, which lets an interrupted move finish first.
        from daecore.operations.contract import Initiator
        from daecore.operations.errors import OperationRefusedError
        from daecore.operations.runtime import operation_scope

        if action == 'admit-from-old-folder':
            os.environ['DAECORE_HOME'] = str(source)
        refused = None
        try:
            with operation_scope('daecore.cli.enable', initiator=Initiator.CLI):
                pass
        except OperationRefusedError as exc:
            refused = {'code': exc.refusal.code, 'reason': exc.refusal.reason}
        print('RESULT ' + json.dumps({
            'refused': refused,
            'recorded': str(home_location.read_home_pointer()),
            'barrier': read_maintenance_manifest() is not None,
        }))
        raise SystemExit(0)
    # As every command starts: a rename that stopped before its record is finished first.
    from daecore.relay_support.home_rename import finish_interrupted_rename

    finish_interrupted_rename(home_location.daecore_home())
    recovered = attempt_automatic_maintenance_recovery(restart_daemon=False)
    print('RESULT ' + json.dumps({
        'recovered': recovered.recovered,
        'reason': recovered.reason,
        'recorded': str(home_location.read_home_pointer()),
        'journal': recorded_journal(),
        'barrier': read_maintenance_manifest() is not None,
    }))
''')


def _inert_or_absent(path):
    return not path.exists() or (path / 'daecore.retired.json').is_file()


def _listing(root):
    return sorted((path.relative_to(root).as_posix(), path.stat().st_size) for path in root.rglob('*'))


def test_after_the_commit_the_old_folder_admits_nothing_and_any_other_command_finishes_the_move(tmp_path):
    """A program still pointed at the old folder is turned away before it can start a recovery from
    there, and writes nothing; the next ordinary command finishes the move at the new folder."""
    source, target = tmp_path / 'source', tmp_path / 'target'
    source.mkdir()
    (source / 'operator-note').write_bytes(b'preserved content')
    assert_crashed(run_driver(_DRIVER, source, 'move-marked'), 'move killed with the old copy marked')
    before = _listing(source)

    stale = result(run_driver(_DRIVER, source, 'admit-from-old-folder'))
    assert stale['refused']['code'] == 'operation.home_set_aside'
    assert str(target) in stale['refused']['reason']
    assert stale['barrier'] is True, 'the old folder started the recovery'
    assert _listing(source) == before

    admitted = result(run_driver(_DRIVER, source, 'admit'))
    assert admitted == {'refused': None, 'recorded': str(target), 'barrier': False}
    assert (target / 'operator-note').read_bytes() == b'preserved content'
    assert not (target / 'daecore.retired.json').exists()
    assert _inert_or_absent(source)


@pytest.mark.parametrize('cut', ['copy', 'published'])
def test_a_crash_before_the_location_is_recorded_is_undone(tmp_path, cut):
    """The source was never marked or changed, and the record it was found through is untouched."""
    source = tmp_path / 'source'
    source.mkdir()
    (source / 'operator-note').write_bytes(b'preserved content')

    assert_crashed(run_driver(_DRIVER, source, 'move-' + cut), f'move killed at {cut}')
    assert (source / 'operator-note').read_bytes() == b'preserved content'
    assert not (source / 'daecore.retired.json').exists()

    recovered = result(run_driver(_DRIVER, source, 'recover'))
    assert recovered['recovered'], recovered['reason']
    assert recovered['barrier'] is False
    assert recovered['recorded'] == str(source) and recovered['journal'] == '0' * 32
    assert (source / 'operator-note').read_bytes() == b'preserved content'
    assert not (source / 'daecore.retired.json').exists()
    # Whatever is left where the copy was made can never be opened as a home.
    assert _inert_or_absent(tmp_path / 'target') and _inert_or_absent(tmp_path / '.target.daecore-relocate-staging')


@pytest.mark.parametrize('cut', ['recorded', 'marked'])
@pytest.mark.parametrize('recovery_cut', [None, 'before', 'after'])
def test_a_crash_after_the_location_is_recorded_is_finished_forward(tmp_path, cut, recovery_cut):
    """Recording the location commits the move: recovery completes it at the target, however often it dies."""
    source, target = tmp_path / 'source', tmp_path / 'target'
    source.mkdir()
    (source / 'operator-note').write_bytes(b'preserved content')

    assert_crashed(run_driver(_DRIVER, source, 'move-' + cut), f'move killed at {cut}')
    assert (target / 'operator-note').read_bytes() == b'preserved content'
    assert (source / 'daecore.retired.json').is_file() is (cut == 'marked')

    if recovery_cut is not None:
        assert_crashed(run_driver(_DRIVER, source, 'forward-' + recovery_cut),
                       f'recovery interrupted {recovery_cut} finishing the move')

    recovered = result(run_driver(_DRIVER, source, 'recover'))
    assert recovered['recovered'], recovered['reason']
    assert recovered['barrier'] is False
    assert recovered['recorded'] == str(target) and recovered['journal'] != '0' * 32
    assert (target / 'operator-note').read_bytes() == b'preserved content'
    assert not (target / 'daecore.retired.json').exists()
    # The old copy is marked as moved, or already removed: it is never left looking like a home.
    assert _inert_or_absent(source)


@pytest.mark.parametrize('recovery_cut', [None, 'before', 'after'])
def test_a_rename_killed_after_the_location_is_recorded_is_finished_forward(tmp_path, recovery_cut):
    """The renamed folder is the home once recorded; recovery finishes it there, however often it dies."""
    source, target = tmp_path / 'source', tmp_path / 'target'
    source.mkdir()
    (source / 'operator-note').write_bytes(b'preserved content')

    assert_crashed(run_driver(_DRIVER, source, 'rename-recorded'), 'rename killed after the commit')
    assert not source.exists() and (target / 'operator-note').read_bytes() == b'preserved content'
    if recovery_cut is not None:
        assert_crashed(run_driver(_DRIVER, source, 'forward-' + recovery_cut),
                       f'recovery interrupted {recovery_cut} finishing the rename')

    recovered = result(run_driver(_DRIVER, source, 'recover'))
    assert recovered['recovered'], recovered['reason']
    assert recovered['barrier'] is False
    assert recovered['recorded'] == str(target) and recovered['journal'] != '0' * 32
    assert (target / 'operator-note').read_bytes() == b'preserved content'
    assert not (target / 'daecore.retired.json').exists()
    assert not source.exists()


def test_a_rename_killed_before_the_location_is_recorded_is_recorded_and_finished(tmp_path):
    """The folder holds the home under its new name while the record still names the old one.

    The next command finds the old name empty, reads the move's note, puts the staged record in
    place, and recovery finishes the move there; nothing is lost or recreated at the old name.
    """
    source, target = tmp_path / 'source', tmp_path / 'target'
    source.mkdir()
    (source / 'operator-note').write_bytes(b'preserved content')

    assert_crashed(run_driver(_DRIVER, source, 'rename-renamed'), 'rename killed before the commit')
    recovered = result(run_driver(_DRIVER, source, 'recover'))
    assert recovered['recovered'], recovered['reason']
    assert recovered['barrier'] is False
    assert recovered['recorded'] == str(target) and recovered['journal'] != '0' * 32
    assert (target / 'operator-note').read_bytes() == b'preserved content'
    assert not source.exists(), 'the old folder was recreated'


@pytest.mark.parametrize('recovery_deaths', [0, 1, 2])
def test_crash_before_payload_reopens_the_unchanged_home_without_a_backup(tmp_path, recovery_deaths):
    source = tmp_path / 'source'
    source.mkdir()
    (source / 'operator-note').write_bytes(b'unchanged')

    assert_crashed(run_driver(_DRIVER, source, 'before-payload'), 'before payload mutation')
    assert not (source / 'daecore.retired.json').exists()
    for _ in range(recovery_deaths):
        assert_crashed(run_driver(_DRIVER, source, 'recover-original-adopted'),
                       'recovery adopted before selecting the unchanged home')
    recovered = result(run_driver(_DRIVER, source, 'recover-original'))
    assert recovered['recovered'], recovered['reason']
    assert recovered['barrier'] is False
    assert recovered['recorded'] == str(source)
    assert (source / 'operator-note').read_bytes() == b'unchanged'


def test_a_target_occupied_before_the_move_is_refused_without_maintenance(tmp_path):
    source = tmp_path / 'source'
    source.mkdir()
    (source / 'operator-note').write_bytes(b'unchanged')
    refused = result(run_driver(_DRIVER, source, 'occupied-before-start'))
    assert refused['moved'] is False and refused['detail']
    assert refused['barrier'] is False
    assert not (source / 'daecore.retired.json').exists()
    assert (source / 'operator-note').read_bytes() == b'unchanged'
    assert (tmp_path / 'target' / 'foreign').read_bytes() == b'keep foreign data'


@pytest.mark.parametrize('stage', ['selected', 'verification', 'entry'])
def test_refused_relocation_recovers_without_a_backup_even_after_another_crash(tmp_path, stage):
    source = tmp_path / 'source'
    source.mkdir()
    (source / 'operator-note').write_bytes(b'unchanged')
    assert_crashed(run_driver(
        _DRIVER, source, 'refuse-' + stage,
        crash_at='maintenance-selected-before-reopen' if stage == 'selected' else None,
    ), f'refusal {stage}')
    assert not (source / 'daecore.retired.json').exists()
    assert_crashed(run_driver(_DRIVER, source, 'recover-original-again'), 'repeat cancellation recovery')
    recovered = result(run_driver(_DRIVER, source, 'recover-original'))
    assert recovered['recovered'], recovered['reason']
    assert recovered['barrier'] is False
    assert recovered['recorded'] == str(source)
    assert (source / 'operator-note').read_bytes() == b'unchanged'
    assert (tmp_path / 'target' / 'foreign').read_bytes() == b'keep foreign data'


def test_a_recorded_relocation_with_missing_evidence_stays_closed(tmp_path):
    source = tmp_path / 'source'
    source.mkdir()
    (source / 'operator-note').write_bytes(b'keep')
    assert_crashed(run_driver(_DRIVER, source, 'move-marked'), 'location recorded before reopen')
    recovered = result(run_driver(_DRIVER, source, 'lose-evidence'))
    assert recovered['recovered'] is False
    assert recovered['barrier'] is True
    assert recovered['recorded'] == str(tmp_path / 'target')
    assert (tmp_path / 'target' / 'operator-note').read_bytes() == b'keep'
