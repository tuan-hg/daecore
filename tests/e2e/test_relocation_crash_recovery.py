"""A home move killed after its new location was recorded must put the exact record back too."""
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
    from daecore.daemon.relocation import coordinator
    from daecore.daemon.automatic_recovery import attempt_automatic_maintenance_recovery
    from daecore.daemon.fence import OfflineMaintenanceFence
    from daecore.daemon.maintenance.manifest import read_maintenance_manifest
    from daecore.relay_support import home_location, identity
    from daecore.security import key_material

    source = Path(sys.argv[1])
    target = source.parent / 'target'
    action = sys.argv[2]
    # A move starts from the recorded location, and every later process finds the home
    # through that record: none of them sets the variable.
    os.environ.pop('DAECORE_HOME')
    if home_location.read_home_pointer() is None:
        home_pointer.record_home(source, journal='0' * 32)
    if action == 'lose-evidence':
        from daecore.daemon.relocation.copy import relocation_record_path

        locator = json.loads((source / 'daecore.retired.json').read_bytes())
        (relocation_record_path(locator['journal_id']) / 'payload').unlink()
    os.environ['DAECORE_ENCRYPT_AT_REST_ALLOW_WEAK'] = '1'
    key_material.provisioning_order = tuple
    identity.tcp_alive = lambda *_a, **_k: False

    if action == 'occupied-before-start':
        from daecore.daemon import fence as fence_module
        approved = coordinator.plan_relocate_home(source, target)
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
        approved = coordinator.plan_relocate_home(source, target)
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

        coordinator.move_home_payload = crash_before_payload
        coordinator.relocate_home(coordinator.plan_relocate_home(source, target))
        raise AssertionError('move never reached its fenced payload stage')
    if action == 'move':
        def crash_after_recording(fence):
            assert home_location.read_home_pointer() == target
            os._exit(97)

        OfflineMaintenanceFence.reopen = crash_after_recording
        coordinator.relocate_home(coordinator.plan_relocate_home(source, target))
        raise AssertionError('move never recorded its new location')
    if action == 'restore-finalized':
        from daecore.daemon.relocation.recovery import HOME_RELOCATION_RECOVERY_ADAPTER
        real_finalize = HOME_RELOCATION_RECOVERY_ADAPTER.finalize

        def finalize_then_crash(*args, **kwargs):
            real_finalize(*args, **kwargs)
            os._exit(97)

        HOME_RELOCATION_RECOVERY_ADAPTER.finalize = finalize_then_crash
    if action.startswith('restore-'):
        from daecore.daemon.relocation import recovery
        real_restore = recovery.restore_location

        def interrupted_restore(record):
            if action == 'restore-before':
                os._exit(97)
            if action == 'restore-during':
                from daecore import _atomic_file
                real_write = _atomic_file.publish_bytes

                def write_then_crash(path, body, **kwargs):
                    assert real_write(path, body, **kwargs)
                    os._exit(97)

                _atomic_file.publish_bytes = write_then_crash
            real_restore(record)
            if action == 'restore-after':
                os._exit(97)

        recovery.restore_location = interrupted_restore
    recovered = attempt_automatic_maintenance_recovery(restart_daemon=False)
    print('RESULT ' + json.dumps({
        'recovered': recovered.recovered,
        'reason': recovered.reason,
        'recorded': str(home_location.read_home_pointer()),
        'journal': json.loads(home_pointer.read_record())['journal'],
        'barrier': read_maintenance_manifest() is not None,
    }))
''')


@pytest.mark.parametrize('recovery_cut', [None, 'before', 'during', 'after', 'finalized'])
def test_crash_after_the_location_is_recorded_restores_the_home_and_the_exact_record(tmp_path, recovery_cut):
    source = tmp_path / 'source'
    source.mkdir()
    (source / 'operator-note').write_bytes(b'preserved content')

    assert_crashed(run_driver(_DRIVER, source, 'move'), 'location recorded before reopen')
    assert (source / 'operator-note').read_bytes() == b'preserved content'
    assert (source / 'daecore.retired.json').is_file()
    assert (tmp_path / 'target' / 'operator-note').read_bytes() == b'preserved content'

    if recovery_cut is not None:
        assert_crashed(run_driver(_DRIVER, source, 'restore-' + recovery_cut),
                       f'recovery interrupted {recovery_cut} restoring the recorded location')

    recovered = result(run_driver(_DRIVER, source, 'recover'))
    assert recovered['recovered'], recovered['reason']
    assert recovered['barrier'] is False
    assert (source / 'operator-note').read_bytes() == b'preserved content'
    # The record the move replaced is back, as it was: every program resolves the original home.
    assert recovered['recorded'] == str(source) and recovered['journal'] == '0' * 32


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


def test_a_recorded_relocation_with_missing_backup_evidence_stays_closed(tmp_path):
    source = tmp_path / 'source'
    source.mkdir()
    (source / 'operator-note').write_bytes(b'keep')
    assert_crashed(run_driver(_DRIVER, source, 'move'), 'location recorded before reopen')
    recovered = result(run_driver(_DRIVER, source, 'lose-evidence'))
    assert recovered['recovered'] is False
    assert recovered['barrier'] is True
    assert recovered['recorded'] == str(tmp_path / 'target')
    assert (tmp_path / 'target' / 'operator-note').read_bytes() == b'keep'
