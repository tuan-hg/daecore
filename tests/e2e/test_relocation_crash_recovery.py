"""A home move killed after activation must recover its persistent settings too."""
from __future__ import annotations

import textwrap

import pytest

from tests.e2e._drill_harness import assert_crashed, result, run_driver

_DRIVER = textwrap.dedent('''
    import json
    import os
    import sys
    from pathlib import Path
    from types import SimpleNamespace

    from daecore import home_activation
    from daecore.daemon.relocation import coordinator
    from daecore.daemon.automatic_recovery import attempt_automatic_maintenance_recovery
    from daecore.daemon.fence import OfflineMaintenanceFence
    from daecore.daemon.maintenance.manifest import read_maintenance_manifest
    from daecore.relay_support import identity
    from daecore.security import key_material

    source = Path(sys.argv[1])
    target = source.parent / 'target'
    profiles = source.parent / 'profiles'
    action = sys.argv[2]
    if action == 'lose-evidence':
        from daecore.daemon.relocation.copy import relocation_record_path

        locator = json.loads((source / 'daecore.retired.json').read_bytes())
        (relocation_record_path(locator['journal_id']) / 'payload').unlink()
    os.environ['DAECORE_ENCRYPT_AT_REST_ALLOW_WEAK'] = '1'
    key_material.provisioning_order = tuple
    identity.tcp_alive = lambda *_a, **_k: False
    Path.home = classmethod(lambda cls: profiles)
    home_activation.os = SimpleNamespace(name='posix', access=os.access, W_OK=os.W_OK)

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
        def crash_after_activation(fence):
            assert home_activation.read_activation() == str(target)
            os._exit(97)

        OfflineMaintenanceFence.reopen = crash_after_activation
        coordinator.relocate_home(coordinator.plan_relocate_home(source, target))
        raise AssertionError('move never reached activation')
    if action == 'restore-finalized':
        from daecore.daemon.relocation.recovery import HOME_RELOCATION_RECOVERY_ADAPTER
        real_finalize = HOME_RELOCATION_RECOVERY_ADAPTER.finalize

        def finalize_then_crash(*args, **kwargs):
            real_finalize(*args, **kwargs)
            os._exit(97)

        HOME_RELOCATION_RECOVERY_ADAPTER.finalize = finalize_then_crash
    if action.startswith('restore-'):
        real_restore = home_activation.restore_activation

        def interrupted_restore(plan):
            if action == 'restore-before':
                os._exit(97)
            if action == 'restore-during':
                from daecore import _atomic_file
                real_write = _atomic_file.atomic_write_bytes

                def write_then_crash(path, body):
                    assert real_write(path, body)
                    os._exit(97)

                _atomic_file.atomic_write_bytes = write_then_crash
            real_restore(plan)
            if action == 'restore-after':
                os._exit(97)

        home_activation.restore_activation = interrupted_restore
    os.environ['DAECORE_HOME'] = str(source if action.startswith('recover-original') else target)
    recovered = attempt_automatic_maintenance_recovery(restart_daemon=False)
    print('RESULT ' + json.dumps({
        'recovered': recovered.recovered,
        'reason': recovered.reason,
        'activation': home_activation.read_activation(),
        'barrier': read_maintenance_manifest() is not None,
        'home': os.environ['DAECORE_HOME'],
    }))
''')


@pytest.mark.parametrize('recovery_cut', [None, 'before', 'during', 'after', 'finalized', 'later-edit'])
def test_crash_after_activation_restores_home_and_exact_profiles(tmp_path, recovery_cut):
    source = tmp_path / 'source'
    source.mkdir()
    (source / 'operator-note').write_bytes(b'preserved content')
    profiles = tmp_path / 'profiles'
    profiles.mkdir()
    before = b'# exact profile\r\nexport KEEP=yes\r\n'
    for name in ('.bashrc', '.zshrc'):
        (profiles / name).write_bytes(before)

    assert_crashed(run_driver(_DRIVER, source, 'move'), 'home activated before reopen')
    assert (source / 'operator-note').read_bytes() == b'preserved content'
    assert (source / 'daecore.retired.json').is_file()
    assert (tmp_path / 'target' / 'operator-note').read_bytes() == b'preserved content'
    assert all((profiles / name).read_bytes() != before for name in ('.bashrc', '.zshrc'))

    if recovery_cut == 'later-edit':
        profile = profiles / '.bashrc'
        published = profile.read_bytes()
        edited = published + b'# a later owner change\n'
        profile.write_bytes(edited)
        refused = result(run_driver(_DRIVER, source, 'recover'))
        assert refused['recovered'] is False
        assert refused['barrier'] is True
        assert profile.read_bytes() == edited
        assert (source / 'operator-note').read_bytes() == b'preserved content'
        # The owner deliberately undoes their later edit; the next recovery
        # may now restore the captured predecessor and complete normally.
        profile.write_bytes(published)
    elif recovery_cut is not None:
        assert_crashed(run_driver(_DRIVER, source, 'restore-' + recovery_cut),
                       f'recovery interrupted {recovery_cut} activation restoration')

    recovered = result(run_driver(_DRIVER, source, 'recover'))
    assert recovered['recovered'], recovered['reason']
    assert recovered['barrier'] is False
    assert recovered['home'] == str(source)
    assert (source / 'operator-note').read_bytes() == b'preserved content'
    assert recovered['activation'] is None
    assert all((profiles / name).read_bytes() == before for name in ('.bashrc', '.zshrc'))


@pytest.mark.parametrize('recovery_deaths', [0, 1, 2])
def test_crash_before_payload_reopens_the_unchanged_home_without_a_backup(tmp_path, recovery_deaths):
    source = tmp_path / 'source'
    source.mkdir()
    (source / 'operator-note').write_bytes(b'unchanged')
    (tmp_path / 'profiles').mkdir()

    assert_crashed(run_driver(_DRIVER, source, 'before-payload'), 'before payload mutation')
    assert not (source / 'daecore.retired.json').exists()
    for _ in range(recovery_deaths):
        assert_crashed(run_driver(_DRIVER, source, 'recover-original-adopted'),
                       'recovery adopted before selecting the unchanged home')
    recovered = result(run_driver(_DRIVER, source, 'recover-original'))
    assert recovered['recovered'], recovered['reason']
    assert recovered['barrier'] is False
    assert recovered['activation'] is None
    assert recovered['home'] == str(source)
    assert (source / 'operator-note').read_bytes() == b'unchanged'


def test_a_target_occupied_before_the_move_is_refused_without_maintenance(tmp_path):
    source = tmp_path / 'source'
    source.mkdir()
    (source / 'operator-note').write_bytes(b'unchanged')
    (tmp_path / 'profiles').mkdir()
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
    (tmp_path / 'profiles').mkdir()
    assert_crashed(run_driver(
        _DRIVER, source, 'refuse-' + stage,
        crash_at='maintenance-selected-before-reopen' if stage == 'selected' else None,
    ), f'refusal {stage}')
    assert not (source / 'daecore.retired.json').exists()
    assert_crashed(run_driver(_DRIVER, source, 'recover-original-again'), 'repeat cancellation recovery')
    recovered = result(run_driver(_DRIVER, source, 'recover-original'))
    assert recovered['recovered'], recovered['reason']
    assert recovered['barrier'] is False
    assert recovered['home'] == str(source)
    assert (source / 'operator-note').read_bytes() == b'unchanged'
    assert (tmp_path / 'target' / 'foreign').read_bytes() == b'keep foreign data'


def test_activated_relocation_with_missing_backup_evidence_stays_closed(tmp_path):
    source = tmp_path / 'source'
    source.mkdir()
    (source / 'operator-note').write_bytes(b'keep')
    (tmp_path / 'profiles').mkdir()
    assert_crashed(run_driver(_DRIVER, source, 'move'), 'activated before reopen')
    recovered = result(run_driver(_DRIVER, source, 'lose-evidence'))
    assert recovered['recovered'] is False
    assert recovered['barrier'] is True
    assert recovered['activation'] == str(tmp_path / 'target')
    assert (tmp_path / 'target' / 'operator-note').read_bytes() == b'keep'
