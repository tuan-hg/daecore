"""Retired runtimes survive sharing faults and finish removal after process death."""
import os
import stat
import subprocess
import sys
import time
from pathlib import Path

import pytest

from daecore.daemon import runtime_retirement
from daecore.daemon.runtime import restore_current_target
from daecore.daemon.runtime_retirement import collect_runtime_artifacts, gc_runtimes
from daecore.daemon.update import ownership as update_ownership
from daecore.operation_files import collection
from daecore.testing.crashpoints import CRASH_EXIT_CODE

pytestmark = pytest.mark.usefixtures('artifact_prune_authority')

#: Long enough that a paused worker never ends a pass early.
PASS_BUDGET_SECONDS = 60.0


@pytest.fixture(autouse=True)
def _one_pass_stays_one_pass(monkeypatch):
    """Tests here assert what one whole pass does, and a stall past the real budget would cut that pass short."""
    monkeypatch.setattr(runtime_retirement, '_RUNTIME_RETIREMENT_BUDGET_SEC', PASS_BUDGET_SECONDS)


def select_current(target):
    from daecore.operations.contract import Initiator
    from daecore.operations.runtime import operation_scope

    with operation_scope('daecore.cli.update', initiator=Initiator.CLI):
        restore_current_target(target)


def runtime(home, name):
    path = home / 'runtime' / f'daecore-{name}'
    path.mkdir(parents=True)
    (path / 'package.bin').write_bytes(name.encode())
    from daecore.daemon.runtime import enroll_runtime

    enroll_runtime(path)
    return path


@pytest.mark.parametrize('model_policy', ['preparation', 'serving', 'read-only-home'])
def test_intentional_runtime_retirement_releases_its_model_lease(tmp_path, monkeypatch, model_policy):
    from daecore.inference.model.assets import enforce_read_only_model_opens
    from daecore.inference.model.cache import record_runtime_lease

    monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
    monkeypatch.delenv('DAECORE_MODELS_HOME', raising=False)
    current, previous = [runtime(tmp_path, name) for name in ('2.0', '1.0')]
    select_current(current)
    current_lease = record_runtime_lease((), runtime_path=current)
    previous_lease = record_runtime_lease((), runtime_path=previous)

    if model_policy != 'preparation':
        enforce_read_only_model_opens()
    if model_policy == 'read-only-home':
        monkeypatch.setenv('DAECORE_MODELS_READ_ONLY', '1')

    collect_runtime_artifacts(tmp_path)

    assert not previous.exists()
    if model_policy == 'read-only-home':
        assert previous_lease.exists()
        assert list((tmp_path / 'work').glob(f'runtime-prune-*/payload/{previous.name}'))
    else:
        assert not previous_lease.exists(), 'verified retirement must not wait for an absence timer'
        assert not list((tmp_path / 'work').glob('runtime-prune-*'))
    assert current_lease.exists()


@pytest.mark.parametrize('fault', ['sharing', 'malformed'])
@pytest.mark.parametrize('selection', ['unchanged', 'new-version', 'reused-path'])
def test_runtime_retirement_retries_model_lease_release_without_releasing_other_environments(tmp_path, monkeypatch, fault, selection):
    from daecore.inference.model.cache import record_runtime_lease

    monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
    monkeypatch.delenv('DAECORE_MODELS_HOME', raising=False)
    current, old = [runtime(tmp_path, name) for name in ('2.0', '1.0')]
    select_current(current)
    lease = record_runtime_lease((), runtime_path=old)
    outside = tmp_path / 'development-environment'
    outside.mkdir()
    outside_lease = record_runtime_lease((), runtime_path=outside)
    original = lease.read_bytes()
    unlink = Path.unlink

    def denied(path, *args, **kwargs):
        if path.name.startswith(f'.{lease.name}.gc-'):
            raise PermissionError('lease file held by another process')
        return unlink(path, *args, **kwargs)

    with monkeypatch.context() as failed:
        if fault == 'sharing':
            failed.setattr(Path, 'unlink', denied)
        else:
            lease.write_bytes(b'invalid model lease')
        result = collect_runtime_artifacts(tmp_path)
    assert any(item.status == 'retained' for item in result)
    assert not old.exists() and lease.exists()
    assert list((tmp_path / 'work').glob(f'runtime-prune-*/payload/{old.name}'))
    assert outside.exists() and outside_lease.exists()
    if fault == 'malformed':
        lease.write_bytes(original)
    if selection != 'unchanged':
        current = runtime(tmp_path, '1.0' if selection == 'reused-path' else '3.0')
        select_current(current)
        record_runtime_lease((), runtime_path=current)
    preserved = lease.read_bytes() if selection == 'reused-path' else None

    collect_runtime_artifacts(tmp_path)

    if selection == 'reused-path':
        assert lease.read_bytes() == preserved
    else:
        assert not lease.exists()
    assert not list((tmp_path / 'work').glob('runtime-prune-*'))
    assert current.exists()
    assert outside.exists() and outside_lease.exists()


def test_process_death_after_retirement_preserves_current_and_releases_unused_predecessor(tmp_path, monkeypatch):
    from daecore.inference.model.cache import record_runtime_lease

    monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
    monkeypatch.delenv('DAECORE_MODELS_HOME', raising=False)
    current, previous, stale = [runtime(tmp_path, name) for name in ('3.0', '2.0', '1.0')]
    select_current(current)
    lease = record_runtime_lease((), runtime_path=stale)
    child = subprocess.run([sys.executable, '-c', '''
import sys
from pathlib import Path
from daecore.daemon.runtime_retirement import gc_runtimes
gc_runtimes(Path(sys.argv[1]), keep={Path(sys.argv[2])})
''', str(current.parent), str(previous)], capture_output=True, text=True, timeout=30,
        env={**os.environ, 'DAECORE_CRASHPOINT': 'drill:runtime-prune-detached'})
    assert child.returncode == CRASH_EXIT_CODE, child.stdout + child.stderr
    assert not stale.exists()
    assert lease.exists(), 'crash after detachment precedes model lease release'
    assert len(list((tmp_path / 'work').glob('runtime-prune-*'))) == 1
    assert [outcome.status for outcome in collection.collect(tmp_path)] == ['retained']
    assert any(outcome.status == 'removed' for outcome in collect_runtime_artifacts(tmp_path))
    assert (current / 'package.bin').read_bytes() == b'3.0'
    assert not previous.exists(), 'scheduled cleanup must not require another update'
    assert not lease.exists(), 'retry must finish the retired runtime model lease release'
    assert not list((tmp_path / 'work').glob('runtime-prune-*'))


def test_shared_lifetime_batches_retirements_and_retries_read_only_files(tmp_path, monkeypatch):
    from pathlib import Path

    monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
    current = runtime(tmp_path, 'current-version')
    stale = [runtime(tmp_path, str(index)) for index in range(3)]
    blocked = stale[1] / 'package.bin'
    unlink = Path.unlink

    def sharing_violation(path, *args, **kwargs):
        if path.name == 'package.bin' and path.parent.name == stale[1].name:
            raise PermissionError('an old package reader is still active')
        return unlink(path, *args, **kwargs)

    with monkeypatch.context() as fault:
        fault.setattr(Path, 'unlink', sharing_violation)
        assert gc_runtimes(current.parent, keep={current})
    jobs = list((tmp_path / 'work').glob('runtime-prune-*'))
    assert len(jobs) == 1
    assert all(not path.exists() for path in stale)
    pending = jobs[0] / 'payload' / stale[1].name / blocked.name
    pending.chmod(stat.S_IREAD)
    assert [outcome.status for outcome in collection.collect(tmp_path)] == ['removed']
    assert (current / 'package.bin').read_bytes() == b'current-version'


def test_unrecognized_runtime_entries_do_not_block_owned_retirements(tmp_path, monkeypatch):
    monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
    current = runtime(tmp_path, '2.0')
    unknown = runtime(tmp_path, '_unrecognized')
    stale = runtime(tmp_path, '1.0')
    select_current(current)
    assert any(str(unknown) in note for note in gc_runtimes(current.parent, keep=set()))
    assert not stale.exists()
    assert (unknown / 'package.bin').read_bytes() == b'_unrecognized'

    assert (current / 'package.bin').read_bytes() == b'2.0'


@pytest.mark.parametrize('failure', ['unreadable-pointer', 'pending-state', 'denied-candidate', 'looping-candidate'])
def test_uncertain_runtime_protection_defers_cleanup_without_failing_the_committed_change(tmp_path, monkeypatch, failure):
    from daecore.inference import profile

    monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
    current = runtime(tmp_path, '2.0')
    stale = runtime(tmp_path, '1.0')
    if failure == 'unreadable-pointer':
        (current.parent / 'current').write_text('')
    elif failure == 'pending-state':
        def unreadable(_home):
            raise profile.ProfileStateError('pending profile is unreadable', 'restore the profile record')

        monkeypatch.setattr(runtime_retirement, 'durable_pending_target', unreadable)
    else:
        resolve = Path.resolve

        def denied(path, *args, **kwargs):
            if path == stale:
                if failure == 'looping-candidate':
                    raise RuntimeError('Symlink loop from runtime directory')
                raise PermissionError('runtime reparse target denied')
            return resolve(path, *args, **kwargs)

        monkeypatch.setattr(Path, 'resolve', denied)
    notes = gc_runtimes(current.parent, keep={current})
    assert notes, 'a deferred cleanup must be reported'
    assert (current / 'package.bin').read_bytes() == b'2.0'
    assert (stale / 'package.bin').read_bytes() == b'1.0'


@pytest.mark.skipif(os.name != 'nt', reason='extended-length paths are a Windows spelling')
def test_a_selection_spelled_with_an_extended_length_prefix_stays_protected(tmp_path, monkeypatch):
    monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
    current, previous = [runtime(tmp_path, name) for name in ('2.0', '1.0')]
    # One runtime, two spellings: protection compares locations, not text.
    (tmp_path / 'runtime' / 'current').write_text('\\\\?\\' + str(current), encoding='utf-8')

    collect_runtime_artifacts(tmp_path)

    assert (current / 'package.bin').read_bytes() == b'2.0'
    assert not previous.exists()


def test_a_linked_runtime_root_is_preserved_by_both_collectors(tmp_path, monkeypatch):
    home = tmp_path / 'home'
    home.mkdir()
    monkeypatch.setenv('DAECORE_HOME', str(home))
    outside = runtime(tmp_path / 'outside', '1.0')
    link = home / 'runtime'
    if os.name == 'nt':
        def quote(path):
            return "'" + str(path).replace("'", "''") + "'"

        child = subprocess.run([
            'powershell', '-NoProfile', '-NonInteractive', '-Command',
            f'New-Item -ItemType Junction -Path {quote(link)} -Target {quote(outside.parent)} | Out-Null',
        ], capture_output=True, text=True, timeout=20)
        assert child.returncode == 0, child.stderr
    else:
        link.symlink_to(outside.parent, target_is_directory=True)
    try:
        assert gc_runtimes(link, keep=set()) == [str(link)]
        assert [outcome.status for outcome in collect_runtime_artifacts(home)] == ['failed']
        assert (outside / 'package.bin').read_bytes() == b'1.0'
    finally:
        link.rmdir() if os.name == 'nt' else link.unlink()


def test_scheduled_legacy_cleanup_keeps_current_pointer_and_pending_journal(tmp_path, monkeypatch):
    monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
    current = runtime(tmp_path, '3.0.gc-tmp')
    stale = runtime(tmp_path, '1.0.gc-tmp')
    select_current(current)
    journal = tmp_path / 'runtime-update.json'
    journal.write_text('incomplete transition')
    assert [outcome.status for outcome in collect_runtime_artifacts(tmp_path)] == ['retained']
    assert stale.exists()
    journal.unlink()
    outcomes = collect_runtime_artifacts(tmp_path)
    assert any(outcome.status == 'removed' for outcome in outcomes)
    assert not stale.exists()
    assert (current / 'package.bin').read_bytes() == b'3.0.gc-tmp'


@pytest.mark.parametrize('after_failure', ['retry', 'replacement', 'new-selection', 'new-selection-delayed', 'reselection'])
def test_failed_rename_has_a_durable_identity_and_rechecks_later_ownership(tmp_path, monkeypatch, after_failure):
    monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
    current, stale = [runtime(tmp_path, name) for name in ('2.0', '1.0')]
    select_current(current)
    rename = Path.rename

    def busy(path, target):
        if path == stale:
            raise PermissionError('runtime directory is still open')
        return rename(path, target)

    with monkeypatch.context() as fault:
        fault.setattr(Path, 'rename', busy)
        assert gc_runtimes(current.parent, keep={current})
    assert stale.exists()
    assert [outcome.status for outcome in collection.collect(tmp_path)] == ['retained']
    if after_failure == 'replacement':
        stale.rename(tmp_path / 'preserved-original')
        runtime(tmp_path, '1.0')
        (stale / 'package.bin').write_bytes(b'an unrelated replacement')
    elif after_failure in {'new-selection', 'new-selection-delayed', 'reselection'}:
        select_current(stale)
        if after_failure == 'reselection':
            select_current(current)
    elapsed, clock = 0.0, time.monotonic

    def delayed_rename(path, target):
        nonlocal elapsed
        result = rename(path, target)
        if path == current:
            elapsed = PASS_BUDGET_SECONDS + 1
        return result

    if after_failure == 'new-selection-delayed':
        monkeypatch.setattr(Path, 'rename', delayed_rename)
        monkeypatch.setattr(time, 'monotonic', lambda: clock() + elapsed)
    outcomes = collect_runtime_artifacts(tmp_path)
    if after_failure == 'new-selection-delayed':
        assert elapsed > PASS_BUDGET_SECONDS
        assert any(outcome.status == 'deferred' for outcome in outcomes)
        assert list((tmp_path / 'work').glob('runtime-prune-*'))
    # Retirement has a bounded pass. A detached payload remains collectible
    # when that budget expires before its physical removal.
    outcomes += tuple(collection.collect(tmp_path))
    assert not any(outcome.status == 'failed' for outcome in outcomes), outcomes
    assert not list((tmp_path / 'work').glob('runtime-prune-*'))
    if after_failure == 'retry':
        assert not stale.exists()
    elif after_failure == 'replacement':
        assert (stale / 'package.bin').read_bytes() == b'an unrelated replacement'
        assert (tmp_path / 'preserved-original' / 'package.bin').read_bytes() == b'1.0'
        assert any(outcome.status == 'changed' for outcome in outcomes)
    else:
        assert (stale / 'package.bin').read_bytes() == b'1.0'
    if after_failure in {'new-selection', 'new-selection-delayed'}:
        assert not current.exists(), 'the newly unselected runtime has no remaining users'
    else:
        assert (current / 'package.bin').read_bytes() == b'2.0'
    if after_failure == 'reselection':
        # The cancelled plan is not lost: the next pass plans it again.
        assert any(item.status == 'removed' for item in collect_runtime_artifacts(tmp_path))
        assert not stale.exists()
        assert (current / 'package.bin').read_bytes() == b'2.0'


def test_repeated_busy_retirement_reuses_its_existing_job(tmp_path, monkeypatch):
    monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
    current, first, busy = [runtime(tmp_path, name) for name in ('3.0', '1.0', '2.0')]
    select_current(current)
    rename = Path.rename

    def fail_busy(path, target):
        if path == busy:
            raise PermissionError('runtime still has an open directory handle')
        return rename(path, target)

    with monkeypatch.context() as fault:
        fault.setattr(Path, 'rename', fail_busy)
        assert gc_runtimes(current.parent, keep={current})
        original = set((tmp_path / 'work').glob('runtime-prune-*'))
        assert len(original) == 1
        for _ in range(3):
            assert gc_runtimes(current.parent, keep={current})
            assert set((tmp_path / 'work').glob('runtime-prune-*')) == original
    assert not first.exists()
    assert busy.exists()
    assert any(item.status == 'removed' for item in collect_runtime_artifacts(tmp_path))
    assert not busy.exists()


def test_selection_is_checked_before_each_directory_move(tmp_path, monkeypatch):
    monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
    current, *unselected = [runtime(tmp_path, name) for name in ('3.0', '1.0', '2.0')]
    select_current(current)
    rename = Path.rename
    moved = []

    def select_between_moves(path, target):
        result = rename(path, target)
        if path in unselected and not moved:
            # The pass moves runtimes in the order the system lists them; select the one not reached yet.
            moved.append(path)
            select_current(next(other for other in unselected if other != path))
        return result

    monkeypatch.setattr(Path, 'rename', select_between_moves)
    assert gc_runtimes(current.parent, keep={current})
    first, = moved
    selected_later, = (other for other in unselected if other != first)
    assert not first.exists()
    assert (selected_later / 'package.bin').read_bytes() == selected_later.name.removeprefix('daecore-').encode()


def test_executor_without_parent_still_blocks_scheduled_runtime_removal(tmp_path, monkeypatch):
    from daecore.held_lock import acquire_held_lock

    monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
    stale = runtime(tmp_path, '1.0.gc-tmp')
    with acquire_held_lock(tmp_path / 'runtime-update.lock'):
        assert [item.status for item in collect_runtime_artifacts(tmp_path)] == ['deferred']
        assert (stale / 'package.bin').read_bytes() == b'1.0.gc-tmp'
    assert any(item.status == 'removed' for item in collect_runtime_artifacts(tmp_path))
    assert not stale.exists()


def test_retirement_finishes_when_the_source_root_has_disappeared(tmp_path, monkeypatch):
    monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
    stale = runtime(tmp_path, '1.0')
    rename = Path.rename

    def busy(path, target):
        if path == stale:
            raise PermissionError('source is still open')
        return rename(path, target)

    with monkeypatch.context() as fault:
        fault.setattr(Path, 'rename', busy)
        assert gc_runtimes(stale.parent, keep=set())
    # Move away the exact generated fixture root; preserve its bytes separately.
    stale.parent.rename(tmp_path / 'preserved-runtimes')
    assert any(item.status == 'removed' for item in collect_runtime_artifacts(tmp_path))
    assert not list((tmp_path / 'work').glob('runtime-prune-*'))
    assert (tmp_path / 'preserved-runtimes' / stale.name / 'package.bin').read_bytes() == b'1.0'


@pytest.mark.skipif(os.name != 'nt', reason='native Windows directory sharing')
def test_windows_reader_keeps_runtime_retirement_retryable(tmp_path, monkeypatch):
    import ctypes
    from ctypes import wintypes

    monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
    current, stale = [runtime(tmp_path, name) for name in ('2.0', '1.0')]
    select_current(current)
    kernel = ctypes.WinDLL('kernel32', use_last_error=True)
    create = kernel.CreateFileW
    create.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, ctypes.c_void_p,
                       wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE]
    create.restype = wintypes.HANDLE
    close = kernel.CloseHandle
    close.argtypes = [wintypes.HANDLE]
    close.restype = wintypes.BOOL
    handle = create(str(stale), 0x80000000, 3, None, 3, 0x02000000, None)
    assert handle != ctypes.c_void_p(-1).value, ctypes.get_last_error()
    try:
        assert gc_runtimes(current.parent, keep={current})
        assert (stale / 'package.bin').read_bytes() == b'1.0'
        assert list((tmp_path / 'work').glob('runtime-prune-*'))
    finally:
        assert close(handle)
    assert any(item.status == 'removed' for item in collect_runtime_artifacts(tmp_path))
    assert not stale.exists()
    assert (current / 'package.bin').read_bytes() == b'2.0'


def test_quick_maintenance_pass_retires_the_runtime_an_update_left_busy(tmp_path, monkeypatch):
    from daecore.artifact_cleanup import incremental_cleanup_owners
    from daecore.storage.janitor import collect_released_work

    monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
    current, predecessor = [runtime(tmp_path, name) for name in ('2.0', '1.0')]
    select_current(current)
    rename = Path.rename

    def still_exiting(path, target):
        if path == predecessor:
            raise PermissionError('[WinError 32] the old daemon is still exiting')
        return rename(path, target)

    with monkeypatch.context() as fault:
        fault.setattr(Path, 'rename', still_exiting)
        assert any('still exiting' in note for note in gc_runtimes(current.parent, keep={current}))
    # Status shows a retained plan's reason, so the blocker must be in it.
    assert ['the old daemon is still exiting' in outcome.reason
            for outcome in collection.collect(tmp_path)] == [True]
    assert predecessor.exists()

    report = collect_released_work(tmp_path, owner_collections=incremental_cleanup_owners(tmp_path))
    assert not report['errors']
    assert not predecessor.exists()
    assert (current / 'package.bin').read_bytes() == b'2.0'


@pytest.mark.parametrize(('requested', 'serving', 'outcome', 'stale', 'lost'), [
    ('auto', 'cpu.r4', 'cpu', False, 'vulkan'),
    ('auto', 'cpu.r4', 'cpu', True, None),  # a repeated test did not finish, and its download may be here
    ('auto', 'cpu.r4', 'unstable', False, None),
    ('auto', 'cpu.r4', 'refused', False, None),
    ('auto', 'vulkan.r1', 'cpu', False, None),
    ('cpu', 'cpu.r4', 'cpu', False, None),  # a device chosen by name can be a short experiment
])
def test_the_daily_cleanup_gives_up_packages_only_of_a_gpu_that_lost(tmp_path, monkeypatch, requested, serving, outcome,
                                                                     stale, lost):
    from daecore import package_install
    from daecore.artifact_cleanup import artifact_cleanup_owners
    from daecore.held_lock import acquire_held_lock
    from daecore.inference import profile
    from tests._helpers.gpu_timing import gpu_timing

    monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
    profile.write_activation(
        requested_mode=requested, requested_source='auto' if requested == 'auto' else 'explicit',
        profile=profile.get_profile(serving), runtime_target=None, onnx_runtime_version='1.24.4',
        selection_reason='test', verification_detail='test', home=tmp_path)
    profile.write_speed_check(gpu_timing(outcome, 'cpu', stale=stale), tmp_path)
    asked = []
    monkeypatch.setattr(package_install, 'collect_package_cache',
                        lambda home, *, lost_mode=None: asked.append(lost_mode) or ())
    collect = dict(artifact_cleanup_owners(tmp_path))[tmp_path / 'runtime' / package_install.PACKAGE_CACHE_NAME]
    collect()
    # Another device change may be installing the same packages now.
    with acquire_held_lock(update_ownership.update_lock_path(tmp_path), purpose='test'):
        collect()
    assert asked == [lost, None]


def test_runtime_collection_preserves_legacy_residue_without_process_ownership(tmp_path):
    residue = tmp_path / 'runtime' / 'daecore-0.8.gc-tmp'
    residue.mkdir(parents=True)
    (residue / 'leftover').write_text('x', encoding='utf-8')

    assert any('no tracked process-use protocol' in note for note in gc_runtimes(residue.parent, keep=set()))
    assert (residue / 'leftover').read_text() == 'x'
