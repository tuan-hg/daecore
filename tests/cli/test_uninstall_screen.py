"""Uninstall's live row names the work that runs, never the step that just ended."""
from __future__ import annotations

import pytest

from tests._helpers.live_rows import note_row, row_now
from tests.cli.test_uninstall_bundle import (
    _make_home,
    _stub_key_deletion,
    _stub_stopped_daemon,
    _uninstall_args,
)


def _watch(monkeypatch) -> list[tuple[str, str | None]]:
    """The row shown as each step that can take long begins, in the order the steps run."""
    from daecore.daemon import activation, runtime
    from daecore.daemon.relocation import retirement
    from daecore.security import key_material
    from daecore.setup import (
        uninstall,
        uninstall_bundle_proof,
        uninstall_earlier,
        uninstall_home,
        uninstall_intent,
    )

    seen = []
    for owner, name in (
            (uninstall_earlier, 'earlier_uninstall'), (uninstall, 'build_uninstall_plan'),
            (key_material, 'plan_key_deletion'), (uninstall_bundle_proof, 'prove_bundle_adoptable'),
            (uninstall_home, 'revalidate_home_safety'), (activation, 'request_daemon_stop'),
            (retirement, 'remove_for_purge'), (uninstall, 'apply_uninstall'),
            (uninstall_home, 'reduce_home_to_bundle'), (uninstall_home, 'remove_bundle_payload'),
            (key_material, 'execute_key_deletion'), (uninstall_intent, 'verify_host_postimages')):
        note_row(monkeypatch, owner, name, seen)
    note_row(monkeypatch, runtime, 'remove_launcher_package', seen, returns=None)
    monkeypatch.setattr(runtime, 'can_remove_command_in_process', lambda: True)
    monkeypatch.setattr(runtime, 'recorded_seed_venv', lambda *_a: 'seed')
    monkeypatch.setattr(runtime, 'launcher_removal_command', lambda: 'pipx uninstall daecore')
    return seen


@pytest.fixture
def home(tmp_path, monkeypatch):
    home = _make_home(tmp_path)
    _stub_stopped_daemon(monkeypatch, home)
    _stub_key_deletion(monkeypatch, {'os-keychain:daecore.main': 'removed'})
    monkeypatch.setattr('daecore.security.key_material.credential_backend_available', lambda: True)
    return home


def _uninstall(tmp_path, *, purge: bool) -> int:
    from daecore.cli.commands import uninstall as uninstall_command

    return uninstall_command.cmd_uninstall(_uninstall_args(purge=purge, yes=True, tmp=tmp_path))


def test_each_row_names_the_work_that_keeps_your_memory(home, tmp_path, monkeypatch):
    seen = _watch(monkeypatch)

    assert _uninstall(tmp_path, purge=False) == 0

    assert seen == [
        ('earlier_uninstall', 'Checking for an unfinished uninstall'),
        ('build_uninstall_plan', 'Reading agent files'),
        ('prove_bundle_adoptable', 'Checking your memory'),
        ('earlier_uninstall', 'Checking that nothing changed'),
        ('revalidate_home_safety', 'Checking that nothing changed'),
        ('prove_bundle_adoptable', 'Checking that nothing changed'),
        ('request_daemon_stop', 'Stopping Daecore'),
        ('apply_uninstall', 'Disconnecting your agents'),
        ('reduce_home_to_bundle', 'Deleting the index, models and backups'),
        ('verify_host_postimages', 'Checking the result'),
        ('remove_launcher_package', 'Removing the daecore command'),
    ]


def test_each_row_names_the_work_of_a_purge(home, tmp_path, monkeypatch):
    seen = _watch(monkeypatch)

    assert _uninstall(tmp_path, purge=True) == 0

    assert seen == [
        ('earlier_uninstall', 'Checking for an unfinished uninstall'),
        ('build_uninstall_plan', 'Reading agent files'),
        ('plan_key_deletion', 'Checking what will be deleted'),
        ('earlier_uninstall', 'Checking that nothing changed'),
        ('revalidate_home_safety', 'Checking that nothing changed'),
        ('request_daemon_stop', 'Stopping Daecore'),
        ('remove_for_purge', 'Deleting old folders'),
        ('apply_uninstall', 'Disconnecting your agents'),
        ('reduce_home_to_bundle', 'Deleting the index, models and backups'),
        ('remove_bundle_payload', 'Deleting your memory'),
        ('execute_key_deletion', 'Deleting its encryption keys'),
        ('verify_host_postimages', 'Checking the result'),
        ('remove_launcher_package', 'Removing the daecore command'),
    ]


def test_a_runtime_this_process_deletes_gets_a_row_of_its_own(home, tmp_path, monkeypatch):
    """Without a launcher waiting, this process deletes the program files, thousands of them."""
    import shutil

    during = []
    remove = shutil.rmtree

    def noted(path, *args, **kwargs):
        if str(path).endswith('runtime'):
            during.append(row_now())
        return remove(path, *args, **kwargs)

    monkeypatch.setattr(shutil, 'rmtree', noted)

    assert _uninstall(tmp_path, purge=False) == 0

    assert during == ['Deleting the program files']


def test_a_wait_for_other_work_says_so(home, tmp_path, monkeypatch):
    """Uninstall waits up to 30 seconds for running Daecore commands, and nothing is being removed yet."""
    from daecore.operations import lease

    acquire, during = lease.acquire_operation_admission_lease, []

    def busy(*, on_wait=None, **options):
        on_wait()
        during.append(row_now())
        return acquire(on_wait=on_wait, **options)

    monkeypatch.setattr(lease, 'acquire_operation_admission_lease', busy)

    assert _uninstall(tmp_path, purge=False) == 0

    assert during == ['Waiting for active Daecore work to finish']


def test_finishing_an_interrupted_uninstall_shows_its_steps(home, tmp_path, monkeypatch):
    """The retry can do the whole removal before it plans anything, so its rows must move too."""
    from daecore.daemon import activation
    from daecore.setup import uninstall_execution, uninstall_home

    apply, crashes = uninstall_execution.execute_uninstall, [True]

    def crash_once(*args, **kwargs):
        if crashes.pop() if crashes else False:
            raise SystemExit(9)
        return apply(*args, **kwargs)

    monkeypatch.setattr(uninstall_execution, 'execute_uninstall', crash_once)
    with pytest.raises(SystemExit):
        _uninstall(tmp_path, purge=False)
    seen = []
    note_row(monkeypatch, activation, 'request_daemon_stop', seen)
    note_row(monkeypatch, uninstall_home, 'reduce_home_to_bundle', seen)

    _uninstall(tmp_path, purge=False)

    assert seen[:2] == [('request_daemon_stop', 'Stopping Daecore'),
                        ('reduce_home_to_bundle', 'Deleting the index, models and backups')]


def test_a_preview_never_names_work_it_does_not_do(home, tmp_path, monkeypatch):
    from daecore.cli.commands import uninstall as uninstall_command
    from daecore.setup import uninstall

    seen = []
    note_row(monkeypatch, uninstall, 'apply_uninstall', seen)

    assert uninstall_command.cmd_uninstall(_uninstall_args(purge=False, yes=False, tmp=tmp_path, dry_run=True)) == 0

    assert seen == [('apply_uninstall', 'Checking what would be removed')]

