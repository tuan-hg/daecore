"""A coordination lock that fails during an update names the operator's repair, never a retry."""
from __future__ import annotations

import errno
import json

import pytest

from daecore._exclusive_lock import ExecutionQueueLockError, OperationAdmissionLockError
from daecore.daemon import fence as fence_module
from daecore.daemon.maintenance.status import read_maintenance_status
from daecore.daemon.update import convergence as update_convergence
from daecore.daemon.update import journal as update_journal
from daecore.daemon.update import transaction
from tests.daemon.test_update_transaction import installation as _installation_fixture

installation = _installation_fixture


@pytest.mark.parametrize('stage', ['preparation', 'pause'])
def test_a_failed_lock_before_maintenance_names_the_operators_repair(installation, monkeypatch, stage):
    fault = OperationAdmissionLockError.from_fault('operation admission lock', OSError(errno.EACCES, 'denied'))

    def refuse(*_args, **_kwargs):
        if stage == 'preparation':
            raise fault  # A runtime-verification probe hands the fault back as itself.
        raise fence_module.MaintenanceFenceError(f'offline maintenance entry failed: {fault}') from fault

    if stage == 'preparation':
        monkeypatch.setattr('daecore.inference.accelerator.ensure_runtime_provider', refuse)
    else:
        monkeypatch.setattr(fence_module, 'enter_offline_maintenance', refuse)
    transaction._execute(installation.payload, installation.directory)
    result = json.loads((installation.directory / 'result.json').read_text())
    assert result['status'] == 'failed'
    assert result['detail'] == {
        'preparation': f'update preparation failed before maintenance: {fault}',
        'pause': f'Daecore could not be paused safely: it {str(fault).removeprefix("Daecore ")}',
    }[stage]
    # Every screen that shows the detail shows the repair, and no default repair claims to cure a failed lock.
    assert result['detail'].endswith(f'{fault.action}.') and 'repair' not in result
    assert not read_maintenance_status().active
    assert not update_journal.active_path().exists()


def test_a_lock_fault_during_the_update_shows_its_repair_and_writes_no_crash_log(installation, monkeypatch, capsys):
    fault = ExecutionQueueLockError('native', errno.EACCES, 5)

    def fail(*_args, **_kwargs):
        raise RuntimeError('model preparation failed') from fault

    monkeypatch.setattr(update_convergence, 'converge', fail)
    transaction._execute(installation.payload, installation.directory)
    lines = [line.strip() for line in capsys.readouterr().out.splitlines()]
    assert any(line.endswith(fault.problem) for line in lines)
    assert f'fix: {fault.action}' in lines
    assert not (installation.home / 'cli-crash.log').exists()
    assert json.loads((installation.directory / 'result.json').read_text())['status'] == 'failed-restored'
