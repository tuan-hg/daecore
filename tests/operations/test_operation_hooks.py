"""Operations reaches the daemon side only through the hooks its process installed: the barriers reader that
admission reads, the recovery adapters and the event log."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from daecore.daemon import operation_hooks
from daecore.lifecycle_gate import MaintenanceDecision
from daecore.operations import barriers, recovery, trace
from daecore.operations.admission import admit_operation, admit_recovery_operation
from daecore.operations.contract import Initiator
from daecore.operations.errors import OperationRefusedError
from daecore.operations.recovery_contracts import OperationRecoveryError, OperationRecoveryRequest

_SRC = Path(__file__).resolve().parents[2] / 'src'
# Live work that changes data, work safe during maintenance, and work with an offline recovery contract.
_MUST_RESPECT = 'daecore.cli.sync.manual'
_SAFE = 'daecore.cli.reports.sources'
_RECOVERABLE = 'daecore.cli.store.relocate.apply'


@pytest.fixture
def no_reader(monkeypatch):
    """A process that skipped the installation."""
    monkeypatch.setattr(barriers, 'installed', lambda: None)


def test_work_that_must_respect_maintenance_is_refused_without_the_reader(isolated_control: Path, no_reader):
    with pytest.raises(OperationRefusedError) as refused:
        admit_operation(_MUST_RESPECT, initiator=Initiator.CLI)

    assert refused.value.refusal.code == 'operation.barriers_unavailable'


def test_work_safe_during_maintenance_needs_no_reader(isolated_control: Path, no_reader):
    context = admit_operation(_SAFE, initiator=Initiator.CLI)
    try:
        assert context.active
    finally:
        context.close()


def test_recovery_is_refused_before_any_record_is_read_without_the_reader(isolated_control: Path, no_reader):
    with pytest.raises(OperationRefusedError) as refused:
        admit_recovery_operation(_RECOVERABLE, expected_correlation_id='lineage')

    assert refused.value.refusal.code == 'operation.barriers_unavailable'


class _FencedInstallation:
    """An installation an update holds offline; nothing else stands in the way."""

    def fence(self):
        return MaintenanceDecision(active=True, operation='daecore.cli.update', retryable=True, reason='updating')

    def maintenance_status(self):
        return SimpleNamespace(active=True, integrity='ok', recovery_required=False, action=None)

    def interrupted_uninstall(self):
        return None

    def recover_maintenance(self, *, wait_for_update_recovery):
        return None

    def recovery_records(self):
        return None, None


def test_admission_refuses_from_the_installed_readers_answers(isolated_control: Path, monkeypatch):
    monkeypatch.setattr(barriers, 'installed', _FencedInstallation)

    with pytest.raises(OperationRefusedError) as refused:
        admit_operation(_MUST_RESPECT, initiator=Initiator.CLI)

    refusal = refused.value.refusal
    assert (refusal.code, refusal.blocked_by, refusal.reason) == (
        'operation.maintenance_active', 'daecore.cli.update', 'updating')
    assert refusal.recovery_action == 'retry after the active maintenance owner finishes'


def test_the_daemon_reader_finds_no_barrier_in_a_fresh_home(isolated_control: Path):
    operation_hooks.install()
    reader = barriers.installed()

    assert reader.fence() is None
    assert reader.interrupted_uninstall() is None
    assert reader.recover_maintenance(wait_for_update_recovery=False) is None
    assert reader.recovery_records() == (None, None)
    assert reader.maintenance_status().active is False


def test_update_is_still_admitted_behind_a_finished_uninstall(isolated_control: Path):
    """An installation that a keep-memory uninstall blocks can still update, so a release that lifts the
    block can reach it; only an interrupted uninstall stops an update."""
    from daecore.daemon.uninstall_barrier import RecoveryStatus, inspect_uninstall_transaction
    from daecore.daemon.uninstall_transaction import (
        commit_uninstall_transaction,
        complete_uninstall_transaction,
    )
    from daecore.operations.registry import UPDATE_OPERATION_TYPE
    from tests.setup.test_install_liveness import staged_uninstall

    operation_hooks.install()
    record = staged_uninstall()
    commit_uninstall_transaction(record)
    complete_uninstall_transaction(record.transaction_id, disposition='uninstalled')
    assert inspect_uninstall_transaction().status is RecoveryStatus.UNINSTALLED

    context = admit_operation(UPDATE_OPERATION_TYPE, initiator=Initiator.CLI)
    try:
        assert context.active
    finally:
        context.close()


def test_recovery_finds_an_adapter_only_through_the_installed_finder(request):
    asked = []
    owner = SimpleNamespace(completion_work_home=lambda: 'where the owner keeps its work',
                            release_verified_work=lambda *_args: None)

    def find(operation_type, journal_kind):
        asked.append((operation_type, journal_kind))
        return (lambda: owner) if journal_kind == 'home-relocation-v2' else None

    recovery.install_adapters(find)
    request.addfinalizer(operation_hooks.install)

    assert recovery.recovery_work_home(_RECOVERABLE, 'home-relocation-v2', 'home') == 'where the owner keeps its work'
    assert recovery.recovery_work_home(_RECOVERABLE, 'unknown-v1', 'home') == 'home'
    assert recovery.recovery_work_releaser(_RECOVERABLE, 'home-relocation-v2') is owner.release_verified_work
    assert recovery.recovery_work_releaser(_RECOVERABLE, 'unknown-v1') is None
    assert asked == [(_RECOVERABLE, kind) for kind in ('home-relocation-v2', 'unknown-v1') * 2]


@pytest.mark.parametrize('failure', [ImportError, AttributeError])
def test_an_owner_whose_adapter_cannot_be_loaded_is_refused_as_unloadable(request, failure):
    def load():
        raise failure('the owner module changed')

    recovery.install_adapters(lambda _operation_type, _journal_kind: load)
    request.addfinalizer(operation_hooks.install)
    journal = OperationRecoveryRequest(
        operation_type=_RECOVERABLE, journal_kind='home-relocation-v2', journal_id='journal-1',
        manifest_hash='a' * 64, manifest_phase='prepared', frozen_identity_sha256='b' * 64)

    with pytest.raises(OperationRecoveryError, match='cannot be loaded'):
        recovery.inspect_operation_recovery(None, journal)
    with pytest.raises(OperationRecoveryError, match='cannot be loaded'):
        recovery.operation_recovery_config(
            operation_type=_RECOVERABLE, journal_kind='home-relocation-v2', journal_id='journal-1')


def test_a_refusal_reaches_the_installed_event_log(isolated_control: Path, no_reader, request):
    logged = []
    trace.install_event_log(lambda kind, level, **fields: logged.append((kind, level, fields['refusal_code'])))
    request.addfinalizer(operation_hooks.install)

    with pytest.raises(OperationRefusedError):
        admit_operation(_MUST_RESPECT, initiator=Initiator.CLI)

    assert logged == [('operation.refused', 'warn', 'operation.barriers_unavailable')]


_FRESH_PROCESS = """
import json
from daecore.operations import recovery
from daecore.operations.admission import admit_operation
from daecore.operations.contract import Initiator
from daecore.operations.errors import OperationRefusedError
from daecore.operations.recovery_contracts import OperationRecoveryError
result = {{}}
try:
    admit_operation({operation!r}, initiator=Initiator.CLI).close()
    result['admitted'] = True
except OperationRefusedError as exc:
    result['refused'] = exc.refusal.code
try:
    result['work home'] = recovery.recovery_work_home({operation_type!r}, {journal_kind!r}, 'home')
except OperationRecoveryError as exc:
    result['recovery'] = str(exc)
print(json.dumps(result))
"""


def test_a_process_that_installs_nothing_admits_no_guarded_work_and_recovers_nothing(isolated_control: Path):
    # Nothing a process imports installs the hooks for it: only its entry does. The refusal's event is dropped.
    code = _FRESH_PROCESS.format(
        operation=_MUST_RESPECT, operation_type=_RECOVERABLE, journal_kind='home-relocation-v2')
    probe = subprocess.run(
        [sys.executable, '-c', code], capture_output=True, text=True, timeout=120, check=False,
        env={**os.environ, 'PYTHONPATH': str(_SRC)},
    )

    assert probe.returncode == 0, probe.stderr
    assert json.loads(probe.stdout.strip().splitlines()[-1]) == {
        'refused': 'operation.barriers_unavailable',
        'recovery': 'this process installed no operation recovery adapters',
    }
