"""Admission reads the installation barriers only through the reader its process installed."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from daecore.daemon import admission_barriers
from daecore.lifecycle_gate import MaintenanceDecision
from daecore.operations import barriers
from daecore.operations.admission import admit_operation, admit_recovery_operation
from daecore.operations.contract import Initiator
from daecore.operations.errors import OperationRefusedError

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
    admission_barriers.install()
    reader = barriers.installed()

    assert reader.fence() is None
    assert reader.interrupted_uninstall() is None
    assert reader.recover_maintenance(wait_for_update_recovery=False) is None
    assert reader.recovery_records() == (None, None)
    assert reader.maintenance_status().active is False


_FRESH_PROCESS = """
import json
from daecore.operations.admission import admit_operation
from daecore.operations.contract import Initiator
from daecore.operations.errors import OperationRefusedError
try:
    admit_operation({operation!r}, initiator=Initiator.CLI).close()
    print(json.dumps({{'admitted': True}}))
except OperationRefusedError as exc:
    print(json.dumps({{'refused': exc.refusal.code}}))
"""


def test_a_process_that_installs_nothing_admits_no_guarded_work(isolated_control: Path):
    # Nothing a process imports installs the reader for it: only its entry does.
    probe = subprocess.run(
        [sys.executable, '-c', _FRESH_PROCESS.format(operation=_MUST_RESPECT)],
        capture_output=True, text=True, timeout=120, check=False,
        env={**os.environ, 'PYTHONPATH': str(_SRC)},
    )

    assert probe.returncode == 0, probe.stderr
    assert json.loads(probe.stdout.strip().splitlines()[-1]) == {'refused': 'operation.barriers_unavailable'}
