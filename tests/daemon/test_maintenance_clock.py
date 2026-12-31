"""The computer's clock can be set back while maintenance runs. Its record stays valid, and the work goes on."""
from __future__ import annotations

import json
import sys
from contextlib import ExitStack
from datetime import UTC, datetime, timedelta

import pytest

from daecore.daemon.maintenance.intent import begin_maintenance_intent
from daecore.daemon.maintenance.manifest import (
    MaintenanceManifestIntegrityError,
    adopt_maintenance_manifest,
    begin_maintenance_manifest,
    maintenance_manifest_path,
    read_maintenance_manifest,
    resume_adopted_maintenance,
    transition_maintenance_manifest,
)
from daecore.daemon.maintenance.records import MaintenancePhase
from daecore.operations.registry import policy_binding_for
from daecore.relay_support.protocol import canonical_sha256
from daecore.time_utils import format_time
from tests._helpers.clock import fixed_clock
from tests.daemon._recovery_support import (
    RESTORE_JOURNAL,
    RESTORE_OPERATION,
    adjudicated,
    crashed_fence,
    installation_identity,
    maintenance_lease,
)

NOON = datetime(2026, 12, 30, 12, tzinfo=UTC)


@pytest.fixture
def clock(isolated_control):
    """Set the clock to so many minutes after noon, for every maintenance module that reads it."""
    readers = [module for name, module in list(sys.modules.items())
               if name.startswith('daecore.daemon.maintenance.') and hasattr(module, 'utc_now')]
    with ExitStack() as settings:
        yield lambda minutes: settings.enter_context(fixed_clock(NOON + timedelta(minutes=minutes), *readers))


def test_each_step_goes_on_and_keeps_the_later_time(clock):
    clock(0)
    lease = maintenance_lease()
    try:
        record = begin_maintenance_manifest(
            lease=lease, intent=begin_maintenance_intent(lease=lease), operation_journal_kind='store-restore-v1',
            operation_journal_id=RESTORE_JOURNAL, daemon_was_running=True,
            operation_binding=policy_binding_for(RESTORE_OPERATION))
        for minutes, changed_at, phase, evidence in (
            (-5, 0, MaintenancePhase.FENCED, {'installation_identity': installation_identity('a')}),
            (3, 3, MaintenancePhase.CUTOVER, {}),
            (1, 3, MaintenancePhase.VERIFYING, {'installation_identity': installation_identity('b')}),
            (-5, 3, MaintenancePhase.REOPENING, {'verification_sha256': 'c' * 64}),
        ):
            clock(minutes)
            record = transition_maintenance_manifest(
                lease=lease, expected_manifest_hash=record.manifest_hash, target_phase=phase, **evidence)
            assert record.updated_at == format_time(NOON + timedelta(minutes=changed_at)), phase
    finally:
        lease.release()
    assert read_maintenance_manifest() == record


def test_a_recovery_takes_over_and_resumes(clock, monkeypatch):
    clock(0)
    intent, _record = crashed_fence()
    clock(-5)
    decision = adjudicated(monkeypatch, intent)
    lease = maintenance_lease()
    try:
        adopted = adopt_maintenance_manifest(lease=lease, decision=decision)
        resumed = resume_adopted_maintenance(lease=lease, expected_manifest_hash=adopted.manifest_hash,
                                             installation_identity=installation_identity())
    finally:
        lease.release()
    assert adopted.recovery_lineage[-1].adopted_at == adopted.updated_at == resumed.updated_at == format_time(NOON)
    assert read_maintenance_manifest() == resumed


def test_a_stored_record_with_its_times_out_of_order_is_still_refused(clock):
    clock(0)
    _intent, record = crashed_fence()
    fields = {**record.as_dict(), 'updated_at': format_time(NOON - timedelta(seconds=1))}
    del fields['manifest_hash']
    maintenance_manifest_path().write_text(json.dumps({**fields, 'manifest_hash': canonical_sha256(fields)}), 'utf-8')
    with pytest.raises(MaintenanceManifestIntegrityError, match='timestamps are invalid'):
        read_maintenance_manifest()
