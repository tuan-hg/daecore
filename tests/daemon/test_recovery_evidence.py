"""Keep recovery evidence compatible when the writer and verifier share a definition."""
from __future__ import annotations

from dataclasses import replace

import pytest

from daecore.daemon.maintenance.decisions import (
    MaintenanceRecoveryAdjudicationError,
    RecoveryDecisionKind,
    validate_recovery_decision,
)
from daecore.daemon.maintenance.intent import begin_maintenance_intent
from daecore.daemon.maintenance.manifest import begin_maintenance_manifest
from daecore.daemon.maintenance.records import MaintenancePhase
from daecore.daemon.maintenance.verification import installation_identity_sha256
from daecore.operations.recovery_contracts import operation_evidence_sha256
from daecore.operations.registry import policy_binding_for
from tests.daemon._recovery_support import (
    RESTORE_OPERATION,
    adjudicated,
    crashed_fence,
    decision_for,
    maintenance_lease,
)

pytestmark = pytest.mark.usefixtures('isolated_control')


def _manifest_fields(intent, manifest):
    return {
        'schema_version': 1,
        'operation_type': manifest.operation_type,
        'intent_correlation_id': intent.correlation_id,
        'manifest_hash': manifest.manifest_hash,
        'operation_journal_kind': manifest.operation_journal_kind,
        'operation_journal_id': manifest.operation_journal_id,
    }


def test_intent_cleanup_expires_as_soon_as_the_manifest_exists():
    lease = maintenance_lease()
    try:
        intent = begin_maintenance_intent(lease=lease)
        clear = decision_for(intent)
        assert clear.kind is RecoveryDecisionKind.CLEAR_INTENT_ONLY
        assert clear.evidence_sha256 == operation_evidence_sha256({
            'schema_version': 1,
            'operation_type': intent.operation,
            'intent_correlation_id': intent.correlation_id,
            'intent_hash': intent.intent_hash,
            'disposition': 'clear-intent-only',
        })
        validate_recovery_decision(clear, intent=intent, manifest=None)
        manifest = begin_maintenance_manifest(
            lease=lease, intent=intent, operation_journal_kind='store-restore',
            operation_journal_id='restore-provisional', daemon_was_running=True,
            operation_binding=policy_binding_for(RESTORE_OPERATION),
        )
    finally:
        lease.release()

    with pytest.raises(MaintenanceRecoveryAdjudicationError, match='cannot clear'):
        validate_recovery_decision(clear, intent=intent, manifest=manifest)
    abort = decision_for(intent)
    assert abort.kind is RecoveryDecisionKind.ABORT_PROVISIONAL_ENTRY
    assert abort.evidence_sha256 == operation_evidence_sha256({
        **_manifest_fields(intent, manifest), 'disposition': 'abort-provisional-entry',
    })
    validate_recovery_decision(abort, intent=intent, manifest=manifest)
    with pytest.raises(MaintenanceRecoveryAdjudicationError, match='pre-frozen'):
        validate_recovery_decision(abort, intent=intent, manifest=replace(manifest, phase=MaintenancePhase.FENCED))


@pytest.mark.parametrize(('label', 'seed'), [('frozen', 'a'), ('selected', 'b')])
def test_identity_evidence_binds_the_current_manifest_and_exact_identity(monkeypatch, label, seed):
    intent, manifest = crashed_fence(phase=MaintenancePhase.VERIFYING)
    decision = adjudicated(monkeypatch, intent, seed=seed)
    assert decision.kind is RecoveryDecisionKind.SELECT_IDENTITY
    identity = manifest.selected_identity if label == 'selected' else manifest.frozen_identity
    digest = installation_identity_sha256(identity)
    assert decision.expected_identity_sha256 == digest
    assert decision.evidence_sha256 == decision.operation_verification_sha256 == operation_evidence_sha256({
        **_manifest_fields(intent, manifest), 'selected_identity': label, 'selected_identity_sha256': digest,
    })
    validate_recovery_decision(decision, intent=intent, manifest=manifest)
    changed = replace(manifest, operation_journal_id='different-journal')
    with pytest.raises(MaintenanceRecoveryAdjudicationError, match='no longer matches the operation journal'):
        validate_recovery_decision(decision, intent=intent, manifest=changed)
