"""Journal-lineage continuation adapter for idempotent offline operations."""

from __future__ import annotations

import hashlib
import json
from typing import Any

from daecore.daemon.maintenance.identity import capture_installation_identity
from daecore.daemon.maintenance.verification import installation_identity_sha256

_CLASSIFIER_JOURNAL_KIND = "classifier-restamp-v1"


class _ClassifierContinuationAdapter:
    """Finish and re-observe one journal-bound classifier transition."""

    @staticmethod
    def inspect(config: Any, request):
        from daecore.operations.recovery_contracts import (
            OperationRecoveryError,
            OperationRecoveryPlan,
        )

        if request.journal_kind != _CLASSIFIER_JOURNAL_KIND:
            raise OperationRecoveryError(
                'continuation recovery lineage is invalid'
            )
        del config
        lineage = {
            'schema_version': 1,
            'operation_type': request.operation_type,
            'journal_kind': request.journal_kind,
            'journal_id': request.journal_id,
            'continuation': 'classifier-transition',
        }
        artifact_sha256 = hashlib.sha256(json.dumps(
            lineage,
            sort_keys=True,
            separators=(',', ':'),
            ensure_ascii=True,
        ).encode('ascii')).hexdigest()
        return OperationRecoveryPlan(
            request=request,
            disposition='roll_forward',
            resume_phase='cutover',
            expected_identity_sha256=None,
            artifact_sha256=artifact_sha256,
            reason=(
                'the journal names one idempotent classifier transition; '
                'recovery finishes it and then re-observes both anchors'
            ),
            verification_mode='post_commit_reobservation',
        )

    @staticmethod
    def apply(
        config: Any,
        plan,
        *,
        operation_context,
        recovery_fence,
    ) -> None:
        from daecore.operations.recovery_contracts import OperationRecoveryError

        if operation_context.descriptor.operation_type != plan.request.operation_type:
            raise OperationRecoveryError(
                'continuation recovery context belongs to another operation'
            )
        from daecore.daemon.classifier_transition import recover_classifier_transition

        try:
            recover_classifier_transition(
                config,
                plan.request.journal_id,
                fence=recovery_fence,
            )
        except Exception as exc:
            raise OperationRecoveryError(
                f'classifier transition recovery failed: {exc}'
            ) from exc

    @staticmethod
    def verify(config: Any, plan):
        from daecore.daemon.maintenance.verification import (
            operation_evidence_sha256,
        )
        from daecore.memory.reclassification import owed_classifier_transition
        from daecore.operations.recovery_contracts import (
            OperationRecoveryError,
            OperationRecoveryVerification,
        )

        if owed_classifier_transition(config) is not None:
            raise OperationRecoveryError(
                'classifier transition remains owed after recovery'
            )
        identity = capture_installation_identity(config)
        identity_sha256 = installation_identity_sha256(identity)
        evidence = operation_evidence_sha256({
            'schema_version': 1,
            'journal_id': plan.request.journal_id,
            'plan_sha256': plan.evidence_sha256,
            'outcome': 'classifier-transition-converged',
            'identity_sha256': identity_sha256,
        })
        return OperationRecoveryVerification(identity_sha256, evidence)

    @staticmethod
    def finalize(config: Any, plan, *, operation_context) -> None:
        del config, plan, operation_context
        return None


ATTESTED_CONTINUATION_RECOVERY_ADAPTER = _ClassifierContinuationAdapter()


__all__ = [
    'ATTESTED_CONTINUATION_RECOVERY_ADAPTER',
]
