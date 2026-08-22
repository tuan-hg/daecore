"""Journal-lineage continuation adapter for idempotent offline operations."""

from __future__ import annotations

import hashlib
import json
from typing import Any

from daecore.daemon.maintenance.identity import capture_installation_identity
from daecore.daemon.maintenance.verification import installation_identity_sha256

# Journal kinds whose interrupted partial state is a valid, servable store
# state: every mutation step is idempotent (rerunning the verb converges), or
# the mutation commits through a crash-safe backend journal/transaction. When
# no backend journal is pending, the journal-proven continuation after a
# dead-owner crash is roll-forward onto the CURRENT durable state: reopen
# under the attested identity, then converge by rerunning the named verb.
# SQLCipher mutations commit transactionally, so there is no backend replay
# journal. The daemon is stopped and admission is barred while the maintenance
# manifest exists, keeping the attested state stable until reopen.
_CONTINUATION_REASONS: dict[str, str] = {
    'classifier-restamp-v1': (
        'the owned-memory re-stamp commits as one store transaction and corpus '
        'facet rows commit in another, so each population is wholly old or '
        'new rather than half-written; rerunning `daecore memory reclassify '
        '--all` finishes any population still owed and publishes the later '
        'classifier anchors'
    ),
    'forget-snapshot-recovery-v1': (
        'the forget-snapshot restore commits atomically on the encrypted '
        'store; rerun '
        '`daecore store recover --from <snapshot>` if the restore did not '
        'complete'
    ),
}


class _AttestedContinuationAdapter:
    """Attest the durable committed state as the one proven continuation."""

    @staticmethod
    def inspect(config: Any, request):
        from daecore.operations.recovery import (
            OperationRecoveryError,
            OperationRecoveryPlan,
        )

        reason = _CONTINUATION_REASONS.get(request.journal_kind)
        if reason is None:
            raise OperationRecoveryError(
                'continuation recovery lineage is invalid'
            )
        try:
            identity = capture_installation_identity(config)
        except Exception as exc:
            raise OperationRecoveryError(
                'continuation recovery could not capture the installation '
                f'identity: {exc}'
            ) from exc
        lineage = {
            'schema_version': 1,
            'operation_type': request.operation_type,
            'journal_kind': request.journal_kind,
            'journal_id': request.journal_id,
            'continuation': 'idempotent-rerun',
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
            expected_identity_sha256=installation_identity_sha256(identity),
            artifact_sha256=artifact_sha256,
            reason=reason,
        )

    @staticmethod
    def apply(config: Any, plan, *, operation_context) -> None:
        from daecore.operations.recovery import OperationRecoveryError

        del config
        if operation_context.descriptor.operation_type != plan.request.operation_type:
            raise OperationRecoveryError(
                'continuation recovery context belongs to another operation'
            )
        # The durable SQLCipher transaction is already the continuation.

    @staticmethod
    def finalize(config: Any, plan, *, operation_context) -> None:
        del config, plan, operation_context
        return None


ATTESTED_CONTINUATION_RECOVERY_ADAPTER = _AttestedContinuationAdapter()


__all__ = [
    'ATTESTED_CONTINUATION_RECOVERY_ADAPTER',
]
