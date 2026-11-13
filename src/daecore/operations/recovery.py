"""Typed delegation to operation-owned maintenance recovery adapters."""

from __future__ import annotations

import importlib
from typing import Any

from daecore.operations.context import OperationContext
from daecore.operations.recovery_contracts import (
    OperationRecoveryAdapter,
    OperationRecoveryError,
    OperationRecoveryPlan,
    OperationRecoveryRequest,
    OperationRecoveryVerification,
)

# The mapping selects domain-owned adapters without importing their heavy modules
# until an interrupted operation actually needs recovery. Snapshot-owning
# operations bind a bespoke rollback adapter.
# Home relocation freezes identity under a synthetic config. Its external
# operation record locates the unchanged source before recovery adjudicates.
_ADAPTER_SPECS: dict[tuple[str, str], tuple[str, str]] = {
    (
        'daecore.internal.runtime.update',
        'runtime-update-v1',
    ): ('daecore.daemon.update_transaction', 'UPDATE_RECOVERY_ADAPTER'),
    (
        "daecore.cli.store.restore",
        "store-restore-v1",
    ): ("daecore.backup.core", "STORE_RESTORE_RECOVERY_ADAPTER"),
    (
        "daecore.cli.store.relocate.apply",
        "home-relocation-v2",
    ): ("daecore.daemon.relocation.recovery", "HOME_RELOCATION_RECOVERY_ADAPTER"),
    (
        "daecore.internal.continuity.transfer.publication",
        "continuity-transfer-publication-v1",
    ): ("daecore.transfer.recovery", "TRANSFER_PUBLICATION_RECOVERY_ADAPTER"),
    # An interrupted resource-escalated refresh attests the current durable
    # index as its one proven continuation (the build kernel retains a
    # resumable candidate and never tears the serving pointer). Refresh writes
    # no generated-memory transaction, so its own thin attest-current adapter
    # owns this kind.
    (
        "daecore.cli.refresh.offline",
        "resource-escalated-refresh-v1",
    ): ("daecore.daemon.refresh_recovery", "RESOURCE_ESCALATED_REFRESH_RECOVERY_ADAPTER"),
}


def _adapter_for(request: OperationRecoveryRequest) -> OperationRecoveryAdapter:
    spec = _ADAPTER_SPECS.get((request.operation_type, request.journal_kind))
    if spec is None:
        raise OperationRecoveryError(
            "the installed runtime has no recovery adapter for "
            f"{request.operation_type} ({request.journal_kind})"
        )
    module_name, attribute = spec
    try:
        adapter = getattr(importlib.import_module(module_name), attribute)
    except (AttributeError, ImportError) as exc:
        raise OperationRecoveryError(
            "the operation recovery adapter cannot be loaded"
        ) from exc
    return adapter


def operation_recovery_config(
    *,
    operation_type: str,
    journal_kind: str,
    journal_id: str,
) -> Any | None:
    """Ask the owning recovery adapter for its identity config, when special."""
    spec = _ADAPTER_SPECS.get((operation_type, journal_kind))
    if spec is None:
        return None
    module_name, attribute = spec
    try:
        adapter = getattr(importlib.import_module(module_name), attribute)
    except (AttributeError, ImportError) as exc:
        raise OperationRecoveryError(
            "the operation recovery adapter cannot be loaded"
        ) from exc
    resolver = getattr(adapter, "recovery_config", None)
    if resolver is None:
        return None
    config = resolver(journal_id)
    if config is None:
        raise OperationRecoveryError(
            "the operation recovery adapter returned no identity config"
        )
    return config


def inspect_operation_recovery(
    config: Any,
    request: OperationRecoveryRequest,
) -> OperationRecoveryPlan:
    plan = _adapter_for(request).inspect(config, request)
    if not isinstance(plan, OperationRecoveryPlan) or plan.request != request:
        raise OperationRecoveryError(
            "the operation recovery adapter returned a mismatched plan"
        )
    return plan


def operation_requires_journal_recovery(
    request: OperationRecoveryRequest, *, selected_identity_sha256: str | None,
    recovery_started_fenced: bool, journal_recovery_started: bool,
) -> bool:
    """Let an owner veto identity shortcuts when it has uncaptured side effects.

    Store/index identity already covers the ordinary snapshot and publication
    owners. Relocation also changes external home settings; those must converge
    through its journal after cutover, even when the home bytes already match.
    """
    if (request.operation_type, request.journal_kind) not in _ADAPTER_SPECS:
        # An unknown owner may have changed authority outside the common
        # store/index identity. Equality is not evidence that its work is safe
        # to abandon; only an understood journal may authorize reopening.
        return True
    requires = getattr(_adapter_for(request), 'requires_journal_recovery', None)
    return requires is not None and requires(
        request, selected_identity_sha256=selected_identity_sha256,
        recovery_started_fenced=recovery_started_fenced,
        journal_recovery_started=journal_recovery_started,
    )


def recovery_work_releaser(operation_type: str, journal_kind: str):
    """Resolve a registered owner's cleanup without inventing recovery authority."""
    spec = _ADAPTER_SPECS.get((operation_type, journal_kind))
    if spec is None:
        return None
    adapter = getattr(importlib.import_module(spec[0]), spec[1])
    return getattr(adapter, 'release_verified_work', None)


def recovery_work_home(operation_type: str, journal_kind: str, home):
    """Let a movable-home owner keep completion proof outside that home."""
    spec = _ADAPTER_SPECS.get((operation_type, journal_kind))
    if spec is None:
        return home
    adapter = getattr(importlib.import_module(spec[0]), spec[1])
    owner = getattr(adapter, 'completion_work_home', None)
    return owner() if owner is not None else home


def _reinspect_exact_plan(
    config: Any,
    plan: OperationRecoveryPlan,
) -> OperationRecoveryAdapter:
    adapter = _adapter_for(plan.request)
    current = adapter.inspect(config, plan.request)
    if (
        not isinstance(current, OperationRecoveryPlan)
        or current.request != plan.request
        or current.evidence_sha256 != plan.evidence_sha256
    ):
        raise OperationRecoveryError(
            "operation recovery evidence changed after adjudication"
        )
    return adapter


def apply_operation_recovery(
    config: Any,
    plan: OperationRecoveryPlan,
    *,
    operation_context: OperationContext,
    recovery_fence: Any,
) -> None:
    adapter = _reinspect_exact_plan(config, plan)
    adapter.apply(
        config,
        plan,
        operation_context=operation_context,
        recovery_fence=recovery_fence,
    )


def finalize_operation_recovery(
    config: Any,
    plan: OperationRecoveryPlan,
    *,
    operation_context: OperationContext,
) -> None:
    adapter = _reinspect_exact_plan(config, plan)
    adapter.finalize(config, plan, operation_context=operation_context)


def verify_operation_recovery(
    config: Any,
    plan: OperationRecoveryPlan,
) -> OperationRecoveryVerification:
    """Re-observe a completed operation or bind its preselected identity."""
    adapter = _adapter_for(plan.request)
    if plan.verification_mode == "preselected":
        if plan.expected_identity_sha256 is None:
            raise OperationRecoveryError(
                "preselected recovery lost its expected identity"
            )
        from daecore.daemon.maintenance.verification import operation_evidence_sha256

        return OperationRecoveryVerification(
            plan.expected_identity_sha256,
            operation_evidence_sha256(plan.verification_evidence()),
        )
    verifier = getattr(adapter, "verify", None)
    if verifier is None:
        raise OperationRecoveryError(
            "post-commit recovery has no domain verifier"
        )
    result = verifier(config, plan)
    if not isinstance(result, OperationRecoveryVerification):
        raise OperationRecoveryError(
            "operation recovery verifier returned an invalid result"
        )
    return result


__all__ = [
    "apply_operation_recovery",
    "finalize_operation_recovery",
    "inspect_operation_recovery",
    "operation_recovery_config",
    "operation_requires_journal_recovery",
    "recovery_work_releaser",
    "recovery_work_home",
    "verify_operation_recovery",
]
