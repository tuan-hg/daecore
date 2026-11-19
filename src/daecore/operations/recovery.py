"""Typed delegation to operation-owned maintenance recovery adapters.

The operations that own a recovery journal live in packages above this one, so this module names none of them.
Each process installs a way to find their adapters once at startup (``install_adapters``). A process that
installed none can recover nothing: every lookup here refuses.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from daecore.operations.context import OperationContext
from daecore.operations.recovery_contracts import (
    OperationRecoveryAdapter,
    OperationRecoveryError,
    OperationRecoveryPlan,
    OperationRecoveryRequest,
    OperationRecoveryVerification,
    operation_evidence_sha256,
)

#: Loads one owner's adapter. The owner's module is imported only when an interrupted operation needs recovery.
AdapterLoader = Callable[[], Any]
#: The loader for an operation type and journal kind, or None when this runtime has no owner for them.
AdapterFinder = Callable[[str, str], AdapterLoader | None]

_find_adapter: AdapterFinder | None = None


def install_adapters(find: AdapterFinder) -> None:
    """Install this process's way to find recovery adapters; every process entry does so once at startup."""
    global _find_adapter
    _find_adapter = find


def _loader(operation_type: str, journal_kind: str) -> AdapterLoader | None:
    if _find_adapter is None:
        raise OperationRecoveryError('this process installed no operation recovery adapters')
    return _find_adapter(operation_type, journal_kind)


def _adapter_for(request: OperationRecoveryRequest) -> OperationRecoveryAdapter:
    load = _loader(request.operation_type, request.journal_kind)
    if load is None:
        raise OperationRecoveryError(
            "the installed runtime has no recovery adapter for "
            f"{request.operation_type} ({request.journal_kind})"
        )
    try:
        return load()
    except (AttributeError, ImportError) as exc:
        raise OperationRecoveryError(
            "the operation recovery adapter cannot be loaded"
        ) from exc


def operation_recovery_config(
    *,
    operation_type: str,
    journal_kind: str,
    journal_id: str,
) -> Any | None:
    """Ask the owning recovery adapter for its identity config, when special."""
    load = _loader(operation_type, journal_kind)
    if load is None:
        return None
    try:
        adapter = load()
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
    if _loader(request.operation_type, request.journal_kind) is None:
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
    load = _loader(operation_type, journal_kind)
    if load is None:
        return None
    return getattr(load(), 'release_verified_work', None)


def recovery_work_home(operation_type: str, journal_kind: str, home):
    """Let a movable-home owner keep completion proof outside that home."""
    load = _loader(operation_type, journal_kind)
    if load is None:
        return home
    owner = getattr(load(), 'completion_work_home', None)
    return owner() if owner is not None else home


def _reinspect_exact_plan(
    config: Any,
    plan: OperationRecoveryPlan,
) -> OperationRecoveryAdapter:
    adapter = _adapter_for(plan.request)
    # A domain may reuse a fresh verification carried by this exact plan.
    # Both mutation boundaries still read and compare the durable evidence.
    reinspect = getattr(adapter, 'reinspect', None)
    current = reinspect(config, plan) if reinspect is not None else adapter.inspect(config, plan.request)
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
    "install_adapters",
    "operation_recovery_config",
    "operation_requires_journal_recovery",
    "recovery_work_releaser",
    "recovery_work_home",
    "verify_operation_recovery",
]
