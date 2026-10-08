"""The one automatic repair Daecore can prove safe without consent."""

from __future__ import annotations

import hashlib
import json

from daecore.assurance.repair.contracts import (
    FindingPredicate,
    RepairRecipe,
    RepairSafety,
    RepairStep,
    StepObservation,
    VerificationResult,
    VerificationVerdict,
)
from daecore.assurance.repair.registry import (
    PreconditionAdapter,
    RepairBinding,
    RepairInvocation,
    RepairRegistry,
    StepAdapter,
    VerifierAdapter,
)
from daecore.operations.contract import Authority
from daecore.operations.registry import REPAIR_OPERATION_TYPES, descriptor_for

_RECIPE_ID = "runtime.current-pointer.repair"


def _finding(_invocation: RepairInvocation):
    from daecore.daemon import runtime

    health = runtime.health()
    if health.state == runtime.RuntimeState.BROKEN:
        target = health.current_target
        condition = 'target missing' if target is None or not target.exists() else 'runtime incomplete'
        message = f'pointer -> {target} ({condition})'
        if health.has_repair_target:
            message += '; repair target available'
        status = 'FAIL'
    elif health.current_target is None:
        status = 'OK'
        message = 'managed runtime not configured -- the CLI runs its installed package directly'
    else:
        status = 'OK'
        message = f'pointer -> {health.current_target}'
    # Preserve the existing evidence identity. The retired generic finding's
    # workspace fields never participated in this recipe or its digest.
    return {'name': 'runtime-current', 'status': status, 'message': message,
            'detail': None, 'payload': None}


def _finding_digest(invocation: RepairInvocation) -> str:
    return _digest(_finding(invocation))


def _digest(material: dict) -> str:
    return hashlib.sha256(
        json.dumps(
            material,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
        ).encode("utf-8")
    ).hexdigest()


def _probe(invocation: RepairInvocation) -> StepObservation:
    return (
        StepObservation.APPLIED
        if _finding(invocation)['status'] == 'OK'
        else StepObservation.NOT_APPLIED
    )


def _apply(invocation: RepairInvocation) -> None:
    from daecore.daemon import runtime

    target = runtime.find_repair_target()
    if target is None:
        raise RuntimeError('no valid managed runtime target exists; run daecore update')
    runtime.flip_to(target)


def _verify(invocation: RepairInvocation) -> VerificationResult:
    try:
        finding = _finding(invocation)
        applied = finding['status'] == 'OK'
        digest = _digest(finding)
    except Exception:  # noqa: BLE001 - an unavailable verifier is inconclusive, never a pass
        return VerificationResult(
            VerificationVerdict.INCONCLUSIVE,
            hashlib.sha256(b"runtime-pointer-verifier-unavailable").hexdigest(),
            "verifier_unavailable",
        )
    return VerificationResult(
        VerificationVerdict.PASS if applied else VerificationVerdict.FAIL,
        digest,
        "runtime_pointer_verified" if applied else "runtime_pointer_unverified",
    )


def build_builtin_repair_registry() -> RepairRegistry:
    """Return the closed registry containing only the safe pointer repair."""
    operation_type = REPAIR_OPERATION_TYPES[_RECIPE_ID]
    descriptor = descriptor_for(operation_type)
    if descriptor is None:
        raise RuntimeError(f"built-in repair operation is missing: {operation_type}")

    precondition_id = f"{_RECIPE_ID}.precondition"
    step_adapter_id = f"{_RECIPE_ID}.step"
    verifier_id = f"{_RECIPE_ID}.verifier"
    step_id = "flip-current"
    step = RepairStep(
        step_id=step_id,
        adapter_id=step_adapter_id,
        authorities=tuple(
            claim
            for claim in descriptor.authorities
            if claim.authority is not Authority.CANONICAL_STORE
        ),
        commit_boundary=True,
        replay_guarded=True,
    )
    recipe = RepairRecipe(
        recipe_id=_RECIPE_ID,
        owner="daecore.daemon.runtime",
        predicate=FindingPredicate(
            "runtime.configuration.health",
            "runtime.configuration",
            frozenset({"runtime_pointer_broken"}),
        ),
        operation_type=operation_type,
        authorities=descriptor.authorities,
        safety=RepairSafety.automatic_pointer_swap(),
        precondition_adapter_id=precondition_id,
        steps=(step,),
        recovery_owner="assurance.repair-engine",
        max_attempts=3,
        verifier_id=verifier_id,
    )
    return RepairRegistry(
        (
            RepairBinding(
                recipe,
                PreconditionAdapter(precondition_id, _finding_digest),
                {step_id: StepAdapter(step_adapter_id, _probe, _apply)},
                VerifierAdapter(verifier_id, _verify),
            ),
        )
    )


__all__ = ["build_builtin_repair_registry"]
