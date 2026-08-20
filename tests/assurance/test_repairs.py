from __future__ import annotations

from dataclasses import replace

import pytest


def _digest(value: str) -> str:
    import hashlib

    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _open_store(tmp_path):
    from daecore.storage.meta_store import open_meta_store

    return open_meta_store(tmp_path, b"r" * 32)


def _open_finding(
    ledger,
    *,
    issue_key: str = "runtime.configuration:global",
    occurrence_id: str = "occ-repair-1",
    health_id: str = "runtime.configuration.health",
    reason_code: str = "runtime_pointer_broken",
) -> None:
    from daecore.assurance.events import AssuranceEventType
    from daecore.operations.contract import Initiator
    from daecore.operations.registry import INTERNAL_OPERATION_TYPES
    from daecore.operations.runtime import operation_scope

    with operation_scope(
        INTERNAL_OPERATION_TYPES["canonical-store-mutation"],
        initiator=Initiator.INTERNAL,
    ):
        ledger.append(
            AssuranceEventType.FINDING_OPENED,
            {
                "issue_key": issue_key,
                "occurrence_id": occurrence_id,
                "health_id": health_id,
                "state": "open",
                "reason_code": reason_code,
                "evidence_digest": _digest("finding"),
            },
            correlation_id="corr-repair-finding",
        )


def _binding(
    state: dict[str, object],
    *,
    apply=None,
    probe=None,
    verify=None,
    rollback=None,
    max_attempts: int = 2,
    recovery=None,
):
    from daecore.assurance.repair.contracts import (
        FindingPredicate,
        RepairClassification,
        RepairPresentation,
        RepairRecipe,
        RepairRecovery,
        RepairSafety,
        RepairStep,
        StepObservation,
        VerificationResult,
        VerificationVerdict,
    )
    from daecore.assurance.repair.registry import (
        PreconditionAdapter,
        RepairBinding,
        StepAdapter,
        VerifierAdapter,
    )
    from daecore.operations.contract import Authority, AuthorityClaim, Effect
    from daecore.operations.registry import REPAIR_OPERATION_TYPES

    precondition_digest = _digest("precondition")

    def default_probe(_invocation):
        return (
            StepObservation.APPLIED
            if state.get("applied")
            else StepObservation.NOT_APPLIED
        )

    def default_apply(_invocation):
        state["applied"] = True

    def default_verify(_invocation):
        passed = bool(state.get("applied"))
        return VerificationResult(
            VerificationVerdict.PASS if passed else VerificationVerdict.FAIL,
            _digest(f"verified:{passed}"),
            "condition_repaired" if passed else "condition_persists",
        )

    def default_rollback(_invocation):
        state["applied"] = False

    recovery = recovery or RepairRecovery.RESUME_OR_BLOCK
    supports_rollback = recovery is RepairRecovery.ROLLBACK
    claims = (
        AuthorityClaim(Authority.CANONICAL_STORE, Effect.MUTATE),
        AuthorityClaim(Authority.RUNTIME, Effect.REPLACE),
    )
    step = RepairStep(
        step_id="flip-pointer",
        adapter_id="runtime.pointer.step",
        authorities=(AuthorityClaim(Authority.RUNTIME, Effect.REPLACE),),
        commit_boundary=True,
        replay_guarded=True,
        rollback_supported=supports_rollback,
    )
    recipe = RepairRecipe(
        recipe_id="runtime.current-pointer.repair",
        owner="daecore.daemon.runtime",
        predicate=FindingPredicate(
            health_id="runtime.configuration.health",
            issue_namespace="runtime.configuration",
            reason_codes=frozenset({"runtime_pointer_broken"}),
        ),
        operation_type=REPAIR_OPERATION_TYPES["runtime.current-pointer.repair"],
        authorities=claims,
        classification=RepairClassification.AUTOMATIC_SAFE,
        safety=RepairSafety.automatic_pointer_swap(),
        precondition_adapter_id="runtime.pointer.precondition",
        steps=(step,),
        recovery=recovery,
        recovery_owner="assurance.repair-engine",
        max_attempts=max_attempts,
        verifier_id="runtime.pointer.verifier",
        presentation=RepairPresentation(
            "Repair the active runtime pointer",
            "Restore the package-owned runtime pointer.",
            ("Select the valid target.", "Verify the selected target."),
            "Only the runtime pointer changes.",
            "Verification failure leaves the finding open.",
        ),
    )
    return RepairBinding(
        recipe=recipe,
        precondition=PreconditionAdapter(
            "runtime.pointer.precondition",
            lambda _invocation: precondition_digest,
        ),
        steps={
            step.step_id: StepAdapter(
                "runtime.pointer.step",
                probe or default_probe,
                apply or default_apply,
                (rollback or default_rollback) if supports_rollback else None,
            )
        },
        verifier=VerifierAdapter(
            "runtime.pointer.verifier",
            verify or default_verify,
        ),
    )


def test_builtin_recipe_catalog_and_operation_descriptors_are_closed_and_exact() -> None:
    from daecore.assurance.builtin import build_builtin_catalog
    from daecore.assurance.repair.builtin import build_builtin_repair_registry
    from daecore.operations.registry import REPAIR_OPERATION_TYPES, descriptor_for

    catalog = build_builtin_catalog()
    registry = build_builtin_repair_registry()

    assert set(registry.ids()) == set(catalog.recipe_ids) == set(REPAIR_OPERATION_TYPES)
    for recipe_id in registry.ids():
        recipe = registry.require(recipe_id).recipe
        descriptor = descriptor_for(recipe.operation_type)
        assert descriptor is not None
        assert descriptor.authorities == recipe.authorities
        assert descriptor.recovery_owner == recipe.recovery_owner


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("deletes_content", True),
        ("changes_consent", True),
        ("changes_permissions", True),
        ("changes_keys", True),
        ("changes_authentication", True),
        ("changes_policy", True),
        ("network_access", True),
        ("paid_action", True),
        ("unbounded_rebuild", True),
        ("process_termination", True),
        ("arbitrary_command", True),
        ("crash_safe", False),
        ("leaves_non_green", False),
    ],
)
def test_automatic_safe_classifier_fails_closed_on_forbidden_properties(
    field: str,
    value: bool,
) -> None:
    from daecore.assurance.repair.contracts import UnsafeAutomaticRecipeError
    from daecore.assurance.repair.registry import RepairRegistry

    binding = _binding({})
    unsafe = replace(
        binding.recipe,
        safety=replace(binding.recipe.safety, **{field: value}),
    )
    with pytest.raises(UnsafeAutomaticRecipeError):
        RepairRegistry((replace(binding, recipe=unsafe),))


def test_automatic_safe_classifier_rejects_unbounded_or_unapproved_authority() -> None:
    from daecore.assurance.repair.contracts import UnsafeAutomaticRecipeError
    from daecore.assurance.repair.registry import RepairRegistry
    from daecore.operations.contract import Authority, AuthorityClaim, Effect

    binding = _binding({})
    unsafe = replace(
        binding.recipe,
        authorities=(
            *binding.recipe.authorities,
            AuthorityClaim(Authority.KEY_MATERIAL, Effect.MUTATE),
        ),
    )
    with pytest.raises(UnsafeAutomaticRecipeError):
        RepairRegistry((replace(binding, recipe=unsafe),))


def test_crash_after_visible_mutation_resumes_from_probe_without_replaying(tmp_path) -> None:
    from daecore.assurance.repair.engine import RepairEngine, RepairSource
    from daecore.assurance.repair.registry import RepairRegistry

    class SimulatedProcessLoss(BaseException):
        pass

    state: dict[str, object] = {"calls": 0}

    def crash_after_apply(_invocation):
        state["calls"] = int(state["calls"]) + 1
        state["applied"] = True
        raise SimulatedProcessLoss

    store = _open_store(tmp_path)
    try:
        ledger = store.assurance_ledger()
        _open_finding(ledger)
        crash_binding = _binding(state, apply=crash_after_apply)
        engine = RepairEngine(ledger, RepairRegistry((crash_binding,)))
        work = engine.admit(
            "runtime.current-pointer.repair",
            issue_key="runtime.configuration:global",
            occurrence_id="occ-repair-1",
            scope_ref="global",
            source=RepairSource.MONITOR,
        )

        with pytest.raises(SimulatedProcessLoss):
            engine.run(work.work_id)
        assert engine.get(work.work_id).state == "step-started"
        assert state["calls"] == 1

        resumed = RepairEngine(
            ledger,
            RepairRegistry((_binding(state, apply=crash_after_apply),)),
        ).run(work.work_id)
        assert resumed.state == "verified"
        assert state["calls"] == 1
        assert ledger.findings()[0]["state"] == "open"
    finally:
        store.close()


def test_admission_interrupted_before_queueing_resumes_without_readmission(
    monkeypatch,
    tmp_path,
) -> None:
    from daecore.assurance.events import AssuranceEventType
    from daecore.assurance.repair.engine import RepairEngine, RepairSource
    from daecore.assurance.repair.registry import RepairRegistry

    class SimulatedProcessLoss(BaseException):
        pass

    state: dict[str, object] = {}
    store = _open_store(tmp_path)
    try:
        ledger = store.assurance_ledger()
        _open_finding(ledger)
        binding = _binding(state)
        engine = RepairEngine(ledger, RepairRegistry((binding,)))
        append = ledger.append

        def interrupt_queue(event_type, *args, **kwargs):
            if event_type is AssuranceEventType.REPAIR_QUEUED:
                raise SimulatedProcessLoss
            return append(event_type, *args, **kwargs)

        monkeypatch.setattr(ledger, "append", interrupt_queue)
        with pytest.raises(SimulatedProcessLoss):
            engine.admit(
                binding.recipe.recipe_id,
                issue_key="runtime.configuration:global",
                occurrence_id="occ-repair-1",
                scope_ref="global",
                source=RepairSource.MONITOR,
            )

        admitted = engine.list_work()[0]
        assert admitted.state == "admitted"

        monkeypatch.setattr(ledger, "append", append)
        resumed = RepairEngine(ledger, RepairRegistry((binding,))).run(
            admitted.work_id
        )
        assert resumed.state == "verified"
        assert state["applied"] is True
        assert sum(
            event.event_type is AssuranceEventType.REPAIR_ADMITTED
            for event in ledger.events()
        ) == 1
    finally:
        store.close()


def test_ambiguous_step_after_process_loss_blocks_instead_of_guessing(tmp_path) -> None:
    from daecore.assurance.repair.contracts import StepObservation
    from daecore.assurance.repair.engine import RepairEngine, RepairSource
    from daecore.assurance.repair.registry import RepairRegistry

    class SimulatedProcessLoss(BaseException):
        pass

    state: dict[str, object] = {}

    def crash(_invocation):
        raise SimulatedProcessLoss

    store = _open_store(tmp_path)
    try:
        ledger = store.assurance_ledger()
        _open_finding(ledger)
        engine = RepairEngine(ledger, RepairRegistry((_binding(state, apply=crash),)))
        work = engine.admit(
            "runtime.current-pointer.repair",
            issue_key="runtime.configuration:global",
            occurrence_id="occ-repair-1",
            scope_ref="global",
            source=RepairSource.MONITOR,
        )
        with pytest.raises(SimulatedProcessLoss):
            engine.run(work.work_id)

        ambiguous = _binding(
            state,
            probe=lambda _invocation: StepObservation.AMBIGUOUS,
        )
        blocked = RepairEngine(ledger, RepairRegistry((ambiguous,))).run(work.work_id)
        assert blocked.state == "blocked"
        assert blocked.reason_code == "step_state_ambiguous"
    finally:
        store.close()


def test_finite_attempts_open_the_circuit_without_false_success(tmp_path) -> None:
    from daecore.assurance.repair.contracts import StepObservation
    from daecore.assurance.repair.engine import RepairEngine, RepairSource
    from daecore.assurance.repair.registry import RepairRegistry

    state: dict[str, object] = {"calls": 0}

    def fail(_invocation):
        state["calls"] = int(state["calls"]) + 1
        raise RuntimeError("not persisted")

    binding = _binding(
        state,
        apply=fail,
        probe=lambda _invocation: StepObservation.NOT_APPLIED,
        max_attempts=2,
    )
    store = _open_store(tmp_path)
    try:
        ledger = store.assurance_ledger()
        _open_finding(ledger)
        engine = RepairEngine(ledger, RepairRegistry((binding,)))
        work = engine.admit(
            binding.recipe.recipe_id,
            issue_key="runtime.configuration:global",
            occurrence_id="occ-repair-1",
            scope_ref="global",
            source=RepairSource.MONITOR,
        )

        assert engine.run(work.work_id).state == "retrying"
        terminal = engine.run(work.work_id)
        assert terminal.state == "blocked"
        assert terminal.reason_code == "attempt_limit_reached"
        assert terminal.attempt == 2
        assert state["calls"] == 2
        assert not any(event.event_type.value == "repair.verified" for event in ledger.events())
    finally:
        store.close()


def test_verification_failure_rolls_back_in_reverse_and_never_resolves_finding(tmp_path) -> None:
    from daecore.assurance.repair.contracts import (
        RepairRecovery,
        VerificationResult,
        VerificationVerdict,
    )
    from daecore.assurance.repair.engine import RepairEngine, RepairSource
    from daecore.assurance.repair.registry import RepairRegistry

    state: dict[str, object] = {"calls": []}

    def apply(_invocation):
        state["applied"] = True
        state["calls"].append("apply")  # type: ignore[union-attr]

    def rollback(_invocation):
        state["applied"] = False
        state["calls"].append("rollback")  # type: ignore[union-attr]

    binding = _binding(
        state,
        apply=apply,
        rollback=rollback,
        recovery=RepairRecovery.ROLLBACK,
        max_attempts=1,
        verify=lambda _invocation: VerificationResult(
            VerificationVerdict.FAIL,
            _digest("failed-verification"),
            "condition_persists",
        ),
    )
    store = _open_store(tmp_path)
    try:
        ledger = store.assurance_ledger()
        _open_finding(ledger)
        engine = RepairEngine(ledger, RepairRegistry((binding,)))
        work = engine.admit(
            binding.recipe.recipe_id,
            issue_key="runtime.configuration:global",
            occurrence_id="occ-repair-1",
            scope_ref="global",
            source=RepairSource.MONITOR,
        )
        terminal = engine.run(work.work_id)

        assert terminal.state == "failed"
        assert state["calls"] == ["apply", "rollback"]
        assert state["applied"] is False
        assert ledger.findings()[0]["state"] == "open"
    finally:
        store.close()


def test_automatic_source_cannot_admit_consent_recipe_with_ledger_backed_refusal(tmp_path) -> None:
    from daecore.assurance.repair.contracts import RepairClassification
    from daecore.assurance.repair.engine import (
        RepairAdmissionRefused,
        RepairEngine,
        RepairSource,
    )
    from daecore.assurance.repair.registry import RepairRegistry

    binding = _binding({})
    binding = replace(
        binding,
        recipe=replace(
            binding.recipe,
            classification=RepairClassification.CONSENT_REQUIRED,
        ),
    )
    store = _open_store(tmp_path)
    try:
        ledger = store.assurance_ledger()
        _open_finding(ledger)
        engine = RepairEngine(ledger, RepairRegistry((binding,)))

        with pytest.raises(RepairAdmissionRefused) as exc_info:
            engine.admit(
                binding.recipe.recipe_id,
                issue_key="runtime.configuration:global",
                occurrence_id="occ-repair-1",
                scope_ref="global",
                source=RepairSource.MONITOR,
                consent=True,
            )
        assert exc_info.value.reason_code == "source_not_authorized"
        decision = ledger.events()[-1]
        assert decision.event_type.value == "decision.committed"
        assert decision.payload["decision_kind"] == "repair-admission"
        assert decision.payload["outcome"] == "refused"
        assert decision.payload["reason_code"] == "source_not_authorized"
    finally:
        store.close()


def test_recipe_operation_context_grants_only_declared_mutation_authority(tmp_path) -> None:
    from daecore.assurance.repair.contracts import StepObservation
    from daecore.assurance.repair.engine import RepairEngine, RepairSource
    from daecore.assurance.repair.registry import RepairRegistry
    from daecore.operations.context import require_operation_authority
    from daecore.operations.contract import Authority, Effect

    state: dict[str, object] = {}

    def apply(_invocation):
        require_operation_authority(Authority.RUNTIME, Effect.REPLACE)
        require_operation_authority(Authority.KEY_MATERIAL, Effect.MUTATE)
        state["applied"] = True

    binding = _binding(
        state,
        apply=apply,
        probe=lambda _invocation: StepObservation.NOT_APPLIED,
        max_attempts=1,
    )
    store = _open_store(tmp_path)
    try:
        ledger = store.assurance_ledger()
        _open_finding(ledger)
        engine = RepairEngine(ledger, RepairRegistry((binding,)))
        work = engine.admit(
            binding.recipe.recipe_id,
            issue_key="runtime.configuration:global",
            occurrence_id="occ-repair-1",
            scope_ref="global",
            source=RepairSource.MONITOR,
        )
        result = engine.run(work.work_id)
        assert result.state == "blocked"
        assert result.reason_code == "attempt_limit_reached"
        assert state.get("applied") is None
    finally:
        store.close()
