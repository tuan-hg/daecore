"""Built-in repair recipes and feature-owned adapter bindings."""
from __future__ import annotations

import dataclasses
import hashlib
import json
import os
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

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
    RepairInvocation,
    RepairRegistry,
    StepAdapter,
    VerifierAdapter,
)
from daecore.operations.contract import Authority
from daecore.operations.registry import REPAIR_OPERATION_TYPES, descriptor_for

_PRESENTATIONS = {
    "runtime.current-pointer.repair": RepairPresentation(
        "Repair the active runtime pointer",
        "Restore the package-owned pointer to an installed runtime.",
        (
            "Validate the installed runtime targets.",
            "Atomically select the current valid target.",
            "Re-read the pointer independently.",
        ),
        "Only the active runtime pointer changes; stored data is untouched.",
        "A failed verification leaves the finding open and blocks the work.",
    ),
    "daemon.pidfile.recover": RepairPresentation(
        "Recover the service identity file",
        "Restore the missing identity file for a running local service.",
        (
            "Confirm the running service identity.",
            "Write the package-owned identity file atomically.",
            "Verify it against the live service.",
        ),
        "Only local service metadata changes.",
        "Ambiguous service identity blocks the repair without replacing the service.",
    ),
    "daemon.stale-runtime.replace": RepairPresentation(
        "Replace the stale background service",
        "Restart the local service under the current Daecore runtime.",
        (
            "Confirm the stale runtime identity.",
            "Stop and replace the local service.",
            "Verify the new service identity and health response.",
        ),
        "The local Daecore service is briefly unavailable during replacement.",
        "If verification fails, the work remains blocked for operator review.",
    ),
    "host.sentinel-orphans.repair": RepairPresentation(
        "Repair orphaned host integration blocks",
        "Remove or isolate package-owned sentinel fragments that lost their owner.",
        (
            "Re-check each sentinel ownership boundary.",
            "Apply only the precomputed package-owned edits.",
            "Verify every affected host file independently.",
        ),
        "Obsolete package-owned fragments may be removed; custom content is preserved.",
        "Stable backups allow each edited file to be restored if verification fails.",
    ),
    "host.templates.refresh": RepairPresentation(
        "Refresh host integration templates",
        "Bring package-owned agent-host templates to the current Daecore contract.",
        (
            "Re-check template ownership and drift.",
            "Write current package-owned blocks without replacing custom content.",
            "Verify the resulting host configuration.",
        ),
        "Managed host configuration changes; unrelated custom content remains intact.",
        "Stable backups preserve the previous managed files for recovery.",
    ),
    "models.prepare": RepairPresentation(
        "Prepare the release model bundles",
        "Download, verify, and functionally probe the release model artifacts.",
        (
            "Validate the release-fixed model identities.",
            "Download and verify only the missing registered artifacts.",
            "Run one minimal inference probe per prepared role.",
        ),
        "May use the network, several gigabytes of disk, and significant compute time.",
        "Incomplete artifacts remain non-serving and the finding stays open.",
    ),
    "models.accelerator.promote": RepairPresentation(
        "Promote an accelerated runtime",
        "Install and select the supported accelerated inference runtime.",
        (
            "Detect the supported accelerator route.",
            "Install the registered runtime target.",
            "Verify the provider before selecting the target.",
        ),
        "May download large packages and briefly replace the local Daecore service.",
        "The prior runtime remains available unless independent verification passes.",
    ),
    "storage.plaintext-residue.purge": RepairPresentation(
        "Remove unsupported plaintext residue",
        "Delete only residue proven to duplicate encrypted authoritative state.",
        (
            "Re-prove the encrypted authoritative copy.",
            "Remove the exact registered plaintext residue.",
            "Repeat the independent residue census.",
        ),
        "Plaintext duplicate files are permanently deleted after proof.",
        "No deletion occurs unless the encrypted copy is independently verified.",
    ),
    "monitoring.breach.acknowledge": RepairPresentation(
        "Acknowledge the active integrity breach",
        "Start a new verified chain segment after reviewing the recorded breach.",
        (
            "Re-read the active breach and encrypted assurance history.",
            "Write a durable chain anchor and acknowledgement.",
            "Clear the refusal sentinel only after both records are durable.",
        ),
        "This accepts the current store as the new trust baseline; it does not repair lost data.",
        "A failed write leaves the refusal sentinel active and recall remains blocked.",
    ),
}

_GREEN_FINDING_STATES = frozenset({"OK", "SKIP", "INFO"})


def _normalize(value: Any) -> Any:
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return _normalize(dataclasses.asdict(value))
    if isinstance(value, Mapping):
        return {
            str(key): _normalize(child)
            for key, child in sorted(value.items(), key=lambda item: str(item[0]))
        }
    if isinstance(value, set | frozenset):
        return sorted((_normalize(child) for child in value), key=repr)
    if isinstance(value, list | tuple):
        return [_normalize(child) for child in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, BaseException):
        return type(value).__name__
    if value is None or isinstance(value, str | int | float | bool):
        return value
    return type(value).__name__


def _digest(value: Any) -> str:
    encoded = json.dumps(
        _normalize(value),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _workspace_id(scope_ref: str) -> str | None:
    if scope_ref.startswith("workspace:"):
        return scope_ref.removeprefix("workspace:")
    if scope_ref.startswith("ws-"):
        return scope_ref
    return None


def _scope_root(scope_ref: str) -> Path:
    workspace_id = _workspace_id(scope_ref)
    if workspace_id is None:
        from daecore.paths import home

        return home()
    from daecore.workspace.registry import load_registry

    entry = load_registry().get(workspace_id)
    if entry is None:
        raise RuntimeError("repair workspace scope is no longer registered")
    return Path(entry.root_path).resolve()


def _repair_context(invocation: RepairInvocation, *, with_config: bool = False):
    from daecore.assurance.repair.actions.contracts import RemediationContext

    root = _scope_root(invocation.scope_ref)
    config = None
    if with_config:
        from daecore.config.loader import load_config

        config = load_config(repo_root=root if _workspace_id(invocation.scope_ref) else None)
    return RemediationContext(project_root=root, yes=True, dry_run=False, config=config)


def _finding_facts(finding) -> dict[str, Any]:
    return {
        "name": getattr(finding, "name", None),
        "status": getattr(finding, "status", None),
        "message": getattr(finding, "message", None),
        "detail": getattr(finding, "detail", None),
        "payload": getattr(finding, "payload", None),
    }


def _finding_fingerprint(finding_fn: Callable[[RepairInvocation], Any]):
    def fingerprint(invocation: RepairInvocation) -> str:
        return _digest(_finding_facts(finding_fn(invocation)))

    return fingerprint


def _finding_probe(finding_fn: Callable[[RepairInvocation], Any]):
    def probe(invocation: RepairInvocation) -> StepObservation:
        finding = finding_fn(invocation)
        return (
            StepObservation.APPLIED
            if getattr(finding, "status", None) in _GREEN_FINDING_STATES
            else StepObservation.NOT_APPLIED
        )

    return probe


def _finding_verifier(
    finding_fn: Callable[[RepairInvocation], Any],
    *,
    pass_reason: str,
    fail_reason: str,
):
    def verify(invocation: RepairInvocation) -> VerificationResult:
        try:
            finding = finding_fn(invocation)
        except Exception:
            return VerificationResult(
                VerificationVerdict.INCONCLUSIVE,
                _digest("finding-verifier-unavailable"),
                "verifier_unavailable",
            )
        facts = _finding_facts(finding)
        passed = getattr(finding, "status", None) in _GREEN_FINDING_STATES
        return VerificationResult(
            VerificationVerdict.PASS if passed else VerificationVerdict.FAIL,
            _digest(facts),
            pass_reason if passed else fail_reason,
        )

    return verify


def _require_outcome(outcome) -> None:
    if getattr(outcome, "status", None) in {"fixed", "noop"}:
        return
    raise RuntimeError("registered repair adapter did not complete")


def _runtime_pointer_finding(_invocation: RepairInvocation):
    from daecore.assurance.repair.probes.runtime import _check_runtime_current

    return _check_runtime_current()


def _runtime_pointer_apply(invocation: RepairInvocation) -> None:
    from daecore.assurance.repair.actions.runtime import _remediate_repair_runtime_current

    _require_outcome(_remediate_repair_runtime_current(_repair_context(invocation)))


def _daemon_pidfile_finding(_invocation: RepairInvocation):
    from daecore.assurance.repair.probes.daemon import (
        _capture_daemon_snapshot,
        _daemon_pidfile_finding,
    )

    return _daemon_pidfile_finding(_capture_daemon_snapshot())


def _daemon_pidfile_apply(invocation: RepairInvocation) -> None:
    from daecore.assurance.repair.actions.daemon import _remediate_daemon_pidfile

    _require_outcome(_remediate_daemon_pidfile(_repair_context(invocation)))


def _daemon_runtime_finding(_invocation: RepairInvocation):
    from daecore.assurance.repair.probes.daemon import (
        _capture_daemon_snapshot,
        _daemon_http_health_finding,
    )

    return _daemon_http_health_finding(_capture_daemon_snapshot())


def _daemon_runtime_apply(invocation: RepairInvocation) -> None:
    from daecore.assurance.repair.actions.daemon import (
        _remediate_daemon_health_stale_fp,
    )

    _require_outcome(_remediate_daemon_health_stale_fp(_repair_context(invocation)))


def _host_target(invocation: RepairInvocation):
    from daecore.assurance.repair.probes.contracts import WorkspaceTarget

    root = _scope_root(invocation.scope_ref)
    workspace_id = _workspace_id(invocation.scope_ref)
    return WorkspaceTarget(root, root.name if workspace_id else None, workspace_id)


def _worst_finding(findings, *, ok_name: str, ok_detail: str):
    """Collapse component probe findings into one honest composite.

    The worst status carries (fail-closed loudness), but when several
    components are actionable every message survives in the composite —
    ranking picks the alarm level, never which faults the operator gets to
    see: the optional classifier's ACTIVATION must not hide a missing
    required embedder."""
    from daecore.assurance.repair.probes.contracts import probe_status_rank
    from daecore.assurance.repair.probes.findings import ProbeFinding

    actionable = [
        finding for finding in findings if finding.status not in _GREEN_FINDING_STATES
    ]
    if not actionable:
        return ProbeFinding(ok_name, "OK", ok_detail)
    worst = max(actionable, key=lambda finding: probe_status_rank(finding.status))
    if len(actionable) == 1:
        return worst
    message = "; ".join(
        f"{finding.name}: {finding.message}" for finding in actionable
    )
    return ProbeFinding(worst.name, worst.status, message, payload=worst.payload)


def _host_template_finding(invocation: RepairInvocation):
    from daecore.assurance.repair.probes.setup import _check_host_templates

    return _worst_finding(
        tuple(_check_host_templates()),
        ok_name="host-templates",
        ok_detail="host templates converged",
    )


def _host_template_apply(invocation: RepairInvocation) -> None:
    from daecore.assurance.repair.actions.setup import _remediate_setup_drift

    _require_outcome(
        _remediate_setup_drift(_repair_context(invocation, with_config=True))
    )


def _host_sentinel_finding(invocation: RepairInvocation):
    from daecore.assurance.repair.probes.findings import ProbeFinding
    from daecore.setup.sentinel_drift import (
        SentinelFixAction,
        collect_setup_sentinel_issues,
    )

    issues = tuple(collect_setup_sentinel_issues(_scope_root(invocation.scope_ref)))
    if not issues:
        return ProbeFinding("host-templates", "OK", "sentinel ownership converged")
    blocked = sum(issue.action is SentinelFixAction.BLOCK for issue in issues)
    return ProbeFinding(
        "host-templates",
        "FAIL" if blocked else "WARN",
        "sentinel ownership requires repair",
        payload={
            "blocked": blocked,
            "repairable": len(issues) - blocked,
            "actions": sorted(issue.action.value for issue in issues),
        },
    )


def _host_sentinel_apply(invocation: RepairInvocation) -> None:
    from daecore.assurance.repair.actions.setup import (
        _remediate_setup_sentinel_orphans,
    )

    _require_outcome(
        _remediate_setup_sentinel_orphans(
            _repair_context(invocation, with_config=True)
        )
    )


def _models_finding(invocation: RepairInvocation):
    """Composite delivery finding: per-role bundles plus cache accounting.

    The cache arm carries the staging and collection-blocker evidence the
    verbose report owes alongside the per-role byte verdicts. A green cache
    arm (OK, or the documented-normal INFO blocker state) is appended as
    evidence rather than joined into the alarm ranking, so constrained
    collection can neither fail Doctor on a healthy install nor route
    ``--fix`` into a model download that cannot release another runtime's
    lease; an uninspectable cache stays an actionable arm.
    """
    from daecore.assurance.repair.probes.findings import ProbeFinding
    from daecore.assurance.repair.probes.inference import (
        _check_classifier_cache,
        _check_embedder_cache,
        _check_model_cache,
        _check_reranker_cache,
    )

    config = _repair_context(invocation, with_config=True).config
    cache = _check_model_cache()
    members = [
        _check_embedder_cache(config),
        _check_reranker_cache(config),
        _check_classifier_cache(config),
    ]
    if cache.status not in _GREEN_FINDING_STATES:
        members.append(cache)
    composite = _worst_finding(
        tuple(members),
        ok_name="models",
        ok_detail="release model bundles verified",
    )
    if cache.status in _GREEN_FINDING_STATES:
        return ProbeFinding(
            composite.name,
            composite.status,
            f"{composite.message} · model-cache: {cache.message}",
            payload=composite.payload,
        )
    return composite


def _models_prepare_apply(invocation: RepairInvocation) -> None:
    context = _repair_context(invocation, with_config=True)
    from daecore.inference.model.prepare import PREPARE_FAILED, prepare_models

    result = prepare_models(context.config)
    if result.state == PREPARE_FAILED:
        failed = "; ".join(
            outcome.detail
            for outcome in result.roles
            if outcome.state == PREPARE_FAILED
        )
        raise RuntimeError(f"model preparation failed: {failed}")


def _gpu_state(_invocation: RepairInvocation):
    from daecore.daemon import runtime
    from daecore.inference import profile as execution_profile
    from daecore.inference.accelerator import (
        choose_runtime_install,
        detect_accelerator_status,
        runtime_install_plan,
    )

    status = detect_accelerator_status()
    plan = choose_runtime_install(status)
    active = execution_profile.active_profile()
    state_needs_rewrite = bool(
        active.provenance != 'record'
        or (
            active.record is not None
            and (
                active.record.acceleration_unfinished is not None
                or active.record.suspect is not None
            )
        )
    )
    if plan is None and state_needs_rewrite:
        requested = (
            active.record.requested_mode
            if active.record is not None
            else 'auto'
        )
        selected = execution_profile.resolve_requested(requested).profile
        plan = runtime_install_plan(selected.mode)
    target = runtime.current_target()
    return status, plan, target, state_needs_rewrite


def _gpu_fingerprint(invocation: RepairInvocation) -> str:
    status, plan, target, state_needs_rewrite = _gpu_state(invocation)
    return _digest({
        "status": status,
        "plan": plan,
        "target": target,
        "state_needs_rewrite": state_needs_rewrite,
    })


def _gpu_probe(invocation: RepairInvocation) -> StepObservation:
    _status, plan, target, state_needs_rewrite = _gpu_state(invocation)
    if state_needs_rewrite:
        return StepObservation.NOT_APPLIED
    if plan is None:
        # The resolver says the installed runtime already realizes the
        # recorded/requested profile. This includes an intentional CPU profile;
        # "some GPU provider exists" is not the operating contract.
        return StepObservation.APPLIED
    if target is None:
        return StepObservation.NOT_APPLIED
    python = target / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    from daecore.inference.accelerator import verify_runtime_provider

    verified, _detail = verify_runtime_provider(plan, python_executable=str(python))
    return StepObservation.APPLIED if verified else StepObservation.NOT_APPLIED


def _gpu_apply(invocation: RepairInvocation) -> None:
    status, plan, _target, _state_needs_rewrite = _gpu_state(invocation)
    if plan is None:
        return
    from daecore.assurance.repair.actions.runtime import _apply_gpu_runtime_plan

    _require_outcome(
        _apply_gpu_runtime_plan(
            _repair_context(invocation),
            plan,
            status=status,
        )
    )


def _gpu_verify(invocation: RepairInvocation) -> VerificationResult:
    try:
        observation = _gpu_probe(invocation)
    except Exception:
        observation = StepObservation.AMBIGUOUS
    passed = observation is StepObservation.APPLIED
    return VerificationResult(
        VerificationVerdict.PASS
        if passed
        else VerificationVerdict.INCONCLUSIVE
        if observation is StepObservation.AMBIGUOUS
        else VerificationVerdict.FAIL,
        _digest({"gpu_observation": observation.value}),
        "accelerator_runtime_verified" if passed else "accelerator_runtime_unverified",
    )


def _plaintext_finding(invocation: RepairInvocation):
    from daecore.assurance.repair.probes.storage import _check_plaintext_at_rest

    return _check_plaintext_at_rest(
        _repair_context(invocation, with_config=True).config
    )


def _plaintext_apply(invocation: RepairInvocation) -> None:
    from daecore.assurance.repair.actions.storage import _remediate_plaintext_residue

    _require_outcome(
        _remediate_plaintext_residue(
            _repair_context(invocation, with_config=True)
        )
    )


def _breach_state(invocation: RepairInvocation):
    from daecore.assurance.access import open_assurance_authority
    from daecore.assurance.integrity.breach import BreachWatcher

    root = _scope_root(invocation.scope_ref)
    watcher = BreachWatcher(root)
    with open_assurance_authority(home_dir=root) as authority:
        return watcher.current_state(), authority.ledger.has_active_breach()


def _breach_fingerprint(invocation: RepairInvocation) -> str:
    state, ledger_active = _breach_state(invocation)
    return _digest(
        {
            "active": state.active,
            "kind": state.kind,
            "stream": state.stream,
            "row_index": state.row_index,
            "detected_at": state.detected_at,
            "ledger_active": ledger_active,
        }
    )


def _breach_probe(invocation: RepairInvocation) -> StepObservation:
    state, ledger_active = _breach_state(invocation)
    return (
        StepObservation.NOT_APPLIED
        if state.active or ledger_active
        else StepObservation.APPLIED
    )


def _breach_apply(invocation: RepairInvocation) -> None:
    from daecore.assurance.access import open_assurance_authority
    from daecore.assurance.integrity.breach import BreachWatcher

    root = _scope_root(invocation.scope_ref)
    with open_assurance_authority(home_dir=root) as authority:
        BreachWatcher(root).acknowledge_assurance(ledger=authority.ledger)


def _breach_verify(invocation: RepairInvocation) -> VerificationResult:
    try:
        observation = _breach_probe(invocation)
    except Exception:
        observation = StepObservation.AMBIGUOUS
    passed = observation is StepObservation.APPLIED
    return VerificationResult(
        VerificationVerdict.PASS
        if passed
        else VerificationVerdict.INCONCLUSIVE
        if observation is StepObservation.AMBIGUOUS
        else VerificationVerdict.FAIL,
        _digest({"breach_observation": observation.value}),
        "breach_acknowledgement_verified"
        if passed
        else "breach_acknowledgement_unverified",
    )


@dataclass(frozen=True, slots=True)
class _AdapterSpec:
    fingerprint: Callable[[RepairInvocation], str]
    probe: Callable[[RepairInvocation], StepObservation]
    apply: Callable[[RepairInvocation], None]
    verify: Callable[[RepairInvocation], VerificationResult]


def _finding_adapters(
    finding_fn,
    apply,
    *,
    pass_reason: str,
    fail_reason: str,
) -> _AdapterSpec:
    return _AdapterSpec(
        _finding_fingerprint(finding_fn),
        _finding_probe(finding_fn),
        apply,
        _finding_verifier(
            finding_fn,
            pass_reason=pass_reason,
            fail_reason=fail_reason,
        ),
    )


def _automatic_safety(*, pointer_swap: bool = False) -> RepairSafety:
    return RepairSafety(
        package_owned=True,
        deterministic=True,
        local_only=True,
        bounded=True,
        max_duration_seconds=5.0,
        max_disk_mb=1,
        crash_safe=True,
        independent_verification=True,
        leaves_non_green=True,
        bounded_pointer_swap=pointer_swap,
    )


def _consent_safety(
    *,
    duration: float,
    disk_mb: int,
    deletes_content: bool = False,
    network_access: bool = False,
    process_termination: bool = False,
    changes_policy: bool = False,
) -> RepairSafety:
    return RepairSafety(
        package_owned=True,
        deterministic=True,
        local_only=not network_access,
        bounded=True,
        max_duration_seconds=duration,
        max_disk_mb=disk_mb,
        crash_safe=True,
        independent_verification=True,
        leaves_non_green=True,
        deletes_content=deletes_content,
        network_access=network_access,
        process_termination=process_termination,
        changes_policy=changes_policy,
    )


def _binding(
    *,
    recipe_id: str,
    owner: str,
    health_id: str,
    issue_namespace: str,
    reason_codes: frozenset[str],
    classification: RepairClassification,
    safety: RepairSafety,
    step_id: str,
    adapters: _AdapterSpec,
    max_attempts: int,
) -> RepairBinding:
    operation_type = REPAIR_OPERATION_TYPES[recipe_id]
    descriptor = descriptor_for(operation_type)
    if descriptor is None:
        raise RuntimeError(f"built-in repair operation is missing: {operation_type}")
    precondition_id = f"{recipe_id}.precondition"
    step_adapter_id = f"{recipe_id}.step"
    verifier_id = f"{recipe_id}.verifier"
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
        recipe_id=recipe_id,
        owner=owner,
        predicate=FindingPredicate(health_id, issue_namespace, reason_codes),
        operation_type=operation_type,
        authorities=descriptor.authorities,
        classification=classification,
        safety=safety,
        precondition_adapter_id=precondition_id,
        steps=(step,),
        recovery=RepairRecovery.RESUME_OR_BLOCK,
        recovery_owner="assurance.repair-engine",
        max_attempts=max_attempts,
        verifier_id=verifier_id,
        presentation=_PRESENTATIONS[recipe_id],
    )
    return RepairBinding(
        recipe,
        PreconditionAdapter(precondition_id, adapters.fingerprint),
        {step_id: StepAdapter(step_adapter_id, adapters.probe, adapters.apply)},
        VerifierAdapter(verifier_id, adapters.verify),
    )


def build_builtin_repair_registry() -> RepairRegistry:
    """Return the complete package registry; construction validates every link."""
    automatic = RepairClassification.AUTOMATIC_SAFE
    consent = RepairClassification.CONSENT_REQUIRED
    bindings = (
        _binding(
            recipe_id="runtime.current-pointer.repair",
            owner="daecore.daemon.runtime",
            health_id="runtime.configuration.health",
            issue_namespace="runtime.configuration",
            reason_codes=frozenset({"runtime_pointer_broken"}),
            classification=automatic,
            safety=_automatic_safety(pointer_swap=True),
            step_id="flip-current",
            adapters=_finding_adapters(
                _runtime_pointer_finding,
                _runtime_pointer_apply,
                pass_reason="runtime_pointer_verified",
                fail_reason="runtime_pointer_unverified",
            ),
            max_attempts=3,
        ),
        _binding(
            recipe_id="daemon.pidfile.recover",
            owner="daecore.daemon",
            health_id="background.services.health",
            issue_namespace="background.services",
            reason_codes=frozenset({"daemon_pidfile_missing"}),
            classification=automatic,
            safety=_automatic_safety(),
            step_id="write-pidfile",
            adapters=_finding_adapters(
                _daemon_pidfile_finding,
                _daemon_pidfile_apply,
                pass_reason="daemon_pidfile_verified",
                fail_reason="daemon_pidfile_unverified",
            ),
            max_attempts=3,
        ),
        _binding(
            recipe_id="daemon.stale-runtime.replace",
            owner="daecore.daemon",
            health_id="background.services.health",
            issue_namespace="background.services",
            reason_codes=frozenset({"daemon_runtime_stale"}),
            classification=consent,
            safety=_consent_safety(
                duration=90.0,
                disk_mb=16,
                process_termination=True,
            ),
            step_id="replace-daemon",
            adapters=_finding_adapters(
                _daemon_runtime_finding,
                _daemon_runtime_apply,
                pass_reason="daemon_runtime_verified",
                fail_reason="daemon_runtime_unverified",
            ),
            max_attempts=2,
        ),
        _binding(
            recipe_id="host.sentinel-orphans.repair",
            owner="daecore.setup",
            health_id="host.integrations.health",
            issue_namespace="host.integrations",
            reason_codes=frozenset({"host_sentinel_orphaned"}),
            classification=consent,
            safety=_consent_safety(
                duration=90.0,
                disk_mb=16,
                deletes_content=True,
            ),
            step_id="repair-sentinels",
            adapters=_finding_adapters(
                _host_sentinel_finding,
                _host_sentinel_apply,
                pass_reason="host_sentinels_verified",
                fail_reason="host_sentinels_unverified",
            ),
            max_attempts=2,
        ),
        _binding(
            recipe_id="host.templates.refresh",
            owner="daecore.setup",
            health_id="host.integrations.health",
            issue_namespace="host.integrations",
            reason_codes=frozenset({"host_template_drift"}),
            classification=consent,
            safety=_consent_safety(duration=90.0, disk_mb=16),
            step_id="refresh-templates",
            adapters=_finding_adapters(
                _host_template_finding,
                _host_template_apply,
                pass_reason="host_templates_verified",
                fail_reason="host_templates_unverified",
            ),
            max_attempts=2,
        ),
        _binding(
            recipe_id="models.prepare",
            owner="daecore.inference",
            health_id="models.inference.health",
            issue_namespace="models.inference",
            # The inventory provider's actual missing-model verdicts, so the
            # recipe is reachable from real findings: a required embedder or
            # reranker bundle that is absent, and an applicable classifier
            # that never staged.
            reason_codes=frozenset(
                {"required_model_missing", "classifier_model_unavailable"}
            ),
            classification=consent,
            safety=_consent_safety(
                duration=3600.0,
                disk_mb=4096,
                network_access=True,
            ),
            step_id="prepare-models",
            adapters=_finding_adapters(
                _models_finding,
                _models_prepare_apply,
                pass_reason="model_bundles_verified",
                fail_reason="model_bundles_unverified",
            ),
            max_attempts=2,
        ),
        _binding(
            recipe_id="models.accelerator.promote",
            owner="daecore.inference",
            health_id="models.acceleration.health",
            issue_namespace="models.acceleration",
            reason_codes=frozenset(
                {
                    "runtime_provider_unavailable",
                    "runtime_provider_shadowed",
                    "runtime_provider_execution_failed",
                    "acceleration_not_active",
                    "profile_activation_unfinished",
                    "profile_suspect_degraded",
                    "profile_state_invalid",
                }
            ),
            classification=consent,
            safety=_consent_safety(
                duration=3600.0,
                disk_mb=8192,
                network_access=True,
                process_termination=True,
            ),
            step_id="promote-runtime",
            adapters=_AdapterSpec(
                _gpu_fingerprint,
                _gpu_probe,
                _gpu_apply,
                _gpu_verify,
            ),
            max_attempts=2,
        ),
        _binding(
            recipe_id="storage.plaintext-residue.purge",
            owner="daecore.storage",
            health_id="storage.encryption.health",
            issue_namespace="storage.encryption",
            reason_codes=frozenset({"plaintext_residue_detected"}),
            classification=consent,
            safety=_consent_safety(
                duration=60.0,
                disk_mb=1,
                deletes_content=True,
            ),
            step_id="purge-residue",
            adapters=_finding_adapters(
                _plaintext_finding,
                _plaintext_apply,
                pass_reason="plaintext_residue_verified",
                fail_reason="plaintext_residue_unverified",
            ),
            max_attempts=2,
        ),
        _binding(
            recipe_id="monitoring.breach.acknowledge",
            owner="daecore.assurance",
            health_id="monitoring.repair.health",
            issue_namespace="monitoring.repair",
            reason_codes=frozenset({"breach_active"}),
            classification=consent,
            safety=_consent_safety(
                duration=30.0,
                disk_mb=1,
                changes_policy=True,
            ),
            step_id="acknowledge-breach",
            adapters=_AdapterSpec(
                _breach_fingerprint,
                _breach_probe,
                _breach_apply,
                _breach_verify,
            ),
            max_attempts=2,
        ),
    )
    return RepairRegistry(bindings)


__all__ = ["build_builtin_repair_registry"]
