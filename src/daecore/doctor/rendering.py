"""Shared semantic hierarchy for standard and Deep Doctor output."""

from __future__ import annotations

from collections.abc import Iterable, Mapping

from daecore import term
from daecore.doctor.standard.contracts import (
    INSTALLATION_DISABLED,
    AreaPresentation,
    AreaResult,
    CheckResult,
    DoctorVerdict,
)

_PRESENTATION = {
    AreaPresentation.PASS: ("✓", "PASS", ("green",)),
    AreaPresentation.ATTENTION: (
        "▲",
        "ATTENTION",
        ("yellow", "bold"),
    ),
    AreaPresentation.FAILED: ("✗", "FAILED", ("red", "bold")),
    AreaPresentation.NOT_APPLICABLE: ("–", "N/A", ("dim",)),
    AreaPresentation.UNVERIFIED: ("▲", "UNVERIFIED", ("yellow", "bold")),
    AreaPresentation.PAUSED: ("–", "PAUSED", ("dim",)),
}

_COUNT_DETAILS: dict[str, tuple[tuple[str, str, str, bool], ...]] = {
    "background_tasks_failed": (
        ("failed_tasks", "failed background task", "failed background tasks", False),
    ),
    "background_work_degraded": (
        ("live_update_faults", "live-update fault", "live-update faults", False),
        ("paused_scopes", "paused scope", "paused scopes", False),
        ("state_faults", "state fault", "state faults", False),
    ),
    "event_schema_drift": (
        ("issues", "schema issue", "schema issues", False),
        ("records_checked", "event checked", "events checked", False),
    ),
    "event_schema_integrity_failed": (
        ("integrity_failures", "integrity failure", "integrity failures", False),
        ("files_checked", "event file checked", "event files checked", False),
    ),
    "event_schema_patch_required": (
        ("persistent_unknown_names", "unknown event name", "unknown event names", False),
        ("unknown_name_issues", "affected event", "affected events", False),
    ),
    "host_integration_drift": (
        ("drifted_targets", "outdated file", "outdated files", False),
        ("customized_targets", "customized file", "customized files", False),
        ("targets", "managed file", "managed files", False),
        ("managed_hosts", "host", "hosts", False),
    ),
    "host_model_evidence_missing": (
        ("writes_without_model_evidence", "write without its model", "writes without their model", False),
        ("model_evidence_writes", "recent host write", "recent host writes", False),
    ),
    "memory_consistency_failed": (
        ("consistency_faults", "consistency fault", "consistency faults", False),
        ("records", "record", "records", False),
    ),
    "model_functional_probe_failed": (
        ("failed_model_probes", "failed model probe", "failed model probes", False),
        ("probed_models", "execution route tested", "execution routes tested", False),
    ),
    "native_memory_items_skipped": (
        ("native_items_skipped", "item too large to mirror", "items too large to mirror", False),
    ),
    "recovery_checkpoint_attempt_failed": (
        ("failed_attempts", "failed attempt", "failed attempts", False),
        ("verified_checkpoints", "verified checkpoint", "verified checkpoints", False),
    ),
    "recovery_checkpoint_missing": (
        ("verified_checkpoints", "verified checkpoint", "verified checkpoints", True),
        ("failed_attempts", "failed attempt", "failed attempts", False),
    ),
    "runtime_artifacts_stale": (
        ("stale_artifacts", "stale runtime artifact", "stale runtime artifacts", False),
        ("checked_artifacts", "artifact checked", "artifacts checked", False),
    ),
    "retrieval_generation_inconsistent": (
        ("config_hash_faults", "configuration mismatch", "configuration mismatches", False),
        ("fts_faults", "full-text mismatch", "full-text mismatches", False),
        ("payload_faults", "shared retrieval payload fault", "shared retrieval payload faults", False),
        ("authority_hash_faults", "authority mismatch", "authority mismatches", False),
        ("report_faults", "report fault", "report faults", False),
        ("source_coverage_faults", "source-coverage fault", "source-coverage faults", False),
        ("functional_probe_faults", "retrieval probe fault", "retrieval probe faults", False),
        ("publication_faults", "publication fault", "publication faults", False),
        ("chunks", "indexed chunk", "indexed chunks", False),
        ("sources", "source", "sources", False),
    ),
    "service_busy": (
        ("listeners", "listener", "listeners", False),
        ("responsive_services", "responsive service", "responsive services", True),
    ),
    "service_unresponsive": (
        ("listeners", "listener", "listeners", False),
        ("responsive_services", "responsive service", "responsive services", True),
    ),
    "storage_breach_detected": (
        ("breaches", "security breach", "security breaches", False),
        ("findings", "storage check", "storage checks", False),
    ),
    "storage_external_block": (
        ("external_blocks", "blocked check", "blocked checks", False),
        ("findings", "storage check", "storage checks", False),
    ),
    "storage_integrity_failed": (
        ("failures", "failed check", "failed checks", False),
        ("findings", "storage check", "storage checks", False),
    ),
    "storage_probe_degraded": (
        ("warnings", "warning", "warnings", False),
        ("findings", "storage check", "storage checks", False),
    ),
}


def area_line(area: AreaResult, *, stream) -> str:
    """Render one area with a semantic label and an aligned verdict."""
    raw_mark, label, verdict_styles = _PRESENTATION[area.presentation]
    raw_status = f"{term.glyph(raw_mark, stream)} {label}"
    row_width = min(term.term_width(stream), 80)
    status_width = term._visible_len(raw_status)
    minimum_leader_width = 3
    name_width = max(
        1,
        row_width - status_width - minimum_leader_width - 2,
    )
    visible_name = term._truncate(area.name, name_width, " . . .")
    leader_width = max(
        minimum_leader_width,
        row_width - len(visible_name) - status_width - 2,
    )
    left = (
        term.style(visible_name, "bold", stream=stream)
        + " "
        + term.style("." * leader_width, "dim", stream=stream)
    )
    right = term.style(raw_status, *verdict_styles, stream=stream)
    return f"{left} {right}"


_REASON_MESSAGES = {
    "acceleration_declined": (
        "The operator explicitly selected the CPU profile; acceleration is "
        "intentionally not in use."
    ),
    "acceleration_hardware_unavailable": "No supported accelerator hardware was detected.",
    "acceleration_not_active": "Accelerator hardware is present, but inference is using CPU.",
    "assurance_integrity_failed": "The encrypted health history failed its integrity check.",
    "assurance_record_unavailable": "The encrypted health record could not be read.",
    "authority_absent": "The encrypted health record has not been created yet.",
    "background_state_invalid": "The recorded background-service state is invalid.",
    "background_tasks_failed": "Background tasks failed on their last attempt; retries are recorded.",
    "background_state_unavailable": "Background-service state could not be read.",
    "background_work_degraded": "One or more background workers are degraded.",
    "breach_active": "An unresolved integrity breach is active.",
    "classifier_model_unavailable": "The optional memory classifier is not installed.",
    "configuration_authority_invalid": "The Daecore configuration is invalid.",
    "configuration_authority_missing": "The Daecore configuration file is missing.",
    "configuration_authority_unreadable": "The Daecore configuration could not be read.",
    "continuity_evidence_invalid": "The tool-transport continuity record is invalid.",
    "continuity_evidence_unavailable": "Tool-transport continuity could not be verified.",
    "continuity_shadow_pending": "A recent tool-transport handoff is still awaiting confirmation.",
    "deep_scan_busy": "Another complete diagnostic scan is already running.",
    "evidence_changed": "The index changed; verification is pending.",
    "evidence_recheck_overdue": "The index changed, but its verification is overdue.",
    "evidence_subject_unavailable": "The active index could not be identified; its previous result no longer applies.",
    "evidence_missing": (
        "No current health proof has been recorded. This does not mean this component is broken."
    ),
    "evidence_stale": (
        "The last health proof is too old to confirm current health. "
        "This does not mean this component is broken."
    ),
    "evidence_stale_grace": (
        "The last health proof is getting old, but remains within its accepted window."
    ),
    "event_schema_drift": "Some event records do not match the current schema.",
    "event_schema_integrity_failed": "Retained event history could not be verified.",
    "event_schema_patch_required": "Event records need a registered schema repair.",
    "event_schema_probe_crashed": "Event-record inspection could not complete.",
    "host_integration_drift": "Managed host files differ from the current Daecore templates.",
    "host_integration_not_installed": "No supported agent-host integration is installed.",
    "host_model_evidence_missing": (
        "A host that sends the model with each call sent a recent write without it, "
        "so that write kept only the agent's declared model."
    ),
    "host_plan_failed": "The managed host-file plan could not be resolved safely.",
    "insufficient_scratch_space": "There is not enough temporary space for the complete scan.",
    "installation_disabled": (
        "Daecore is disabled on this machine, so no current health proof is being "
        "recorded. This does not mean this component is broken."
    ),
    "invalid_intent": "A saved feature-intent record is invalid.",
    "memory_consistency_failed": "Stored memory links reference data that no longer exists.",
    "memory_not_initialized": "The generated-memory store has not been created yet.",
    "memory_projection_pending": "Generated-memory changes are still waiting to reach retrieval.",
    "missing_intent": "A required feature-intent record is missing.",
    "model_functional_probe_failed": "A configured model could not execute a test inference.",
    "native_memory_items_skipped": (
        "Some native-memory items are too large to mirror; the rest of each source is current."
    ),
    "model_policy_invalid": "The configured model is not permitted by the active policy.",
    "operator_disabled": "Disabled by the operator.",
    "operator_interrupted": "The diagnostic scan was interrupted by the operator.",
    "plaintext_residue_detected": "Unsupported plaintext storage residue was found.",
    "plaintext_residue_unverified": "Plaintext residue could not be compared with encrypted state.",
    "profile_rebuild_pending": (
        "An interrupted update left an execution-profile transition "
        "pending; run `daecore update` to converge it."
    ),
    "profile_activation_unfinished": (
        "The requested execution profile did not finish activating; see "
        "status for the recorded repair command."
    ),
    "profile_state_invalid": (
        "The persisted execution-profile record is unreadable; serving the "
        "CPU floor. Run `daecore update --accelerator auto`."
    ),
    "profile_suspect_degraded": (
        "The execution profile is marked suspect after a runtime or "
        "accelerator failure; see status for the repair."
    ),
    "proof_checkpoint_failed": "The scan could not seal its recovery checkpoint.",
    "proof_persistence_failed": "The completed proof could not be written durably.",
    "provider_crashed": "The health proof could not complete.",
    "provider_invalid": "The health proof returned invalid evidence.",
    "provider_missing": "The required health proof is unavailable.",
    "provider_planning_failed": "The complete health proof could not be planned.",
    "provider_timed_out": "The complete health proof exceeded its time limit.",
    "recovery_checkpoint_attempt_failed": "The latest recovery checkpoint attempt failed.",
    "recovery_checkpoint_missing": "No verified recovery checkpoint is available.",
    "recovery_checkpoint_restore_failed": "The recovery checkpoint failed its restore test.",
    "recovery_not_yet_applicable": "There is no canonical state to checkpoint yet.",
    "repair_execution_active": "A repair is already changing the diagnostic subject.",
    "required_model_missing": "A required model is missing or incomplete.",
    "reranker_provider_unavailable": (
        "The registered reranker cannot run with the installed ONNX provider; "
        "search is using fusion-only ranking."
    ),
    "required_capability_disabled": "A required Daecore feature is disabled.",
    "retrieval_generation_inconsistent": "The active retrieval generation is internally inconsistent.",
    "retrieval_generation_missing": "No active retrieval generation is available.",
    "runtime_artifacts_stale": (
        "The stable MCP relay copy or the Daecore command launcher does not match "
        "the active runtime."
    ),
    "runtime_artifacts_unavailable": "The selected runtime is missing readable host integration artifacts.",
    "runtime_pointer_broken": "The active runtime pointer does not resolve to an installed runtime.",
    "runtime_provider_execution_failed": "The configured accelerator could not execute a test inference.",
    "runtime_provider_shadowed": "Another ONNX Runtime package is masking the accelerator.",
    "runtime_provider_unavailable": "The configured inference runtime is unavailable.",
    "runtime_provider_unsupported": "The installed ONNX Runtime offers DirectML, which is not supported.",
    "service_identity_missing": "The background service is running without a trusted identity record.",
    "home_posture_exposed": (
        "The Daecore home, relay directory, or pidfile grants access beyond the owning user."
    ),
    "home_posture_unverified": (
        "The Daecore home, relay directory, or pidfile could not be inspected, so its "
        "posture is not proven private."
    ),
    "transport_legacy_relay_refused": (
        "A host relay predates transport authentication and its requests are being refused."
    ),
    "transport_credential_unproven": (
        "The listening daemon did not prove the attach secret its pidfile publishes; "
        "only its public health tier could be read."
    ),
    "service_busy": (
        "The background service is running but busy; it answered without finishing "
        "its full health report in time."
    ),
    "service_probe_failed": "The background-service health probe could not complete.",
    "service_runtime_stale": "The background service is running an older Daecore runtime.",
    "service_unresponsive": "The background service is running but did not answer its health probe.",
    "storage_authority_invalid": "The encrypted storage authority is invalid.",
    "storage_authority_unreadable": "The encrypted storage authority could not be read.",
    "storage_breach_detected": "Encrypted storage failed a security integrity check.",
    "storage_external_block": "Another operation prevented a complete storage inspection.",
    "storage_integrity_failed": "Encrypted storage failed its structural integrity check.",
    "storage_not_initialized": "Encrypted storage has not been created yet.",
    "storage_probe_crashed": "Encrypted-storage inspection could not complete.",
    "storage_probe_degraded": "Encrypted-storage inspection returned incomplete evidence.",
    "store_locked": "The encrypted assurance record could not be opened.",
    "subject_identity_changed": "The inspected state changed before the scan could seal.",
}


def message_for_reason(reason_code: str | None) -> str:
    if reason_code in _REASON_MESSAGES:
        return _REASON_MESSAGES[reason_code]
    if reason_code:
        return reason_code.replace("_", " ").capitalize() + "."
    return "Required evidence is unavailable."


def detail_for_counts(
    reason_code: str | None,
    counts: Mapping[str, int],
) -> str | None:
    """Return a small, reason-specific diagnostic summary for a non-green proof."""
    details = _COUNT_DETAILS.get(reason_code or "")
    if details is None:
        return None
    parts: list[str] = []
    for key, singular, plural, include_zero in details:
        value = counts.get(key)
        if value is None or (value == 0 and not include_zero):
            continue
        label = singular if value == 1 else plural
        parts.append(f"{value:,} {label}")
    return " · ".join(parts) or None


def check_lines(
    check: CheckResult,
    *,
    width: int,
    verbose: bool,
    include_findings: bool = False,
    stream,
) -> list[str]:
    """Render one nested proof with a left-edge status anchor."""
    presentation = (
        AreaPresentation.UNVERIFIED
        if check.evidence_gap
        else AreaPresentation(check.verdict.value)
    )
    raw_mark, _label, verdict_styles = _PRESENTATION[presentation]
    mark = term.style(
        term.glyph(raw_mark, stream),
        *verdict_styles,
        stream=stream,
    )
    name = term.style(check.name, "dim", stream=stream)
    prefix = f"  {mark} {name}"
    lines = [prefix]
    if check.verdict is not DoctorVerdict.PASS:
        message = check.message or message_for_reason(check.reason_code)
        plain_prefix_width = 4 + len(check.name) + 3
        wrapped = term._wrap_text(message, max(12, width - plain_prefix_width))
        separator = term.style(term.glyph("—", stream), "dim", stream=stream)
        message_styles = ("dim",) if check.verdict is DoctorVerdict.NOT_APPLICABLE else ()
        lines[0] += f" {separator} {term.style(wrapped[0], *message_styles, stream=stream)}"
        continuation = " " * plain_prefix_width
        lines.extend(
            continuation + term.style(line, *message_styles, stream=stream) for line in wrapped[1:]
        )
        count_detail = detail_for_counts(check.reason_code, check.counts)
        if count_detail:
            lines.extend(
                "    " + term.style(line, "dim", stream=stream)
                for line in term._wrap_text(count_detail, max(12, width - 4))
            )
        if check.observed_at and check.reason_code in {
            "evidence_stale",
            "evidence_stale_grace",
        }:
            lines.append(
                "    "
                + term.style(f"Last checked: {check.observed_at}", "dim", stream=stream)
            )
        if check.action:
            lines.extend(
                "    " + term.style(line, "cyan", stream=stream)
                for line in term._wrap_text(
                    f"Action: {check.action}",
                    max(12, width - 4),
                )
            )
    if verbose:
        evidence: list[str] = []
        if check.observed_at:
            evidence.append(f"observed {check.observed_at}")
        if check.evidence_digest:
            evidence.append(f"evidence {check.evidence_digest[:12]}")
        if evidence:
            lines.append("    " + term.style("; ".join(evidence), "dim", stream=stream))
    if include_findings:
        lines.extend(
            "    " + term.style(f"finding: {finding.state.replace('_', ' ')}", "dim", stream=stream)
            for finding in check.findings
        )
    return lines


def installation_paused(areas: Iterable[AreaResult]) -> bool:
    """True when Doctor explained at least one check by the disable sentinel."""
    return any(
        check.reason_code == INSTALLATION_DISABLED
        for area in areas
        for check in area.checks
    )


def summary_status(
    areas: Iterable[AreaResult], verdict: DoctorVerdict, *, completed: bool,
) -> str:
    """Use the same human failure distinction in full and connected reports."""
    presentations = {area.presentation for area in areas}
    if not completed or AreaPresentation.FAILED in presentations:
        return "fail"
    if verdict is DoctorVerdict.FAILED:
        return "warn" if AreaPresentation.UNVERIFIED in presentations else "fail"
    if verdict is DoctorVerdict.ATTENTION:
        return "warn"
    return "ok"


def tally(areas: Iterable[AreaResult]) -> str:
    members = tuple(areas)
    unproven = sum(area.presentation is AreaPresentation.UNVERIFIED for area in members)
    failed = sum(area.presentation is AreaPresentation.FAILED for area in members)
    attention = sum(area.presentation is AreaPresentation.ATTENTION for area in members)
    paused = sum(area.presentation is AreaPresentation.PAUSED for area in members)
    not_applicable = sum(area.presentation is AreaPresentation.NOT_APPLICABLE for area in members)
    parts: list[str] = []
    if failed:
        parts.append(f"{failed} {'component' if failed == 1 else 'components'} failed")
    if unproven:
        parts.append(
            f"{unproven} "
            f"{'component could' if unproven == 1 else 'components could'} not be proven current"
        )
    if attention:
        parts.append(
            f"{attention} {'component needs' if attention == 1 else 'components need'} attention"
        )
    if paused:
        parts.append(
            f"{paused} {'component' if paused == 1 else 'components'} paused while Daecore is disabled"
        )
    if not_applicable:
        parts.append(
            f"{not_applicable} "
            f"{'component' if not_applicable == 1 else 'components'} not applicable"
        )
    return " · ".join(parts) if parts else f"All {len(members)} components passed"


__all__ = [
    "area_line",
    "check_lines",
    "detail_for_counts",
    "installation_paused",
    "message_for_reason",
    "summary_status",
    "tally",
]
