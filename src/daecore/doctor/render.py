"""Plain-language details and check counts for full Doctor output."""

from __future__ import annotations

import re
import sys
import threading
import time
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field

from daecore import term
from daecore.doctor.contracts import (
    ASSURANCE_RECORD_CHANGED,
    AreaPresentation,
    AreaResult,
    CheckResult,
    DoctorResult,
    DoctorVerdict,
    ScanCompleteness,
)
from daecore.doctor.guidance import action_for_reason
from daecore.term.safety import safe_text

TITLE = 'Checking Daecore'
# Shown while Doctor waits for other Daecore work to pause, so it reads an unchanging installation.
WAITING = "Waiting for Daecore's background work to finish"
# What a voided scan names in words: parts of the shared subject and the assurance record. A check's
# own subject is named by its check. Each label says whether it takes "them" rather than "it".
_CHANGED_LABELS = {
    'runtime': ("the installed program", False),
    'configuration': ("Daecore's settings file (daecore.toml)", False),
    'workspace_registry': ("the workspace list (workspaces.toml)", False),
    'retired_workspace_registry': ("the old settings file (config.toml)", False),
    'key': ("the encryption key", False),
    'meta_store': ("Daecore's metadata store (meta.enc)", False),
    'project_stores': ("the memory store", False),
    'generation': ("the search index", False),
    ASSURANCE_RECORD_CHANGED: ("Daecore's health records", True),
}
# Each area settles as one row of Doctor's flow; its problems sit beneath it.
_AREA_ROWS = {
    AreaPresentation.PASS: ('ok', None),
    AreaPresentation.ATTENTION: ('warn', 'needs attention'),
    AreaPresentation.FAILED: ('fail', 'failed'),
    AreaPresentation.UNVERIFIED: ('warn', 'could not run'),
    AreaPresentation.NOT_APPLICABLE: ('skip', 'not applicable'),
}
# Areas a command that only wants problems leaves out when nothing is listed beneath them.
_QUIET_AREAS = frozenset({AreaPresentation.PASS, AreaPresentation.NOT_APPLICABLE})
# How the verdict names a scan that did not run every check; an unfinished scan has its own screen.
_SCAN_STATES = {ScanCompleteness.PARTIAL: 'not complete', ScanCompleteness.INTERRUPTED: 'stopped early'}
# Guidance that is only "Run `command`." reads as the bare command on a fix: line.
_SINGLE_COMMAND = re.compile(r'Run `([^`]+)`\.')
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
}

_CODE_REFERENCE_COUNTS = (
    ("miscounted_checks", "recent check whose results did not match its names",
     "recent checks whose results did not match their names", False),
    ("unfinished_checks", "unfinished check since the last finished one", "unfinished checks since the last finished one",
     False),
    ("unchecked_workspaces", "project unchecked", "projects unchecked", False),
    ("blocked_workspaces", "project with a name blocked by a file being written",
     "projects with a name blocked by a file being written",
     False),
)
_COUNT_DETAILS: dict[str, tuple[tuple[str, str, str, bool], ...]] = {
    'workspace_files_need_attention': (
        ('overdue_files', 'file pending for more than 24 hours', 'files pending for more than 24 hours', False),
        ('fixable_files', 'left-out file you can repair', 'left-out files you can repair', False),
    ),
    'workspace_folders_unlisted': (
        ('unlisted_folders', 'folder Daecore cannot list', 'folders Daecore cannot list', False),
    ),
    'workspace_folders_overdue': (
        ('unlisted_folders', 'folder Daecore cannot list', 'folders Daecore cannot list', False),
        ('overdue_folders', 'for more than 24 hours', 'for more than 24 hours', False),
    ),
    "labeling_incomplete": (
        ("labeling_inputs", "unlabeled text", "unlabeled texts", True),
        ("labeling_retrying", "text waiting to retry", "texts waiting to retry", False),
    ),
    "background_tasks_failed": (
        ("failed_tasks", "failed background task", "failed background tasks", False),
    ),
    "event_schema_drift": (
        ("issues", "format problem", "format problems", False),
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
    "host_entry_inside_home": (
        ("targets_inside_home", "file pointing inside Daecore's folder", "files pointing inside Daecore's folder",
         False),
        ("targets", "managed file", "managed files", False),
    ),
    "host_entry_names_old_home": (
        ("targets_naming_old_home", "file still pointing at Daecore's old folder",
         "files still pointing at Daecore's old folder", False),
        ("targets", "managed file", "managed files", False),
    ),
    "host_integration_drift": (
        ("drifted_targets", "outdated file", "outdated files", False),
        ("customized_targets", "customized file", "customized files", False),
        ("targets", "managed file", "managed files", False),
        ("managed_hosts", "agent app", "agent apps", False),
    ),
    "host_model_evidence_missing": (
        ("writes_without_model_evidence", "write without its model", "writes without their model", False),
        ("model_evidence_writes", "recent write", "recent writes", False),
    ),
    # Every code reference condition's count shows under whichever one Doctor names first.
    **{reason: _CODE_REFERENCE_COUNTS for reason in (
        "code_reference_round_unaccounted", "code_reference_rounds_unfinished",
        "code_reference_workspace_unchecked", "code_reference_files_unstable")},
    "memory_consistency_failed": (
        ("consistency_faults", "consistency fault", "consistency faults", False),
        ("records", "record", "records", False),
    ),
    "memory_word_index_mismatch": (
        ("word_index_faults", "memory missing from or left over in the word index",
         "memories missing from or left over in the word index", False),
        ("records", "record", "records", False),
    ),
    "model_functional_probe_failed": (
        ("failed_model_probes", "failed model test", "failed model tests", False),
        ("probed_models", "execution route tested", "execution routes tested", False),
    ),
    "live_updates_degraded": (
        ("live_update_faults", "live-update problem", "live-update problems", False),
        ("paused_scopes", "paused source", "paused sources", False),
    ),
    "native_memory_items_skipped": (
        ("native_items_skipped", "file too large to import", "files too large to import", False),
    ),
    "native_memory_sync_failed": (
        ("native_sync_failures", "sync failure", "sync failures", False),
        ("native_items_skipped", "file too large to import", "files too large to import", False),
    ),
    "search_timeouts_repeating": (
        ("search_timeouts", "search timed out in a row", "searches timed out in a row", False),
    ),
    "recovery_checkpoint_attempt_failed": (
        ("failed_attempts", "failed attempt", "failed attempts", False),
        ("verified_checkpoints", "verified automatic backup", "verified automatic backups", False),
    ),
    "recovery_checkpoint_missing": (
        ("verified_checkpoints", "verified automatic backup", "verified automatic backups", True),
        ("failed_attempts", "failed attempt", "failed attempts", False),
    ),
    "runtime_artifacts_stale": (
        ("stale_artifacts", "outdated program file", "outdated program files", False),
        ("checked_artifacts", "file checked", "files checked", False),
    ),
    "retrieval_generation_inconsistent": (
        ("config_hash_faults", "configuration mismatch", "configuration mismatches", False),
        ("fts_faults", "word index mismatch", "word index mismatches", False),
        ("payload_faults", "shared retrieval payload fault", "shared retrieval payload faults", False),
        ("authority_hash_faults", "passage settings mismatch", "passage settings mismatches", False),
        ("workspace_ledger_faults", "missing workspace ledger row", "missing workspace ledger rows", False),
        ("source_coverage_faults", "source-coverage fault", "source-coverage faults", False),
        ("functional_probe_faults", "failed search test", "failed search tests", False),
        ("publication_faults", "publication fault", "publication faults", False),
        ("chunks", "indexed passage", "indexed passages", False),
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


_REASON_MESSAGES = {
    'workspace_files_need_attention': 'Some files need attention.',
    'workspace_folders_overdue': 'Daecore has not listed some folders for more than 24 hours.',
    "acceleration_declined": "You chose the CPU profile, so no accelerator is used.",
    "acceleration_device_refused": "The GPU cannot run Daecore's models on its current driver, so they run on the CPU.",
    "acceleration_measured_cpu": "Setup timed the GPU against the CPU and kept the CPU, because the GPU was not "
                                 "clearly faster.",
    "acceleration_recheck_due": "The GPU should be timed against the CPU again to choose where models run.",
    "acceleration_hardware_unavailable": "No supported accelerator was found on this device.",
    "acceleration_not_active": "This device has an accelerator, but the models run on the CPU.",
    "assurance_integrity_failed": "Daecore's health records failed their integrity check.",
    "assurance_projection_failed": "The summary of Daecore's health records does not match their history.",
    "assurance_record_unavailable": "Daecore's health records could not be read.",
    "authority_absent": "Daecore's health records have not been created yet.",
    "background_state_invalid": "The saved state of scheduled tasks is damaged.",
    "background_tasks_failed": "A scheduled task failed on its last attempt; Daecore retries it on schedule.",
    "background_state_unavailable": "The saved state of scheduled tasks could not be read.",
    "breach_active": "An integrity problem Daecore found earlier is still open.",
    "checkpoint_boundary_invalid": "The signed checkpoints of Daecore's health records do not match their history.",
    "checkpoint_chain_invalid": "The signed checkpoints of Daecore's health records are out of order.",
    "checkpoint_inclusion_failed": "An entry of Daecore's health records is missing from its signed checkpoint.",
    "checkpoint_root_invalid": "Daecore's health records do not match their signed checkpoint.",
    "checkpoint_signature_invalid": "A signed checkpoint of Daecore's health records has an invalid signature.",
    "checkpoint_scratch_unavailable": (
        "Daecore had no temporary disk space to check its automatic backup, so this check has no result."
    ),
    "classifier_model_unavailable": "The labeling model is not available.",
    "labeling_incomplete": "Labeling failed or has texts waiting to try again.",
    "labeling_not_installed": "The labeling model is not installed, so nothing is labeled.",
    "live_updates_degraded": "Some file changes are not reaching search.",
    "live_updates_state_invalid": "The saved record of paused live updates is damaged.",
    "search_timeouts_repeating": "Searches keep running out of time, so agents and `daecore search` get no results.",
    "code_reference_files_unstable": (
        "In a project, a file that keeps changing left a code name unresolved in each of the last 24 code "
        "reference checks."
    ),
    "code_reference_records_unavailable": "The records of the code reference checks could not be read.",
    "code_reference_round_unaccounted": (
        "A code reference check's results did not match the names it set out to check: a Daecore defect. It "
        "published nothing, so the previous results still show."
    ),
    "code_reference_rounds_unfinished": "Code reference checks keep ending before they finish.",
    "code_reference_workspace_unchecked": "The last 24 finished code reference checks could not check a project.",
    "configuration_authority_invalid": "The settings file is invalid.",
    "configuration_keys_ignored": "The settings file has keys this version ignores.",
    "configuration_authority_oversized": "The settings file is larger than 1 MiB, more than Doctor checks.",
    "configuration_authority_missing": "The settings file is missing.",
    "configuration_authority_unreadable": "The settings file could not be read.",
    "workspace_registry_rename_required": "The workspace list still uses its old file name.",
    "workspace_registry_unavailable": "The workspace list could not be read.",
    "continuity_evidence_invalid": "The record of agent connections is damaged.",
    "continuity_evidence_unavailable": "Doctor could not check the agent connections.",
    "continuity_shadow_pending": "A recent handover of an agent connection is not confirmed yet.",
    "doctor_scan_busy": "Another Doctor run is already in progress.",
    "event_schema_drift": "Some entries in the event log are not in the format this version expects.",
    "event_schema_integrity_failed": "Doctor could not verify the kept event log.",
    "event_schema_patch_required": "Some event log entries need a format repair that an update provides.",
    "event_schema_probe_crashed": "The event log check could not finish.",
    "event_semantics_unverified": "Doctor could not check the event log, so the health records are not fully verified.",
    "execution_queue_lock_failed": "Daecore could not acquire its model execution lock.",
    "host_entry_inside_home": (
        "An agent app's settings start a file inside Daecore's folder, which stops working when the folder moves."
    ),
    "host_entry_names_old_home": (
        "An agent app's settings still point at the folder Daecore moved away from, so that app cannot connect."
    ),
    "host_integration_drift": "Daecore's files in your agent apps differ from this version's.",
    "host_integration_not_installed": "No agent app is connected to Daecore.",
    "host_model_evidence_missing": (
        "An agent app that reports its model sent its latest write without it, "
        "so that write records only the model the agent named."
    ),
    "host_model_evidence_unavailable": "Doctor could not read the log of recent writes from agent apps.",
    "host_model_evidence_unused": "No agent app that reports its model has written recently.",
    "host_plan_failed": "Doctor could not safely work out which agent app files Daecore manages.",
    "insufficient_scratch_space": "There is not enough temporary disk space for Doctor's checks.",
    "invalid_intent": "The saved record of which features this installation uses is invalid.",
    "lifecycle_lock_failed": "Daecore could not acquire its lifecycle lock.",
    "memory_consistency_failed": "Stored memory links reference data that no longer exists.",
    "memory_not_initialized": "The memory store has not been created yet.",
    "memory_projection_pending": "Some memory changes are not searchable yet.",
    "memory_word_index_mismatch": (
        "The word index that exact-word search reads lists different memories than the store holds."
    ),
    "missing_intent": "Setup has not recorded which features this installation uses.",
    "model_functional_probe_failed": "A model failed its test run.",
    "model_probe_unavailable": "The model test could not finish, because the accelerator was busy or out of memory.",
    "native_memory_items_skipped": (
        "Some agent memory files are too large to import; the rest of each source is current."
    ),
    "native_memory_sync_failed": "Agent memory sync could not import everything; the details name each failure.",
    "model_policy_invalid": "The configured model is not allowed by the active model policy.",
    "operation_lock_failed": "Daecore could not acquire its operation lock.",
    "operator_disabled": "You turned this off.",
    "operator_interrupted": "You stopped Doctor before it finished.",
    "serving_index_unencrypted": "The search index Daecore serves is not encrypted.",
    "serving_index_unverified": "Daecore could not confirm that the search index it serves is encrypted.",
    "profile_rebuild_pending": "An interrupted update left a change of hardware profile unfinished.",
    "profile_activation_unfinished": "The hardware profile you chose did not finish activating.",
    "profile_state_invalid": "The saved hardware profile cannot be read, so the models run on the CPU.",
    "profile_suspect_degraded": (
        "The hardware profile is marked suspect after a runtime or accelerator failure; a suspect search model "
        "tries again on its own."
    ),
    "proof_checkpoint_failed": "Doctor could not seal this run's results into the health records.",
    "proof_persistence_failed": "Doctor could not save this run's results.",
    "provider_crashed": "The check could not finish.",
    "provider_invalid": "The check returned results Doctor could not use.",
    "provider_missing": "This check is not available.",
    "provider_planning_failed": "Doctor could not plan this check.",
    "provider_timed_out": "The check ran past its time limit.",
    "recovery_checkpoint_attempt_failed": "The latest automatic backup failed.",
    "recovery_checkpoint_missing": "There is no verified automatic backup.",
    "recovery_checkpoint_restore_failed": "The automatic backup failed its restore test.",
    "recovery_not_yet_applicable": "There is nothing to back up yet.",
    "required_model_missing": "A required model is missing or incomplete.",
    "required_capability_disabled": "A required Daecore feature is disabled.",
    "retrieval_generation_inconsistent": "Parts of the search index do not match each other.",
    "retrieval_generation_missing": "There is no search index to serve.",
    "retrieval_index_unusable": (
        "The search index is damaged or was built for other models; "
        "Daecore refuses requests until it is rebuilt."
    ),
    "runtime_artifacts_stale": (
        "The relay script agent apps start, or the daecore command, does not match the installed program."
    ),
    "runtime_artifacts_unavailable": "The installed program is missing files that agent apps need to connect.",
    "decoder_level_below": (
        "The document reader's sandbox does not hold on this device, so reading PDF, Word, PowerPoint and HTML "
        "files is paused. Passages read earlier stay searchable."
    ),
    "decoder_level_unmanaged": (
        "Daecore is running from a package without its own runtime, so the document reader's sandbox cannot be "
        "set up and reading PDF, Word, PowerPoint and HTML files is paused. Passages read earlier stay searchable."
    ),
    "decoder_level_unverified": (
        "Daecore has not confirmed the document reader's sandbox on this device, so reading PDF, Word, PowerPoint "
        "and HTML files is paused. Passages read earlier stay searchable."
    ),
    "runtime_pointer_broken": "The record of which installed program to run names one that is not installed.",
    "runtime_provider_execution_failed": "The configured accelerator failed a test run.",
    "runtime_provider_shadowed": "Another ONNX Runtime package is masking the accelerator.",
    "runtime_provider_unavailable": "The configured model runtime is not available.",
    "runtime_provider_unsupported": "The installed ONNX Runtime offers DirectML, which is not supported.",
    "service_identity_missing": "Daecore is running without a trusted identity record.",
    "home_unsafe": "Other accounts can change Daecore's folder, so Daecore will not write there.",
    "home_location_record_damaged": (
        "The record of Daecore's location is damaged, so programs without DAECORE_HOME cannot find Daecore."
    ),
    "home_location_override_disagrees": (
        "DAECORE_HOME names a different folder than the recorded location, and it wins wherever it is set."
    ),
    "home_foreign_owner": "Another account owns Daecore's folder, so Daecore will not write there.",
    "home_linked": (
        "Daecore's folder is reached through a link or is not a real folder, so Daecore will not write there."
    ),
    "home_ancestor_unsafe": (
        "Other accounts can change a folder above Daecore's folder, so Daecore will not write there."
    ),
    "home_unopenable": "Daecore cannot open its folder, so it will not write there.",
    "home_posture_exposed": "Other accounts can open Daecore's private files.",
    "home_posture_unverified": (
        "Daecore could not check who can open its private files, so they are not proven private."
    ),
    "transport_credential_unproven": (
        "The running Daecore did not prove its identity, so Doctor could read only its public health."
    ),
    "service_busy": (
        "Daecore is running but busy; it answered without finishing "
        "its full health report in time."
    ),
    "service_models_not_serving": (
        "One or more models in the running Daecore are failing or recovering; the work "
        "they do may be incomplete until they run successfully again."
    ),
    "service_not_checked": "Not checked, because Daecore did not answer in full; the Background service check says why.",
    "service_probe_failed": "Daecore's health check could not finish.",
    "service_runtime_stale": "Daecore is still running an older installed program.",
    "service_start_blocked": (
        "Daecore is stopped and cannot start: an uninstall left a block that only a finished setup lifts."
    ),
    "service_unresponsive": "Daecore is running but did not answer its health check.",
    "storage_authority_invalid": "Daecore's metadata store (meta.enc) is empty or not a file.",
    "storage_authority_unreadable": "Daecore's metadata store (meta.enc) could not be read.",
    "storage_breach_detected": "Encrypted storage failed a security integrity check.",
    "storage_driver_missing": (
        "The installed program is missing its storage driver, so it cannot open encrypted storage."
    ),
    "storage_external_block": (
        "The operating system's credential store did not answer, so Daecore could not open encrypted storage."
    ),
    "storage_integrity_failed": "Encrypted storage failed its structural integrity check.",
    "storage_not_initialized": "Encrypted storage has not been created yet.",
    "storage_probe_crashed": "The encrypted storage check could not finish.",
    "storage_probe_degraded": "The encrypted storage check returned incomplete results.",
    "storage_weak_key": (
        "Encrypted storage has only the development key, which anyone on this device can "
        "recompute, so its stores were not inspected."
    ),
    "weak_key_tier": (
        "Encrypted storage has only the development key, which anyone on this device can recompute."
    ),
    "scratch_preflight_failed": "Doctor could not use temporary disk space for its checks.",
    "store_locked": "Daecore's encrypted health records could not be opened.",
    "subject_identity_changed": "Something Doctor was reading changed while it ran, so this result was discarded.",
    "subject_identity_unverified": "Doctor could not recheck what it had read, so this result was discarded.",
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
    stream,
    seconds: float | None = None,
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
    problem = check.verdict is not DoctorVerdict.PASS
    name = safe_text(check.name)
    # A problem reads as every other screen's problem row: the check's name, then a dim dash and its reason.
    reason = safe_text(check.message or message_for_reason(check.reason_code)) if problem else ''
    wrapped = term.wrap_text(f"{name} {term.glyph('—', stream)} {reason}" if problem else name, max(1, width - 6))
    head, rest = wrapped[0], wrapped[1:]
    if problem:
        head = head[:len(name)] + term.style(head[len(name):], 'dim', stream=stream)
        rest = [term.style(line, 'dim', stream=stream) for line in rest]
    lines = [f'    {mark} {head}', *('      ' + line for line in rest)]
    # Everything below the row sits under its text, like every other screen's problems.
    if count_detail := _count_note(check):
        lines.extend(
            "      " + term.style(line, "dim", stream=stream)
            for line in term.wrap_text(safe_text(count_detail), max(12, width - 6))
        )
    # A problem's evidence sits under it, above its fix; a passing check's only with --verbose.
    if problem or verbose:
        for detail in check.details:
            lines.extend('      ' + line for line in term.wrap_text(safe_text(detail), max(1, width - 6)))
    if problem and check.action:
        lines.extend(term.fix_lines(_fix_text(check.action), indent="      ",
                                    width=max(23, width), stream=stream))
    if verbose and check.observed_at:
        from daecore.time_utils import parse_time

        # When the check ran, as status shows times, and how long it took; JSON keeps the
        # instant and evidence digest.
        observed = parse_time(check.observed_at)
        if observed is not None:
            took = '' if seconds is None else f' · {term.fmt_secs(seconds)}'
            lines.append("      " + term.style(f"checked {term.format_when(observed)}{took}", "dim", stream=stream))
    return lines


def _count_note(check: CheckResult) -> str | None:
    """Show problems and gaps in coverage even when every test that ran passed."""
    if check.counts.get('keyword_probe_skipped'):
        detail = detail_for_counts(check.reason_code, {**check.counts, **check.measures})
        return ' · '.join(filter(None, (detail, '1 keyword test skipped (no suitable word in the sample)')))
    if check.verdict is DoctorVerdict.PASS and check.reason_code != 'workspace_folders_unlisted':
        return None
    return detail_for_counts(check.reason_code, {**check.counts, **check.measures})


def _listed(check: CheckResult, *, verbose: bool) -> bool:
    """Whether a check has a row: every problem, a passing check with a note, and with --verbose every check."""
    if verbose or check.verdict not in {DoctorVerdict.PASS, DoctorVerdict.NOT_APPLICABLE}:
        return True
    return check.verdict is DoctorVerdict.PASS and _count_note(check) is not None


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
    checks = tuple(check for area in areas for check in area.checks)
    passed = sum(check.verdict is DoctorVerdict.PASS for check in checks)
    unavailable = sum(check.evidence_gap for check in checks)
    failed = sum(check.verdict is DoctorVerdict.FAILED and not check.evidence_gap for check in checks)
    attention = sum(check.verdict is DoctorVerdict.ATTENTION for check in checks)
    inapplicable = sum(check.verdict is DoctorVerdict.NOT_APPLICABLE for check in checks)
    parts = [f'{passed} passed'] if passed else []
    for count, label in ((failed, 'failed'), (unavailable, 'could not run'),
                         (attention, 'need attention'), (inapplicable, 'not applicable')):
        if count:
            parts.append(f'{count} {label}')
    return ' · '.join(parts)


ANALYZING = 'Analyzing'


@dataclass(frozen=True, slots=True)
class DoctorTimes:
    """How long a Doctor run took, in seconds.

    ``spans`` holds when each check began and ended, by health id, on one
    clock, so checks that ran at the same time overlap. ``preparing`` runs
    from the command's start to the first check, and ``saving`` from the last
    check to the saved results.
    """

    spans: Mapping[str, tuple[float, float]] = field(default_factory=dict)
    preparing: float | None = None
    saving: float | None = None


class CheckTimer:
    """One running check: it fills that check's share of the bar and keeps when it began and ended."""

    def __init__(self, progress: CheckProgress, health_id: str, work_units: int) -> None:
        self._progress = progress
        self._health_id = health_id
        self._work_units = work_units
        self._started = time.monotonic()
        progress._fill(health_id, 0)

    def update(self, done: int) -> None:
        self._progress._fill(self._health_id, done * CheckProgress._SHARE // self._work_units)

    def end(self) -> None:
        self._progress._end(self._health_id, self._started)


class CheckProgress:
    """Doctor's live row: ``Analyzing...``, then a bar of its checks.

    The command shows the loader while the checks are prepared. The runner then
    fills one bar, which shows only its percentage: each check is an equal
    share, and a check that measures its own work fills its share as it goes.
    The results are saved after the last check. Checks may run at the same
    time, each through its own :class:`CheckTimer`, and :meth:`times` reports
    when each ran and how long preparing and saving took.
    """

    # Steps in each check's share of the bar, so a share fills smoothly.
    _SHARE = 100

    def __init__(self, stream=None) -> None:
        self._stream = stream or sys.stdout
        # Analyzing counts from here, through the loader and the bar after it.
        self._began = time.monotonic()
        self._lock = threading.Lock()
        self._task = None
        self._bar = None
        self._checks = 0
        self._ended = 0
        # The filled steps of each check still running, by health id.
        self._running: dict[str, int] = {}
        self._spans: dict[str, tuple[float, float]] = {}
        self._preparing: float | None = None
        self._saving_from: float | None = None
        self._saving: float | None = None

    def __call__(self, checks: int) -> CheckProgress:
        # The runner's progress factory, told how many checks will run.
        self._checks = checks
        return self

    def __enter__(self) -> CheckProgress:
        self.phase(None)
        self._preparing = time.monotonic() - self._began
        self._bar = term.Progress(ANALYZING, self._checks * self._SHARE, stream=self._stream,
                                  counts=False, show_eta=False, started=self._began)
        self._bar.__enter__()
        # The bar takes the loader's place at once, at 0%, not at the first check's end.
        self._bar.update(0)
        return self

    def __exit__(self, *_exc) -> None:
        with self._lock:
            bar, self._bar = self._bar, None
        # The command reports any failure itself, so the bar only clears.
        bar.close()
        self.phase('Saving the results')
        self._saving_from = time.monotonic()

    def phase(self, label: str | None) -> None:
        """Show ``label`` on the loader in place of what it showed; None clears it."""
        if self._task is not None:
            task, self._task = self._task, None
            task.stop()
        if self._saving_from is not None:
            self._saving, self._saving_from = time.monotonic() - self._saving_from, None
        if label is not None:
            self._task = term.task(label, stream=self._stream)
            self._task.__enter__()

    def begin(self, health, plan) -> CheckTimer:
        """Start timing one check; its timer fills the check's share as it reports work."""
        return CheckTimer(self, health.health_id, plan.work_units)

    def times(self) -> DoctorTimes:
        with self._lock:
            return DoctorTimes(dict(self._spans), self._preparing, self._saving)

    def _fill(self, health_id: str, steps: int) -> None:
        with self._lock:
            self._running[health_id] = steps
            self._draw()

    def _end(self, health_id: str, started: float) -> None:
        with self._lock:
            self._spans[health_id] = (started, time.monotonic())
            self._running.pop(health_id, None)
            self._ended += 1
            self._draw()

    def _draw(self) -> None:
        if self._bar is not None:
            self._bar.update(self._ended * self._SHARE + sum(self._running.values()))


def _span(spans: Iterable[tuple[float, float]]) -> float:
    """The time from the first start to the last end, so overlapping checks count once."""
    spans = tuple(spans)
    return max(end for _start, end in spans) - min(start for start, _end in spans) if spans else 0.0


def _fix_text(action: str) -> str:
    """A ``fix:`` line's text: guidance that is only "Run `command`." shows as the bare command."""
    command = _SINGLE_COMMAND.fullmatch(action)
    return command.group(1) if command else action


def _changed_text(result: DoctorResult) -> str:
    """What moved during a voided scan, as one sentence without its full stop."""
    checks = {check.check_id: check.name for area in result.areas for check in area.checks}
    phrases: list[str] = []
    plural = False
    for name in result.scan.changed:
        if name in _CHANGED_LABELS:
            phrase, many = _CHANGED_LABELS[name]
        elif name in checks:
            phrase, many = f"what the {checks[name]} check reads", False
        else:
            continue
        phrases.append(phrase)
        plural = plural or many
    if not phrases:
        return "Something Doctor was reading changed while it ran"
    joined = phrases[0] if len(phrases) == 1 else f"{', '.join(phrases[:-1])} and {phrases[-1]}"
    pronoun = 'them' if plural or len(phrases) > 1 else 'it'
    return f"{joined[0].upper()}{joined[1:]} changed while Doctor was reading {pronoun}"


def _render_unfinished(result: DoctorResult, output) -> None:
    """A voided scan: every check shares one cause, so it is said once, with the way forward."""
    reason = next((check.reason_code for area in result.areas for check in area.checks if check.reason_code),
                  'subject_identity_changed')
    if reason == 'subject_identity_unverified':
        detail = "Doctor could not recheck what it had read, so it kept no results. Nothing was found wrong."
    else:
        detail = (f"{_changed_text(result)}. Doctor discards a run when something it is checking changes, "
                  "so no result mixes two versions. Nothing was found wrong.")
    action = action_for_reason(reason)
    term.step('warn', 'Doctor could not finish', detail=detail, fix=_fix_text(action) if action else None,
              persistent=True, stream=output)


def render_human(result: DoctorResult, *, flow, verbose: bool = False, stream=None,
                 times: DoctorTimes | None = None, only_problems: bool = False) -> None:
    """Close Doctor's flow: each area as one row with its time, its problems beneath it, then the counts.

    ``flow`` is the flow the checks ran in, or a child flow inside another
    command's flow, such as setup's final check, which keeps that command's
    verdict. ``times`` holds what :class:`CheckProgress` measured: an area
    shows the span its checks ran. Beneath it are its problems and any passing
    check with a note; ``verbose`` adds every check, passing and not
    applicable, with its own time, and the run's phases. ``only_problems``
    leaves out an area that passed with nothing beneath it, for a command
    whose own verdict already says the checks passed.
    """
    output = stream or sys.stdout
    if result.scan.completeness is ScanCompleteness.INVALIDATED:
        _render_unfinished(result, output)
        flow.finish('failed', title='Not finished · no results kept')
        return
    spans = times.spans if times is not None else {}
    # A spare column keeps a full-width problem line from wrapping on its own.
    width = term.term_width(output) - 1
    for area in result.areas:
        listed = [check for check in area.checks if _listed(check, verbose=verbose)]
        if only_problems and not listed and area.presentation in _QUIET_AREAS:
            continue
        status, detail = _AREA_ROWS[area.presentation]
        spent = _span(spans[check.check_id] for check in area.checks if check.check_id in spans)
        term.step(status, area.name, detail=detail, elapsed=term.fmt_secs(spent) if spent else None,
                  persistent=True, stream=output)
        for check in listed:
            span = spans.get(check.check_id)
            lines = check_lines(check, width=width, verbose=verbose, stream=output,
                                seconds=None if span is None else span[1] - span[0])
            if lines:
                term.block('\n'.join(lines), stream=output, styled=True)
    if verbose and spans:
        phases = (('preparing', times.preparing), ('checks', _span(spans.values())), ('saving', times.saving))
        term.step('info', 'Time', detail=' · '.join(
            f'{name} {term.fmt_secs(seconds)}' for name, seconds in phases if seconds is not None),
            persistent=True, stream=output)
    if verbose and result.diagnostics:
        for name, label in (('findings', 'Finding'), ('repairs', 'Repair'), ('breaches', 'Breach')):
            for item in result.diagnostics.get(name, ()):
                text = ' · '.join(str(item[key]) for key in ('name', 'recipe', 'issue_key', 'state', 'reason_code')
                                   if item.get(key) is not None)
                term.step('info', label, detail=text, persistent=True, stream=output)
        if result.diagnostics.get('truncated'):
            term.step('info', 'Showing at most 20 of each kind', persistent=True, stream=output)
    if result.blocker is not None:
        # What held the run back is its own problem: the checks may have run and only saving failed. The
        # owner stays in JSON; the screen says what happened and how to clear it.
        action = result.blocker.get('action')
        term.step('fail', message_for_reason(result.blocker.get('reason_code')),
                  fix=_fix_text(action) if action else None, persistent=True, stream=output)
    parts = [tally(result.areas)]
    parts.append(_SCAN_STATES.get(result.scan.completeness, ''))
    if not result.evidence_persisted:
        parts.append('results not saved')
    status = "fail" if result.blocker else summary_status(
        result.areas, result.verdict, completed=result.completed,
    )
    flow.finish({'ok': 'complete', 'warn': 'partial', 'fail': 'failed'}[status],
                title=' · '.join(part for part in parts if part) or None)


__all__ = ['ANALYZING', 'TITLE', 'WAITING', 'CheckProgress', 'CheckTimer', 'DoctorTimes', 'check_lines',
           'detail_for_counts', 'message_for_reason', 'summary_status', 'tally', 'render_human']
