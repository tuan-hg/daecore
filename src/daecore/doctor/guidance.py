"""One owner action for each actionable Doctor finding.

Each action is what a `fix:` line shows and what Doctor's JSON carries as `action`, so agents read
it too. It uses the words Doctor's own screens use: Daecore's folder, agent apps, an automatic
backup, the health records. A step that ends with Doctor reads "then run `daecore doctor` again".
"""

from __future__ import annotations

from daecore._exclusive_lock import LockFault
from daecore.relay_support.protocol import MODEL_REPAIR_COMMAND
from daecore.runtime_contracts import ACCELERATOR_RECHECK_COMMAND, ACCELERATOR_REPAIR_COMMAND

# `--accelerator` is hidden from help, so the action lists every accepted mode.
_ACCELERATOR_ACTION = f"Run `{ACCELERATOR_REPAIR_COMMAND}`."
_MODEL_REPAIR_ACTION = f"Run `{MODEL_REPAIR_COMMAND}`."
_LOCK_REPAIR_ACTION = f"{LockFault.repair[:1].upper()}{LockFault.repair[1:]}, then run `daecore doctor` again."
_RECOVERY_ACTION = (
    'Run `daecore status -v` to see what blocks backups, and leave Daecore idle so it can make or retry an '
    'automatic backup; then run `daecore doctor` again. For a separate copy, run `daecore memory backup <path>`.'
)
# Damage Doctor found: keep what is there for investigation, then go back to a backup.
_KEEP_AND_RESTORE_ACTION = (
    "Keep a copy of Daecore's folder, then restore a verified backup with `daecore memory restore`."
)
# An open breach: one from a damaged page clears once the monitor reads every store again, so waiting comes first.
_BREACH_ACTION = (
    "Wait a few minutes: a damaged page clears once Daecore reads every store again without damage. "
    "If this stays, keep a copy of Daecore's folder and restore a verified backup from before it began with "
    "`daecore memory restore`."
)
# Only admitted tests may enable the development key, so the remedy is a real credential store.
_WEAK_KEY_ACTION = (
    "Run Daecore on a device with a working operating-system credential store; the development key is for "
    "tests only."
)
_CHECK_FAILED_ACTION = "Fix what the check reports, then run `daecore doctor` again."
# A state no Daecore command writes, so only a defect or a hand edit produces it.
_REPORT_ACTION = "Report this with the output of `daecore doctor`."
# A check that broke while it ran; running it again tells a passing fault from a defect.
_RETRY_OR_REPORT_ACTION = "Run `daecore doctor` again; if this stays, report it with the output of `daecore doctor`."
# Daecore checks the document reader's sandbox at every start until it holds.
_SANDBOX_RECHECK_ACTION = (
    "Run `daecore restart`; Daecore checks the sandbox again when it starts. If this stays, report it with the "
    "output of `daecore doctor`."
)

_REASON_ACTIONS = {
    "background_tasks_failed": "Run `daecore status` to see the failed task and when it runs next.",
    # Starting Daecore replaces a schedule it cannot read with a fresh one.
    "background_state_invalid": "Run `daecore restart`; Daecore rebuilds the schedule when it starts.",
    "background_state_unavailable": _REPORT_ACTION,
    "decoder_level_below": _SANDBOX_RECHECK_ACTION,
    "decoder_level_unverified": _SANDBOX_RECHECK_ACTION,
    "event_schema_probe_crashed": _RETRY_OR_REPORT_ACTION,
    "host_integration_not_installed": "Run `daecore setup` to connect your agent apps.",
    "invalid_intent": _REPORT_ACTION,
    # A finished full refresh clears every pause, the unreadable record included.
    "live_updates_state_invalid": "Run `daecore refresh --all`; a finished refresh clears the record.",
    "model_policy_invalid": _REPORT_ACTION,
    "required_capability_disabled": _REPORT_ACTION,
    "storage_authority_invalid": _KEEP_AND_RESTORE_ACTION,
    "storage_authority_unreadable": (
        "Restore read access from the account that owns Daecore's folder; if the metadata store still cannot be "
        "read, restore a verified backup with `daecore memory restore`."
    ),
    # Doctor's own read of the key can fail while the service holds it, so a restart could stop a working service.
    "storage_external_block": (
        "Make sure you are signed in to this account so its credential store answers, then run `daecore doctor` "
        "again."
    ),
    "storage_probe_crashed": _RETRY_OR_REPORT_ACTION,
    "storage_probe_degraded": _RETRY_OR_REPORT_ACTION,
    "acceleration_device_refused": f"Update the GPU driver, then run `{ACCELERATOR_RECHECK_COMMAND}`.",
    "acceleration_not_active": _ACCELERATOR_ACTION,
    "acceleration_recheck_due": f"Run `{ACCELERATOR_RECHECK_COMMAND}`.",
    "authority_absent": "Run `daecore setup`.",
    "assurance_integrity_failed": _KEEP_AND_RESTORE_ACTION,
    "assurance_projection_failed": _KEEP_AND_RESTORE_ACTION,
    "assurance_record_unavailable": (
        "Restore read access from the account that owns Daecore's folder; if the health records still cannot "
        "be read, restore a verified backup with `daecore memory restore`."
    ),
    "breach_active": _BREACH_ACTION,
    "checkpoint_scratch_unavailable": (
        "Free disk space, let any other check finish, or make sure your account owns Daecore's temporary check "
        "folder and no program holds its files; then run `daecore doctor` again."
    ),
    "live_updates_degraded": "Run `daecore status` to see what is paused or behind and what each needs.",
    "native_memory_items_skipped": (
        "Fix what each detail names, such as saving a note as UTF-8; Daecore syncs a file again once it changes, "
        "and a file left as it is stays skipped."
    ),
    "native_memory_sync_failed": (
        "Fix what each detail names, such as a file Daecore cannot read. Daecore tries again when the file changes "
        "and at its next scheduled sync; `daecore sync` tries now and shows the full error."
    ),
    "search_timeouts_repeating": (
        "The details name the step that used most of each search's time. Run `daecore restart` to clear work "
        "stuck in that step; a search that answers in time ends this warning."
    ),
    "code_reference_files_unstable": (
        "If a program keeps replacing files in that project, such as a build, add them to the project's ignore "
        "rules; then run `daecore doctor` again after the next hourly check."
    ),
    "code_reference_records_unavailable": (
        "Run `daecore doctor` again. If this repeats, check that the file it names in Daecore's folder can be read."
    ),
    "code_reference_round_unaccounted": "Report this with the output of `daecore doctor`; no memory was changed.",
    "code_reference_rounds_unfinished": (
        "If an update or an index rebuild is running, let it finish; otherwise run `daecore restart`. Then run "
        "`daecore doctor` again after the next hourly check."
    ),
    "code_reference_workspace_unchecked": (
        "Run `daecore status` to see whether the project is available, then run `daecore doctor` again after "
        "the next hourly check."
    ),
    "configuration_authority_invalid": (
        "Fix `daecore.toml`; Daecore keeps its last accepted settings until the file is valid."
    ),
    "configuration_keys_ignored": "Correct or remove the listed keys in `daecore.toml`.",
    "configuration_authority_oversized": "Make `daecore.toml` smaller than 1 MiB, then run `daecore doctor` again.",
    "configuration_authority_missing": "Run `daecore setup`.",
    "configuration_authority_unreadable": "Run `daecore setup --check`.",
    "continuity_evidence_invalid": "Reconnect your agent app.",
    "continuity_evidence_unavailable": "Run `daecore restart`, then reconnect your agent app.",
    "doctor_scan_busy": "Wait for it to finish, then run `daecore doctor` again.",
    "event_schema_drift": "Read the check's details, and update Daecore if an older version wrote these entries.",
    "event_schema_integrity_failed": (
        "Keep a copy of the event logs Doctor names, and restore them from a verified backup."
    ),
    "event_semantics_unverified": (
        "If a check stays unavailable, fix what it reports before you rely on the health records."
    ),
    "event_schema_patch_required": "Update Daecore, then run `daecore doctor` again.",
    "host_entry_inside_home": (
        "Run `daecore setup`. If you edited the entry yourself, point it at the connection command setup "
        "names, outside Daecore's folder."
    ),
    "host_entry_names_old_home": (
        "Run `daecore setup`. If you edited the entry yourself, remove its DAECORE_HOME setting and point it "
        "at the connection command setup names."
    ),
    "host_integration_drift": "Run `daecore setup`.",
    "host_model_evidence_missing": (
        "Update the agent app, then run `daecore setup --check` to confirm it connects through the "
        "connection setup installed."
    ),
    "host_model_evidence_unavailable": (
        "Run `daecore doctor` again. If this persists, check that Daecore can read mcp_events.jsonl and its older copies."
    ),
    "host_plan_failed": "Run `daecore setup --check`.",
    "memory_consistency_failed": (
        "Keep a copy of the affected memory store, and restore a verified backup if it needs repair."
    ),
    "memory_projection_pending": "Run `daecore sync`.",
    # Forgetting takes only saved memories: syncing again does not repair an imported one.
    "memory_record_unreadable": (
        "To remove one whose ID starts with `mem_`, run `daecore forget` with that ID. To get one back, restore a "
        "backup from before the damage with `daecore memory restore`; that also undoes everything saved since the backup."
    ),
    "memory_word_index_mismatch": "Run `daecore memory rebuild-word-index`, then run `daecore doctor` again.",
    "missing_intent": "Run `daecore setup`.",
    "model_functional_probe_failed": _MODEL_REPAIR_ACTION,
    "model_probe_unavailable": "Wait until other GPU work ends or memory frees up, then run `daecore doctor` again.",
    "profile_activation_unfinished": _ACCELERATOR_ACTION,
    "profile_rebuild_pending": "Run `daecore update`.",
    "profile_state_invalid": (
        "Restore access to the saved hardware profile. If it is damaged, recover it from the runtime "
        "transaction before you run setup again; do not delete it."
    ),
    "profile_suspect_degraded": _ACCELERATOR_ACTION,
    "serving_index_unencrypted": "Run `daecore refresh --all` to rebuild the search index encrypted.",
    "serving_index_unverified": (
        "Run `daecore doctor` again once the search index can be read; if this stays, run `daecore refresh --all`."
    ),
    "recovery_checkpoint_attempt_failed": _RECOVERY_ACTION,
    "recovery_checkpoint_missing": _RECOVERY_ACTION,
    "recovery_checkpoint_restore_failed": _RECOVERY_ACTION,
    "required_model_missing": _MODEL_REPAIR_ACTION,
    "retrieval_generation_inconsistent": "Run `daecore refresh --all`.",
    'workspace_files_need_attention': 'Run `daecore sources`.',
    'workspace_folders_overdue': 'Run `daecore sources`.',
    "retrieval_generation_missing": "Run `daecore refresh --all`.",
    "retrieval_index_unusable": "Run `daecore refresh --all`.",
    "runtime_artifacts_stale": "Run `daecore update`.",
    "runtime_artifacts_unavailable": "Run `daecore update`.",
    "runtime_pointer_broken": "Run `daecore update`.",
    "runtime_provider_execution_failed": _ACCELERATOR_ACTION,
    "runtime_provider_shadowed": _ACCELERATOR_ACTION,
    "runtime_provider_unavailable": _ACCELERATOR_ACTION,
    "runtime_provider_unsupported": _ACCELERATOR_ACTION,
    "service_identity_missing": "Run `daecore restart`.",
    # Setup makes a home your account owns private once you approve.
    "home_unsafe": "Run `daecore setup`.",
    # Setup records the folder DAECORE_HOME names; Doctor changes nothing.
    "home_location_record_damaged": (
        "Run `daecore setup` once with DAECORE_HOME set to Daecore's folder, then remove the variable."
    ),
    "home_location_override_disagrees": (
        "Remove DAECORE_HOME. To keep the folder it names, run `daecore setup` once with it set first."
    ),
    "home_foreign_owner": "Make your account the owner of Daecore's folder, then run `daecore doctor` again.",
    "home_linked": "Use Daecore's folder by its real path, not through a link, then run `daecore doctor` again.",
    "home_ancestor_unsafe": (
        "Remove other accounts' write access to the folders above Daecore's folder, then run `daecore doctor` "
        "again."
    ),
    "home_unopenable": "Give your account access to Daecore's folder, then run `daecore doctor` again.",
    "home_posture_exposed": (
        "Limit Daecore's folder, its `relay` folder and `daemon.pid` to your account, "
        "then run `daecore restart`."
    ),
    "home_posture_unverified": (
        "Make Daecore's folder, its `relay` folder and `daemon.pid` readable to your account, "
        "then run `daecore restart` and `daecore doctor`."
    ),
    "transport_credential_unproven": "Run `daecore restart`, then run `daecore doctor` again.",
    "service_busy": (
        "Run `daecore doctor` again once current work, such as model warm-up, finishes."
    ),
    "service_models_not_serving": (
        "Daecore retries each on later use, after any wait. If one keeps failing, check the "
        "hardware and model results in this section."
    ),
    "service_not_checked": "Run `daecore doctor` again once the Background service check passes.",
    "service_probe_failed": "Run `daecore restart`.",
    "service_runtime_stale": "Run `daecore restart`.",
    "service_start_blocked": "Run `daecore setup`.",
    "service_unresponsive": "Run `daecore restart`.",
    "storage_breach_detected": _BREACH_ACTION,
    "storage_driver_missing": "Run `daecore update`.",
    "storage_integrity_failed": _KEEP_AND_RESTORE_ACTION,
    "storage_weak_key": _WEAK_KEY_ACTION,
    "weak_key_tier": _WEAK_KEY_ACTION,
    "checkpoint_boundary_invalid": _KEEP_AND_RESTORE_ACTION,
    "checkpoint_chain_invalid": _KEEP_AND_RESTORE_ACTION,
    "checkpoint_inclusion_failed": _KEEP_AND_RESTORE_ACTION,
    "checkpoint_root_invalid": _KEEP_AND_RESTORE_ACTION,
    "checkpoint_signature_invalid": _KEEP_AND_RESTORE_ACTION,
    "subject_identity_changed": "Run `daecore doctor` again.",
    "subject_identity_unverified": "Make sure Daecore's files can be read, then run `daecore doctor` again.",
    "store_locked": "Restore access to this installation's recorded encryption key; do not create a replacement key.",
    'workspace_registry_unavailable': (
        'Restore read access to the workspace list before you rely on which workspaces are covered.'
    ),
    'workspace_registry_rename_required': 'With Daecore stopped, rename <home>/config.toml to workspaces.toml.',
    'insufficient_scratch_space': 'Free temporary disk space, then run `daecore doctor` again.',
    'scratch_preflight_failed': 'Restore access to temporary disk space, then run `daecore doctor` again.',
    'proof_persistence_failed': (
        "Make Daecore's health records writable again, then run `daecore doctor` again; this run's results were "
        "not saved."
    ),
    'proof_checkpoint_failed': (
        "Make the checkpoints of Daecore's health records writable again, then run `daecore doctor` again; this "
        "run's results were not sealed."
    ),
    # A check that met a failed coordination lock.
    'operation_lock_failed': _LOCK_REPAIR_ACTION,
    'lifecycle_lock_failed': _LOCK_REPAIR_ACTION,
    'execution_queue_lock_failed': _LOCK_REPAIR_ACTION,
}


def action_for_reason(reason_code: str | None) -> str | None:
    """Return the owning command or closed manual action, never a repair alias."""
    if reason_code in {None, "operator_disabled", "recovery_not_yet_applicable"}:
        return None
    action = _REASON_ACTIONS.get(reason_code)
    if action is not None:
        return action
    if reason_code in {
        "provider_crashed",
        "provider_invalid",
        "provider_missing",
        "provider_planning_failed",
        "provider_timed_out",
    }:
        return _CHECK_FAILED_ACTION
    return None


__all__ = ["action_for_reason"]
