"""One owner action for each actionable Doctor finding."""

from __future__ import annotations

from daecore._exclusive_lock import LockFault
from daecore.relay_support.protocol import MODEL_REPAIR_COMMAND
from daecore.runtime_contracts import ACCELERATOR_REPAIR_COMMAND

# `--accelerator` is hidden from help, so the action lists every accepted mode.
_ACCELERATOR_ACTION = f"Run `{ACCELERATOR_REPAIR_COMMAND}`."
_MODEL_REPAIR_ACTION = f"Run `{MODEL_REPAIR_COMMAND}`."
_LOCK_REPAIR_ACTION = f"{LockFault.repair[:1].upper()}{LockFault.repair[1:]}, then rerun `daecore doctor`."
_RECOVERY_ACTION = (
    'Check `daecore status -v` for backup blockers. Let Daecore run idle to create or retry '
    'an automatic checkpoint, then rerun `daecore doctor`. For a separate manual copy, '
    'run `daecore memory backup <path>`.'
)
# Only admitted tests may enable the development key, so the remedy is a real credential store.
_WEAK_KEY_ACTION = "Run Daecore on a host with a working OS credential store; the development key is for tests only."

_REASON_ACTIONS = {
    "background_tasks_failed": "Run `daecore status` for the failed task and its next attempt.",
    "acceleration_not_active": _ACCELERATOR_ACTION,
    "authority_absent": "Run `daecore setup`.",
    "assurance_integrity_failed": (
        "Preserve the affected state and restore a "
        "trusted checkpoint with `daecore memory restore`."
    ),
    "assurance_projection_failed": (
        "Preserve the affected state and "
        "restore a trusted checkpoint with `daecore memory restore`."
    ),
    "assurance_record_unavailable": (
        "Restore read access from the account that owns the Daecore "
        "home; if the encrypted record remains unreadable, restore a trusted "
        "checkpoint with `daecore memory restore`."
    ),
    "breach_active": (
        "Wait a few minutes: Daecore checks again and lifts a page breach once every store "
        "reads without damage. If this stays, preserve the affected state and restore a "
        "trusted checkpoint from before it opened with `daecore memory restore`."
    ),
    "checkpoint_scratch_unavailable": (
        "Free disk space, wait for the other verification to finish, or make sure the verification "
        "scratch folder belongs to your account and no program holds its files, then rerun `daecore doctor`."
    ),
    "classifier_model_unavailable": _MODEL_REPAIR_ACTION,
    "labeling_incomplete": "Run `daecore status` for the labeler's failure and retry progress.",
    "live_updates_degraded": "Run `daecore status` to see what is paused or behind and what each needs.",
    "native_memory_items_skipped": (
        "Run `daecore sources` to see which files were skipped; each imports once it is smaller."
    ),
    "code_reference_files_unstable": (
        "If a file in that project is written constantly, such as a log, add it to the project's ignore "
        "rules. Then rerun `daecore doctor` after the next hourly check."
    ),
    "code_reference_records_unavailable": (
        "Rerun `daecore doctor`. If it repeats, check that the named file in Daecore's folder is readable."
    ),
    "code_reference_round_unaccounted": "Report this with the output of `daecore doctor`; no memory was changed.",
    "code_reference_rounds_unfinished": (
        "If an update or an index rebuild is running, let it finish; otherwise run `daecore restart`. Then rerun "
        "`daecore doctor` after the next hourly check."
    ),
    "code_reference_workspace_unchecked": (
        "Run `daecore status` to see whether the project is available, then rerun `daecore doctor` after the "
        "next hourly check."
    ),
    "configuration_authority_invalid": (
        "Fix `daecore.toml`; Daecore keeps its last accepted settings until the file is valid."
    ),
    "configuration_keys_ignored": "Correct or remove the listed keys in `daecore.toml`.",
    "configuration_authority_missing": "Run `daecore setup`.",
    "configuration_authority_unreadable": "Run `daecore setup --check`.",
    "continuity_evidence_invalid": "Reconnect the MCP client.",
    "continuity_evidence_unavailable": "Run `daecore restart`, then reconnect the MCP client.",
    "doctor_scan_busy": "Retry `daecore doctor` after the active scan finishes.",
    "event_schema_drift": "Review the event-schema details and update Daecore if the writer is outdated.",
    "event_schema_integrity_failed": (
        "Preserve the reported event logs and restore them from a trusted backup."
    ),
    "event_semantics_unverified": (
        "If a provider remains unavailable, "
        "resolve its reported prerequisite before trusting the audit."
    ),
    "event_schema_patch_required": "Update Daecore, then run `daecore doctor`.",
    "host_entry_inside_home": (
        "Run `daecore setup`. If you edited the entry yourself, point it at the relay script setup "
        "names, outside Daecore's folder."
    ),
    "host_entry_names_old_home": (
        "Run `daecore setup`. If you edited the entry yourself, remove its DAECORE_HOME setting and point it "
        "at the relay script setup names."
    ),
    "host_integration_drift": "Run `daecore setup`.",
    "host_model_evidence_missing": (
        "Update the agent app, then run `daecore setup --check` to confirm it connects through the "
        "connection setup installed."
    ),
    "host_plan_failed": "Run `daecore setup --check`.",
    "memory_consistency_failed": "Preserve the affected memory store and restore a verified backup if repair is needed.",
    "memory_projection_pending": "Run `daecore sync`.",
    "memory_word_index_mismatch": "Run `daecore memory rebuild-word-index`, then rerun `daecore doctor`.",
    "missing_intent": "Run `daecore setup`.",
    "model_functional_probe_failed": _MODEL_REPAIR_ACTION,
    "model_probe_unavailable": "Wait for GPU work or memory pressure to clear, then rerun `daecore doctor`.",
    "profile_activation_unfinished": _ACCELERATOR_ACTION,
    "profile_rebuild_pending": "Run `daecore update`.",
    "profile_state_invalid": (
        "Restore access to the execution-profile record. If it is damaged, recover its verified state "
        "from the runtime transaction before rerunning setup; do not delete the record."
    ),
    "profile_suspect_degraded": _ACCELERATOR_ACTION,
    "serving_index_unencrypted": "Run `daecore refresh --all` to rebuild the search index encrypted.",
    "serving_index_unverified": (
        "Run `daecore doctor` again once the search index can be read; if this stays, run `daecore refresh --all`."
    ),
    "recovery_checkpoint_attempt_failed": _RECOVERY_ACTION,
    "recovery_checkpoint_missing": _RECOVERY_ACTION,
    "recovery_checkpoint_restore_failed": _RECOVERY_ACTION,
    "repair_execution_active": "Retry `daecore doctor` after the active operation finishes.",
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
    "home_foreign_owner": (
        "Make your account the owner of the Daecore home folder, then rerun `daecore doctor`."
    ),
    "home_linked": (
        "Open the Daecore home by its real folder path, not through a link, then rerun "
        "`daecore doctor`."
    ),
    "home_ancestor_unsafe": (
        "Remove other accounts' write access to the folders above the Daecore home, then "
        "rerun `daecore doctor`."
    ),
    "home_unopenable": (
        "Give your account access to the Daecore home folder, then rerun `daecore doctor`."
    ),
    "home_posture_exposed": (
        "Limit the Daecore folder, its `relay` folder and `daemon.pid` to your account, "
        "then run `daecore restart`."
    ),
    "home_posture_unverified": (
        "Make the Daecore folder, its `relay` folder and `daemon.pid` readable to your account, "
        "then run `daecore restart` and `daecore doctor`."
    ),
    "transport_credential_unproven": "Run `daecore restart`, then `daecore doctor`.",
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
    "service_unresponsive": "Run `daecore restart`.",
    "storage_breach_detected": (
        "Wait a few minutes: Daecore checks again and lifts a page breach once every store "
        "reads without damage. If this stays, preserve the affected state and restore a "
        "trusted checkpoint from before it opened with `daecore memory restore`."
    ),
    "storage_driver_missing": "Run `daecore update`.",
    "storage_integrity_failed": (
        "Preserve the affected state and restore a "
        "trusted checkpoint with `daecore memory restore`."
    ),
    "storage_weak_key": _WEAK_KEY_ACTION,
    "weak_key_tier": _WEAK_KEY_ACTION,
    "checkpoint_boundary_invalid": (
        "Preserve the Daecore home: the scan could not verify its signed "
        "boundary. Restore a trusted checkpoint with "
        "`daecore memory restore`."
    ),
    "checkpoint_chain_invalid": (
        "Preserve the Daecore home for investigation, then restore a trusted "
        "checkpoint with `daecore memory restore`."
    ),
    "checkpoint_inclusion_failed": (
        "Preserve the Daecore home for investigation, then restore a trusted "
        "checkpoint with `daecore memory restore`."
    ),
    "checkpoint_root_invalid": (
        "Preserve the Daecore home for investigation, then restore a trusted "
        "checkpoint with `daecore memory restore`."
    ),
    "checkpoint_signature_invalid": (
        "Preserve the Daecore home for investigation, then restore a trusted "
        "checkpoint with `daecore memory restore`."
    ),
    "subject_identity_changed": "Run `daecore doctor` again.",
    "subject_identity_unverified": "Make sure Daecore's files can be read, then run `daecore doctor` again.",
    "store_locked": "Restore access to this installation's recorded encryption key; do not create a replacement key.",
    'workspace_registry_unavailable': 'Restore read access to the workspace registry before relying on workspace coverage.',
    'workspace_registry_rename_required': 'rename <home>/config.toml to workspaces.toml with the daemon stopped',
    'insufficient_scratch_space': 'Free temporary disk space, then repeat the diagnosis.',
    'scratch_preflight_failed': 'Restore access to temporary storage, then repeat the diagnosis.',
    'proof_persistence_failed': 'Restore write access to the assurance record; the observations have not been saved.',
    'proof_checkpoint_failed': 'Restore access to assurance checkpoints; the observations have not been sealed.',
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
        return "Resolve the reported prerequisite or provider failure, then repeat the diagnosis."
    return None


__all__ = ["action_for_reason"]
