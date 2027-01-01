"""Everything Doctor can report: what it says, the numbers beside it and what clears it.

`fix` is what a `fix:` line shows and what Doctor's JSON carries as `action`, so agents read it too. It uses
the words Doctor's own screens use: Daecore's folder, agent apps, an automatic backup, the health records. A
step that ends with Doctor reads "then run `daecore doctor` again". A choice or a normal state has no fix.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import NamedTuple

from daecore._exclusive_lock import LockFault
from daecore.relay_support.protocol import MODEL_REPAIR_COMMAND
from daecore.runtime_contracts import ACCELERATOR_RECHECK_COMMAND, ACCELERATOR_REPAIR_COMMAND


class Count(NamedTuple):
    """One of a check's numbers, with its words for one and for more."""

    key: str
    one: str
    many: str
    when_zero: bool = False


@dataclass(frozen=True, slots=True)
class Finding:
    """One reason a check gives, as a person reads it."""

    message: str | None = None
    fix: str | None = None
    counts: tuple[Count, ...] = ()


# `--accelerator` is hidden from help, so the action lists every accepted mode.
_ACCELERATOR_FIX = f"Run `{ACCELERATOR_REPAIR_COMMAND}`."
_MODEL_REPAIR_FIX = f"Run `{MODEL_REPAIR_COMMAND}`."
_LOCK_REPAIR_FIX = f"{LockFault.repair[:1].upper()}{LockFault.repair[1:]}, then run `daecore doctor` again."
_RECOVERY_FIX = (
    'Run `daecore status -v` to see what blocks backups, and leave Daecore idle so it can make or retry an '
    'automatic backup; then run `daecore doctor` again. For a separate copy, run `daecore memory backup <path>`.'
)
# Damage Doctor found: keep what is there for investigation, then go back to a backup.
_KEEP_AND_RESTORE_FIX = (
    "Keep a copy of Daecore's folder, then restore a verified backup with `daecore memory restore`."
)
# An open breach: one from a damaged page clears once the monitor reads every store again, so waiting comes first.
_BREACH_FIX = (
    "Wait a few minutes: a damaged page clears once Daecore reads every store again without damage. "
    "If this stays, keep a copy of Daecore's folder and restore a verified backup from before it began with "
    "`daecore memory restore`."
)
# Only admitted tests may enable the development key, so the remedy is a real credential store.
_WEAK_KEY_FIX = (
    "Run Daecore on a device with a working operating-system credential store; the development key is for "
    "tests only."
)
_CHECK_FAILED_FIX = "Fix what the check reports, then run `daecore doctor` again."
# A state no Daecore command writes, so only a defect or a hand edit produces it.
_REPORT_FIX = "Report this with the output of `daecore doctor`."
# A check that broke while it ran; running it again tells a passing fault from a defect.
_RETRY_OR_REPORT_FIX = "Run `daecore doctor` again; if this stays, report it with the output of `daecore doctor`."
# Daecore checks the document reader's sandbox at every start until it holds.
_SANDBOX_RECHECK_FIX = (
    "If a detail says what stopped the setup, do what it says. Then run `daecore restart`, which sets the sandbox "
    "up and checks it again. If this stays, report it with the output of `daecore doctor`."
)
# Every code reference problem's numbers show under whichever one Doctor names first.
_CODE_REFERENCE_COUNTS = (
    Count("miscounted_checks", "recent check whose results did not match its names",
          "recent checks whose results did not match their names"),
    Count("unfinished_checks", "unfinished check since the last finished one",
          "unfinished checks since the last finished one"),
    Count("unchecked_workspaces", "project unchecked", "projects unchecked"),
    Count("blocked_workspaces", "project with a name blocked by a file being written",
          "projects with a name blocked by a file being written"),
)

FINDINGS: dict[str, Finding] = {
    # Installation & settings
    "configuration_authority_invalid": Finding(
        "The settings file is invalid.",
        fix="Fix `daecore.toml`; Daecore keeps its last accepted settings until the file is valid.",
    ),
    "configuration_authority_missing": Finding("The settings file is missing.", fix="Run `daecore setup`."),
    "configuration_authority_oversized": Finding(
        "The settings file is larger than 1 MiB, more than Doctor checks.",
        fix="Make `daecore.toml` smaller than 1 MiB, then run `daecore doctor` again.",
    ),
    "configuration_authority_unreadable": Finding(
        "The settings file could not be read.",
        fix="Run `daecore setup --check`.",
    ),
    "configuration_workspaces_differ": Finding(
        "The settings file and the workspace list do not name the same workspaces, so the settings do not load.",
        fix="Do what the message here says, then run `daecore doctor` again.",
    ),
    "workspace_registry_unavailable": Finding(
        "The workspace list cannot be used, so the settings do not load.",
        fix="Do what the message here says, then run `daecore doctor` again.",
    ),
    # For the checks that need the settings; the settings check gives the cause.
    "configuration_not_loaded": Finding(
        "Daecore's settings do not load, so this check could not run.",
        fix="Do what the Settings file check says, then run `daecore doctor` again.",
    ),
    "configuration_keys_ignored": Finding(
        "The settings file has keys this version ignores.",
        fix="Correct or remove the listed keys in `daecore.toml`.",
    ),
    "decoder_level_below": Finding(
        "The document reader's sandbox does not hold on this device, so reading PDF, Word, PowerPoint and HTML "
        "files is paused. Passages read earlier stay searchable.",
        fix=_SANDBOX_RECHECK_FIX,
    ),
    "decoder_level_unmanaged": Finding(
        "Daecore is running from a package without its own runtime, so the document reader's sandbox cannot be "
        "set up and reading PDF, Word, PowerPoint and HTML files is paused. Passages read earlier stay "
        "searchable.",
    ),
    "decoder_level_unverified": Finding(
        "Daecore has not confirmed the document reader's sandbox on this device, so reading PDF, Word, PowerPoint "
        "and HTML files is paused. Passages read earlier stay searchable.",
        fix=_SANDBOX_RECHECK_FIX,
    ),
    "home_ancestor_unsafe": Finding(
        "Other accounts can change a folder above Daecore's folder, so Daecore will not write there.",
        fix=(
            "Remove other accounts' write access to the folders above Daecore's folder, then run `daecore doctor` "
            "again."
        ),
    ),
    "home_foreign_owner": Finding(
        "Another account owns Daecore's folder, so Daecore will not write there.",
        fix="Make your account the owner of Daecore's folder, then run `daecore doctor` again.",
    ),
    "home_linked": Finding(
        "Daecore's folder is reached through a link or is not a real folder, so Daecore will not write there.",
        fix="Use Daecore's folder by its real path, not through a link, then run `daecore doctor` again.",
    ),
    "home_location_override_disagrees": Finding(
        "DAECORE_HOME names a different folder than the recorded location, and it wins wherever it is set.",
        fix="Remove DAECORE_HOME. To keep the folder it names, run `daecore setup` once with it set first.",
    ),
    # Setup records the folder DAECORE_HOME names; Doctor changes nothing.
    "home_location_record_damaged": Finding(
        "The record of Daecore's location is damaged, so programs without DAECORE_HOME cannot find Daecore.",
        fix="Run `daecore setup` once with DAECORE_HOME set to Daecore's folder, then remove the variable.",
    ),
    "home_unopenable": Finding(
        "Daecore cannot open its folder, so it will not write there.",
        fix="Give your account access to Daecore's folder, then run `daecore doctor` again.",
    ),
    # Setup makes a home your account owns private once you approve.
    "home_unsafe": Finding(
        "Other accounts can change Daecore's folder, so Daecore will not write there.",
        fix="Run `daecore setup`.",
    ),
    "runtime_artifacts_stale": Finding(
        "The agent connection or the daecore command does not match the installed version.",
        fix="Run `daecore update`.",
        counts=(
            Count("stale_artifacts", "outdated program file", "outdated program files"),
            Count("checked_artifacts", "file checked", "files checked"),
        ),
    ),
    "runtime_artifacts_unavailable": Finding(
        "The installed program is missing files that agent apps need to connect.",
        fix="Run `daecore update`.",
    ),
    "runtime_pointer_broken": Finding(
        "The record of which installed program to run names one that is not installed.",
        fix="Run `daecore update`.",
    ),

    # Models & hardware
    "acceleration_declined": Finding("You chose the CPU profile, so no accelerator is used."),
    "acceleration_device_refused": Finding(
        "The GPU cannot run Daecore's models on its current driver, so they run on the CPU.",
        fix=f"Update the GPU driver, then run `{ACCELERATOR_RECHECK_COMMAND}`.",
    ),
    "acceleration_hardware_unavailable": Finding("No supported accelerator was found on this device."),
    "acceleration_measured_cpu": Finding(
        "Setup timed the GPU against the CPU and kept the CPU, because the GPU was not clearly faster.",
    ),
    "acceleration_not_active": Finding(
        "This device has an accelerator, but the models run on the CPU.",
        fix=_ACCELERATOR_FIX,
    ),
    "acceleration_recheck_due": Finding(
        "The GPU should be timed against the CPU again to choose where models run.",
        fix=f"Run `{ACCELERATOR_RECHECK_COMMAND}`.",
    ),
    "model_functional_probe_failed": Finding(
        "A model failed its test run.",
        fix=_MODEL_REPAIR_FIX,
        counts=(
            Count("failed_model_probes", "failed model test", "failed model tests"),
            Count("probed_models", "execution route tested", "execution routes tested"),
        ),
    ),
    "model_policy_invalid": Finding(
        "The configured model is not allowed by the active model policy.",
        fix=_REPORT_FIX,
    ),
    "model_probe_unavailable": Finding(
        "The model test could not finish, because the accelerator was busy or out of memory.",
        fix="Wait until other GPU work ends or memory frees up, then run `daecore doctor` again.",
    ),
    "profile_activation_unfinished": Finding(
        "The hardware profile you chose did not finish activating.",
        fix=_ACCELERATOR_FIX,
    ),
    "profile_rebuild_pending": Finding(
        "An interrupted update left a change of hardware profile unfinished.",
        fix="Run `daecore update`.",
    ),
    "profile_state_invalid": Finding(
        "The saved hardware profile cannot be read, so the models run on the CPU.",
        fix=(
            "Restore access to the saved hardware profile. If it is damaged, recover it from the runtime "
            "transaction before you run setup again; do not delete it."
        ),
    ),
    "profile_suspect_degraded": Finding(
        "The hardware profile is marked suspect after a runtime or accelerator failure; a suspect search model "
        "tries again on its own.",
        fix=_ACCELERATOR_FIX,
    ),
    "required_model_missing": Finding("A required model is missing or incomplete.", fix=_MODEL_REPAIR_FIX),
    "runtime_provider_execution_failed": Finding(
        "The configured accelerator failed a test run.",
        fix=_ACCELERATOR_FIX,
    ),
    "runtime_provider_shadowed": Finding(
        "Another ONNX Runtime package is masking the accelerator.",
        fix=_ACCELERATOR_FIX,
    ),
    "runtime_provider_unavailable": Finding("The configured model runtime is not available.", fix=_ACCELERATOR_FIX),
    "runtime_provider_unsupported": Finding(
        "The installed ONNX Runtime offers DirectML, which is not supported.",
        fix=_ACCELERATOR_FIX,
    ),
    "service_models_not_serving": Finding(
        "One or more models in the running Daecore are failing or recovering; the work they do may be incomplete "
        "until they run successfully again.",
        fix=(
            "Daecore retries each on later use, after any wait. If one keeps failing, check the hardware and "
            "model results in this section."
        ),
    ),

    # Storage & encryption
    "serving_index_unencrypted": Finding(
        "The search index Daecore serves is not encrypted.",
        fix="Run `daecore refresh --all` to rebuild the search index encrypted.",
    ),
    "serving_index_unverified": Finding(
        "Daecore could not confirm that the search index it serves is encrypted.",
        fix=(
            "Run `daecore doctor` again once the search index can be read; if this stays, run "
            "`daecore refresh --all`."
        ),
    ),
    "storage_authority_invalid": Finding(
        "Daecore's metadata store (meta.enc) is empty or not a file.",
        fix=_KEEP_AND_RESTORE_FIX,
    ),
    "storage_authority_unreadable": Finding(
        "Daecore's metadata store (meta.enc) could not be read.",
        fix=(
            "Restore read access from the account that owns Daecore's folder; if the metadata store still cannot "
            "be read, restore a verified backup with `daecore memory restore`."
        ),
    ),
    "storage_breach_detected": Finding(
        "Encrypted storage failed a security integrity check.",
        fix=_BREACH_FIX,
        counts=(
            Count("breaches", "security breach", "security breaches"),
            Count("findings", "storage check", "storage checks"),
        ),
    ),
    "storage_driver_missing": Finding(
        "The installed program is missing its storage driver, so it cannot open encrypted storage.",
        fix="Run `daecore update`.",
    ),
    # Doctor's own read of the key can fail while the service holds it, so a restart could stop a working service.
    "storage_external_block": Finding(
        "The operating system's credential store did not answer, so Daecore could not open encrypted storage.",
        fix=(
            "Make sure you are signed in to this account so its credential store answers, then run "
            "`daecore doctor` again."
        ),
        counts=(
            Count("external_blocks", "blocked check", "blocked checks"),
            Count("findings", "storage check", "storage checks"),
        ),
    ),
    "storage_integrity_failed": Finding(
        "Encrypted storage failed its structural integrity check.",
        fix=_KEEP_AND_RESTORE_FIX,
        counts=(
            Count("failures", "failed check", "failed checks"),
            Count("findings", "storage check", "storage checks"),
        ),
    ),
    "storage_not_initialized": Finding("Encrypted storage has not been created yet."),
    "storage_probe_crashed": Finding("The encrypted storage check could not finish.", fix=_RETRY_OR_REPORT_FIX),
    "storage_probe_degraded": Finding(
        "The encrypted storage check returned incomplete results.",
        fix=_RETRY_OR_REPORT_FIX,
        counts=(
            Count("warnings", "warning", "warnings"),
            Count("findings", "storage check", "storage checks"),
        ),
    ),
    "storage_weak_key": Finding(
        "Encrypted storage has only the development key, which anyone on this device can recompute, so its stores "
        "were not inspected.",
        fix=_WEAK_KEY_FIX,
    ),
    "weak_key_tier": Finding(
        "Encrypted storage has only the development key, which anyone on this device can recompute.",
        fix=_WEAK_KEY_FIX,
    ),

    # Memory store
    "code_reference_files_unstable": Finding(
        "In a project, a file that keeps changing left a code reference unresolved in each of the last 24 code "
        "reference checks.",
        fix=(
            "If a program keeps replacing files in that project, such as a build, add them to the project's "
            "ignore rules; then run `daecore doctor` again after the next hourly check."
        ),
        counts=_CODE_REFERENCE_COUNTS,
    ),
    "code_reference_records_unavailable": Finding(
        "The records of the code reference checks could not be read.",
        fix=(
            "Run `daecore doctor` again. If this repeats, check that the file it names in Daecore's folder can be "
            "read."
        ),
    ),
    "code_reference_round_unaccounted": Finding(
        "A code reference check's results did not match the names it set out to check: a Daecore defect. It "
        "published nothing, so the previous results still show.",
        fix="Report this with the output of `daecore doctor`; no memory was changed.",
        counts=_CODE_REFERENCE_COUNTS,
    ),
    "code_reference_rounds_unfinished": Finding(
        "Code reference checks keep ending before they finish.",
        fix=(
            "If an update or an index rebuild is running, let it finish; otherwise run `daecore restart`. Then "
            "run `daecore doctor` again after the next hourly check."
        ),
        counts=_CODE_REFERENCE_COUNTS,
    ),
    "code_reference_workspace_unchecked": Finding(
        "The last 24 finished code reference checks could not check a project.",
        fix=(
            "Run `daecore status` to see whether the project is available, then run `daecore doctor` again after "
            "the next hourly check."
        ),
        counts=_CODE_REFERENCE_COUNTS,
    ),
    "memory_consistency_failed": Finding(
        "Stored memory links reference data that no longer exists.",
        fix="Keep a copy of the affected memory store, and restore a verified backup if it needs repair.",
        counts=(
            Count("consistency_faults", "consistency fault", "consistency faults"),
            Count("records", "record", "records"),
        ),
    ),
    "memory_not_initialized": Finding("The memory store has not been created yet."),
    "memory_projection_pending": Finding("Some memory changes are not searchable yet.", fix="Run `daecore sync`."),
    # Forgetting takes only saved memories: syncing again does not repair an imported one.
    "memory_record_unreadable": Finding(
        "Daecore cannot read some memories, so it keeps them but leaves them out of results.",
        fix=(
            "To remove one whose ID starts with `mem_`, run `daecore forget` with that ID. To get one back, "
            "restore a backup from before the damage with `daecore memory restore`; that also undoes everything "
            "saved since the backup."
        ),
        counts=(
            Count("holds", "unreadable memory", "unreadable memories"),
            Count("records", "record", "records"),
        ),
    ),
    "memory_word_index_mismatch": Finding(
        "The word index that exact-word search reads lists different memories than the store holds.",
        fix="Run `daecore memory rebuild-word-index`, then run `daecore doctor` again.",
        counts=(
            Count("word_index_faults", "memory missing from or left over in the word index",
                  "memories missing from or left over in the word index"),
            Count("records", "record", "records"),
        ),
    ),

    # Search index
    "retrieval_generation_inconsistent": Finding(
        "Parts of the search index do not match each other.",
        fix="Run `daecore refresh --all`.",
        counts=(
            Count("fts_faults", "word index mismatch", "word index mismatches"),
            Count("payload_faults", "shared retrieval payload fault", "shared retrieval payload faults"),
            Count("authority_hash_faults", "passage settings mismatch", "passage settings mismatches"),
            Count("workspace_ledger_faults", "missing workspace ledger row", "missing workspace ledger rows"),
            Count("source_coverage_faults", "source-coverage fault", "source-coverage faults"),
            Count("functional_probe_faults", "failed search test", "failed search tests"),
            Count("publication_faults", "publication fault", "publication faults"),
            Count("chunks", "indexed passage", "indexed passages"),
            Count("sources", "source", "sources"),
        ),
    ),
    "retrieval_generation_missing": Finding(
        "There is no search index to serve.",
        fix="Run `daecore refresh --all`.",
    ),
    "index_not_checked": Finding(
        "Not checked, because Daecore could not read the search index; the Index integrity check says why.",
        fix="Run `daecore doctor` again once the Index integrity check passes.",
    ),
    # An update cannot help: it has to read the index it holds before it may pause Daecore.
    "retrieval_index_format_unknown": Finding(
        "This version of Daecore cannot read the file that says which search index to use.",
        fix=(
            "Delete the file named here, then run `daecore refresh --all`. Daecore builds the index again from your "
            "files and memories."
        ),
    ),
    "retrieval_index_unusable": Finding(
        "The search index is damaged or was built for other models; Daecore refuses requests until it is rebuilt.",
        fix="Run `daecore refresh --all`.",
    ),
    "search_timeouts_repeating": Finding(
        "Searches keep running out of time, so agents and `daecore search` get no results.",
        fix=(
            "The details name the step that used most of each search's time. Run `daecore restart` to clear work "
            "stuck in that step; a search that answers in time ends this warning."
        ),
        counts=(Count("search_timeouts", "search timed out in a row", "searches timed out in a row"),),
    ),
    "workspace_files_need_attention": Finding(
        "Some files need attention.",
        fix="Run `daecore sources`.",
        counts=(
            Count("overdue_files", "file pending for more than 24 hours", "files pending for more than 24 hours"),
            Count("fixable_files", "left-out file you can repair", "left-out files you can repair"),
        ),
    ),
    "workspace_folders_overdue": Finding(
        "Daecore has not listed some folders for more than 24 hours.",
        fix="Run `daecore sources`.",
        counts=(
            Count("unlisted_folders", "folder Daecore cannot list", "folders Daecore cannot list"),
            Count("overdue_folders", "for more than 24 hours", "for more than 24 hours"),
        ),
    ),
    "workspace_leftovers": Finding(
        "The search index still holds files of a workspace that the workspace list no longer names.",
        fix=(
            "Run the `daecore remove` command shown here. It clears what is left of the workspace and keeps saved "
            "memories and the original files."
        ),
        counts=(Count("leftover_workspaces", "workspace left over", "workspaces left over"),),
    ),
    "workspace_rules_pending": Finding(
        "The search index does not follow the current file rules of every workspace yet.",
        fix="Run `daecore sync`.",
        counts=(Count("workspaces_owing_rules", "workspace to update", "workspaces to update"),),
    ),
    "workspace_folders_unlisted": Finding(
        counts=(Count("unlisted_folders", "folder Daecore cannot list", "folders Daecore cannot list"),),
    ),

    # Background services
    # Starting Daecore replaces a schedule it cannot read with a fresh one.
    "background_state_invalid": Finding(
        "The saved state of scheduled tasks is damaged.",
        fix="Run `daecore restart`; Daecore rebuilds the schedule when it starts.",
    ),
    "background_state_unavailable": Finding(
        "The saved state of scheduled tasks could not be read.",
        fix=_REPORT_FIX,
    ),
    "background_tasks_failed": Finding(
        "A scheduled task failed on its last attempt; Daecore retries it on schedule.",
        fix="Run `daecore status` to see the failed task and when it runs next.",
        counts=(Count("failed_tasks", "failed background task", "failed background tasks"),),
    ),
    "continuity_evidence_invalid": Finding(
        "The record of agent connections is damaged.",
        fix="Reconnect your agent app.",
    ),
    "continuity_evidence_unavailable": Finding(
        "Doctor could not check the agent connections.",
        fix="Run `daecore restart`, then reconnect your agent app.",
    ),
    "continuity_shadow_pending": Finding("A recent handover of an agent connection is not confirmed yet."),
    "home_posture_exposed": Finding(
        "Other accounts can open Daecore's private files.",
        fix=(
            "Limit Daecore's folder, its `relay` folder and `daemon.pid` to your account, then run "
            "`daecore restart`."
        ),
    ),
    "home_posture_unverified": Finding(
        "Daecore could not check who can open its private files, so they are not proven private.",
        fix=(
            "Make Daecore's folder, its `relay` folder and `daemon.pid` readable to your account, then run "
            "`daecore restart` and `daecore doctor`."
        ),
    ),
    "live_updates_degraded": Finding(
        "Some file changes are not reaching search.",
        fix="Run `daecore status` to see what is paused or behind and what each needs.",
        counts=(
            Count("live_update_faults", "live-update problem", "live-update problems"),
            Count("paused_scopes", "paused source", "paused sources"),
        ),
    ),
    # A finished full refresh clears every pause, the unreadable record included.
    "live_updates_state_invalid": Finding(
        "The saved record of paused live updates is damaged.",
        fix="Run `daecore refresh --all`; a finished refresh clears the record.",
    ),
    "native_memory_items_skipped": Finding(
        "Some agent memory files are skipped until they change; the rest of each source is current.",
        fix=(
            "Fix what each detail names, such as saving a note as UTF-8; Daecore syncs a file again once it "
            "changes, and a file left as it is stays skipped."
        ),
        counts=(Count("native_items_skipped", "file skipped", "files skipped"),),
    ),
    "native_memory_sync_failed": Finding(
        "The service could not import all agent memory. Up to five failures are shown.",
        fix=(
            "Do what each detail says, or fix the file it names. Daecore tries again when the file "
            "changes and at its next scheduled sync; `daecore sync` tries now and shows the full error."
        ),
        counts=(
            Count("native_sync_failures", "sync failure", "sync failures"),
            Count("native_items_skipped", "file skipped", "files skipped"),
        ),
    ),
    "service_busy": Finding(
        "Daecore is running but busy; it answered without finishing its full health report in time.",
        fix="Run `daecore doctor` again once current work, such as model warm-up, finishes.",
        counts=(
            Count("listeners", "listener", "listeners"),
            Count("responsive_services", "responsive service", "responsive services", when_zero=True),
        ),
    ),
    "service_identity_missing": Finding(
        "Daecore is running without a trusted identity record.",
        fix="Run `daecore restart`.",
    ),
    "service_not_checked": Finding(
        "Not checked, because Daecore did not answer in full; the Background service check says why.",
        fix="Run `daecore doctor` again once the Background service check passes.",
    ),
    "service_probe_failed": Finding("Daecore's health check could not finish.", fix="Run `daecore restart`."),
    "service_runtime_stale": Finding(
        "Daecore is still running an older installed program.",
        fix="Run `daecore restart`.",
    ),
    "service_start_blocked": Finding(
        "Daecore is stopped and cannot start: an uninstall left a block that only a finished setup lifts.",
        fix="Run `daecore setup`.",
    ),
    "service_unresponsive": Finding(
        "Daecore is running but did not answer its health check.",
        fix="Run `daecore restart`.",
        counts=(
            Count("listeners", "listener", "listeners"),
            Count("responsive_services", "responsive service", "responsive services", when_zero=True),
        ),
    ),
    "transport_credential_unproven": Finding(
        "The running Daecore did not prove its identity, so Doctor could read only its public health.",
        fix="Run `daecore restart`, then run `daecore doctor` again.",
    ),

    # Backups & recovery
    "checkpoint_scratch_unavailable": Finding(
        "Daecore had no temporary disk space to check its automatic backup, so this check has no result.",
        fix=(
            "Free disk space, let any other check finish, or make sure your account owns Daecore's temporary "
            "check folder and no program holds its files; then run `daecore doctor` again."
        ),
    ),
    "recovery_checkpoint_attempt_failed": Finding(
        "The latest automatic backup failed.",
        fix=_RECOVERY_FIX,
        counts=(
            Count("failed_attempts", "failed attempt", "failed attempts"),
            Count("verified_checkpoints", "verified automatic backup", "verified automatic backups"),
        ),
    ),
    "recovery_checkpoint_missing": Finding(
        "There is no verified automatic backup.",
        fix=_RECOVERY_FIX,
        counts=(
            Count("verified_checkpoints", "verified automatic backup",
                  "verified automatic backups", when_zero=True),
            Count("failed_attempts", "failed attempt", "failed attempts"),
        ),
    ),
    "recovery_checkpoint_restore_failed": Finding(
        "The automatic backup failed its restore test.",
        fix=_RECOVERY_FIX,
    ),
    "recovery_not_yet_applicable": Finding("There is nothing to back up yet."),

    # Self-checks
    "assurance_integrity_failed": Finding(
        "Daecore's health records failed their integrity check.",
        fix=_KEEP_AND_RESTORE_FIX,
    ),
    "assurance_projection_failed": Finding(
        "The summary of Daecore's health records does not match their history.",
        fix=_KEEP_AND_RESTORE_FIX,
    ),
    "assurance_record_unavailable": Finding(
        "Daecore's health records could not be read.",
        fix=(
            "Restore read access from the account that owns Daecore's folder; if the health records still cannot "
            "be read, restore a verified backup with `daecore memory restore`."
        ),
    ),
    "authority_absent": Finding("Daecore's health records have not been created yet.", fix="Run `daecore setup`."),
    "breach_active": Finding("An integrity problem Daecore found earlier is still open.", fix=_BREACH_FIX),
    "checkpoint_boundary_invalid": Finding(
        "The signed checkpoints of Daecore's health records do not match their history.",
        fix=_KEEP_AND_RESTORE_FIX,
    ),
    "checkpoint_chain_invalid": Finding(
        "The signed checkpoints of Daecore's health records are out of order.",
        fix=_KEEP_AND_RESTORE_FIX,
    ),
    "checkpoint_inclusion_failed": Finding(
        "An entry of Daecore's health records is missing from its signed checkpoint.",
        fix=_KEEP_AND_RESTORE_FIX,
    ),
    "checkpoint_root_invalid": Finding(
        "Daecore's health records do not match their signed checkpoint.",
        fix=_KEEP_AND_RESTORE_FIX,
    ),
    "checkpoint_signature_invalid": Finding(
        "A signed checkpoint of Daecore's health records has an invalid signature.",
        fix=_KEEP_AND_RESTORE_FIX,
    ),
    "event_schema_drift": Finding(
        "Some entries in the event log are not in the format this version expects.",
        fix="Read the check's details, and update Daecore if an older version wrote these entries.",
        counts=(
            Count("issues", "format problem", "format problems"),
            Count("records_checked", "event checked", "events checked"),
        ),
    ),
    "event_schema_integrity_failed": Finding(
        "Doctor could not verify the kept event log.",
        fix="Keep a copy of the event logs Doctor names, and restore them from a verified backup.",
        counts=(
            Count("integrity_failures", "integrity failure", "integrity failures"),
            Count("files_checked", "event file checked", "event files checked"),
        ),
    ),
    "event_schema_patch_required": Finding(
        "Some event log entries need a format repair that an update provides.",
        fix="Update Daecore, then run `daecore doctor` again.",
        counts=(
            Count("persistent_unknown_names", "unknown event name", "unknown event names"),
            Count("unknown_name_issues", "affected event", "affected events"),
        ),
    ),
    "event_schema_probe_crashed": Finding("The event log check could not finish.", fix=_RETRY_OR_REPORT_FIX),
    "invalid_intent": Finding(
        "The saved record of which features this installation uses is invalid.",
        fix=_REPORT_FIX,
    ),
    "missing_intent": Finding(
        "Setup has not recorded which features this installation uses.",
        fix="Run `daecore setup`.",
    ),
    "required_capability_disabled": Finding("A required Daecore feature is disabled.", fix=_REPORT_FIX),

    # Agent apps
    "host_entry_inside_home": Finding(
        "An agent app's settings start a file inside Daecore's folder, which stops working when the folder moves.",
        fix=(
            "Run `daecore setup`. If you edited the entry yourself, point it at the connection command setup "
            "names, outside Daecore's folder."
        ),
        counts=(
            Count("targets_inside_home", "file pointing inside Daecore's folder",
                  "files pointing inside Daecore's folder"),
            Count("targets", "managed file", "managed files"),
        ),
    ),
    "host_entry_names_old_home": Finding(
        "An agent app's settings still point at the folder Daecore moved away from, so that app cannot connect.",
        fix=(
            "Run `daecore setup`. If you edited the entry yourself, remove its DAECORE_HOME setting and point it "
            "at the connection command setup names."
        ),
        counts=(
            Count("targets_naming_old_home", "file still pointing at Daecore's old folder",
                  "files still pointing at Daecore's old folder"),
            Count("targets", "managed file", "managed files"),
        ),
    ),
    "host_integration_drift": Finding(
        "Daecore's files in your agent apps differ from this version's.",
        fix="Run `daecore setup`.",
        counts=(
            Count("drifted_targets", "outdated file", "outdated files"),
            Count("customized_targets", "customized file", "customized files"),
            Count("targets", "managed file", "managed files"),
            Count("managed_hosts", "agent app", "agent apps"),
        ),
    ),
    "host_integration_not_installed": Finding(
        "No agent app is connected to Daecore.",
        fix="Run `daecore setup` to connect your agent apps.",
    ),
    "host_model_evidence_missing": Finding(
        "An agent app that reports its model sent its latest write without it, so that write records only the "
        "model the agent named.",
        fix=(
            "Update the agent app, then run `daecore setup --check` to confirm it connects through the connection "
            "setup installed."
        ),
        counts=(
            Count("writes_without_model_evidence", "write without its model", "writes without their model"),
            Count("model_evidence_writes", "recent write", "recent writes"),
        ),
    ),
    "host_model_evidence_unavailable": Finding(
        "Doctor could not read the log of recent writes from agent apps.",
        fix=(
            "Run `daecore doctor` again. If this persists, check that Daecore can read mcp_events.jsonl and its "
            "older copies."
        ),
    ),
    "host_model_evidence_unused": Finding("No agent app that reports its model has written recently."),
    "host_plan_failed": Finding(
        "Doctor could not safely work out which agent app files Daecore manages.",
        fix="Run `daecore setup --check`.",
    ),

    # Doctor's own run
    "doctor_scan_busy": Finding(
        "Another Doctor run is already in progress.",
        fix="Wait for it to finish, then run `daecore doctor` again.",
    ),
    "event_semantics_unverified": Finding(
        "Doctor could not check the event log, so the health records are not fully verified.",
        fix="If a check stays unavailable, fix what it reports before you rely on the health records.",
    ),
    "execution_queue_lock_failed": Finding(
        "Daecore could not acquire its model execution lock.",
        fix=_LOCK_REPAIR_FIX,
    ),
    "insufficient_scratch_space": Finding(
        "There is not enough temporary disk space for Doctor's checks.",
        fix="Free temporary disk space, then run `daecore doctor` again.",
    ),
    "lifecycle_lock_failed": Finding("Daecore could not acquire its lifecycle lock.", fix=_LOCK_REPAIR_FIX),
    # A check that met a failed coordination lock.
    "operation_lock_failed": Finding("Daecore could not acquire its operation lock.", fix=_LOCK_REPAIR_FIX),
    "operator_disabled": Finding("You turned this off."),
    "operator_interrupted": Finding("You stopped Doctor before it finished."),
    "proof_checkpoint_failed": Finding(
        "Doctor could not seal this run's results into the health records.",
        fix=(
            "Make the checkpoints of Daecore's health records writable again, then run `daecore doctor` again; "
            "this run's results were not sealed."
        ),
    ),
    "proof_persistence_failed": Finding(
        "Doctor could not save this run's results.",
        fix=(
            "Make Daecore's health records writable again, then run `daecore doctor` again; this run's results "
            "were not saved."
        ),
    ),
    "provider_crashed": Finding("The check could not finish.", fix=_CHECK_FAILED_FIX),
    "provider_invalid": Finding("The check returned results Doctor could not use.", fix=_CHECK_FAILED_FIX),
    "provider_missing": Finding("This check is not available.", fix=_CHECK_FAILED_FIX),
    "provider_planning_failed": Finding("Doctor could not plan this check.", fix=_CHECK_FAILED_FIX),
    "provider_timed_out": Finding("The check ran past its time limit.", fix=_CHECK_FAILED_FIX),
    "scratch_preflight_failed": Finding(
        "Doctor could not use temporary disk space for its checks.",
        fix="Restore access to temporary disk space, then run `daecore doctor` again.",
    ),
    "store_locked": Finding(
        "Daecore's encrypted health records could not be opened.",
        fix="Restore access to this installation's recorded encryption key; do not create a replacement key.",
    ),
    "subject_identity_changed": Finding(
        "Something Doctor was reading changed while it ran, so this result was discarded.",
        fix="Run `daecore doctor` again.",
    ),
    "subject_identity_unverified": Finding(
        "Doctor could not recheck what it had read, so this result was discarded.",
        fix="Make sure Daecore's files can be read, then run `daecore doctor` again.",
    ),
}


def message_for_reason(reason_code: str | None) -> str:
    """The sentence Doctor shows for one reason; an unlisted one reads as its code in words."""
    if not reason_code:
        return "Required evidence is unavailable."
    finding = FINDINGS.get(reason_code)
    if finding is None or finding.message is None:
        return reason_code.replace("_", " ").capitalize() + "."
    return finding.message


def action_for_reason(reason_code: str | None) -> str | None:
    """What clears one reason, or None for a choice, a normal state or an unlisted reason."""
    finding = FINDINGS.get(reason_code or "")
    return finding.fix if finding is not None else None


def detail_for_counts(reason_code: str | None, values: Mapping[str, int]) -> str | None:
    """The numbers one reason shows, such as ``2 failed checks``, or None when it has none to show."""
    finding = FINDINGS.get(reason_code or "")
    shown = [] if finding is None else [(count, values[count.key]) for count in finding.counts if count.key in values]
    return " · ".join(f"{value:,} {count.one if value == 1 else count.many}"
                      for count, value in shown if value or count.when_zero) or None


__all__ = ["FINDINGS", "Count", "Finding", "action_for_reason", "detail_for_counts", "message_for_reason"]
