"""Closed installed-runtime verification profiles.

Profiles are product contracts, not receipt labels.  Each one names the
scenarios it must drive, the options it accepts, whether it may reuse the
verifier-owned model blob cache, and which performance measurements it owes.
Keeping this closed stops an arbitrary ``--profile`` string from producing a
receipt that looks governed while silently running the release scenario.
"""
from __future__ import annotations

from dataclasses import dataclass

QUICK = "quick"
UPDATE = "update"
PUBLISHED = "published-update"
RELEASE = "release"

#: Owed when an update is interrupted at a durable boundary and must recover.
INTERRUPTED_UPDATE_SCENARIO = "candidate_update_interrupted"
#: Owed when something a real machine can lose goes missing after that interruption.
DAMAGED_AFTER_CRASH_SCENARIO = "update_damaged_after_interruption"
#: The damage that only a restart allows, since a running daemon or relay holds the managed Python open.
RESTARTING_DAMAGE = "python-removed"
#: What only a relay the host kept through the update can show; no relay outlives a restart.
RELAY_CONTINUITY_SCENARIOS = ("old_relay_reaches_the_new_daemon", "old_relay_starts_the_new_daemon")
#: Owed when the run uses an isolated keychain on a disposable Mac.
MACOS_KEYCHAIN_SCENARIOS = ("macos_keychain_isolated", "macos_keychain_roundtrip", "macos_keychain_restored")
LINUX_KEYRING_SCENARIO = "linux_keyring_roundtrip"
#: Owed by a run whose profile maps a recall back to the memory it seeded:
#: that search reads the relevance mapping measured for the installed runtime.
RELEVANCE_MAPPING_SCENARIO = "qualified_relevance_mapping"
#: Owed by release rehearsal after plain update sees only the candidate wheel.
ISOLATED_UPDATE_SCENARIO = "isolated_update_preserves_runtime_and_memory"
#: The selected candidate must have a working sandbox, even when setup allows a paused reader.
READER_SCENARIO = "installed_document_sandbox"
#: Owed by an update run whose models serve from a GPU worker: the
#: promoted service recovers full results after losing its model workers.
WORKER_RECOVERY_SCENARIO = "candidate_worker_recovery"
WORKER_RECOVERY_LANES = frozenset({"cuda", "vulkan"})
#: Owed by every profile: its exercise ends as a user leaves, with a purge, the
#: installer's own removal, and proof that nothing setup installed remains.
FULL_REMOVAL_SCENARIOS = ("purge_removes_installation", "installer_removes_package", "no_installation_residue")

# Only limits approved before the run can decide its outcome. Both the
# measuring process and the release reader use this policy.
APPROVED_THRESHOLDS_MS = {
    'recall_warm': (
        3000.0,
        'canonical recall p95 ceiling, project evaluation reference target',
    ),
}


def measurement_limit(name: str) -> tuple[float | None, str]:
    return APPROVED_THRESHOLDS_MS.get(name, (None, 'no approved limit; measurement is open'))


@dataclass(frozen=True)
class Profile:
    """One complete verifier obligation set.

    ``requires_baseline`` installs a predecessor and updates it to the
    candidate, so only such a profile takes the baseline options.
    ``keeps_daemon_running`` keeps the sandbox daemon resident across the run.
    ``accepts_crash_boundary`` and ``accepts_accelerator`` admit
    ``--update-crash-at`` and a non-CPU ``--accelerator``. A Metal run also owes
    ``metal_scenarios``. With ``relevance_mapping``, every run owes the relevance
    mapping of the memory the profile's exercise seeded. With
    ``worker_recovery``, a CUDA or Vulkan run owes the worker-loss recovery.
    """

    name: str
    scenarios: tuple[str, ...]
    use_model_blob_cache: bool
    allow_weak_encryption: bool
    measurements: tuple[str, ...] = ()
    requires_baseline: bool = False
    keeps_daemon_running: bool = False
    accepts_crash_boundary: bool = False
    accepts_accelerator: bool = False
    metal_scenarios: tuple[str, ...] = ()
    relevance_mapping: bool = False
    worker_recovery: bool = False

    def required_scenarios(self, *, crash_at: str | None, macos_keychain: bool, accelerator: str,
                           after_crash: str | None = None, linux_keyring: bool = False) -> tuple[str, ...]:
        """Every scenario a run started with these options must record."""
        metal = accelerator == "metal"
        restarted = after_crash == RESTARTING_DAMAGE
        return (
            tuple(name for name in self.scenarios if not (restarted and name in RELAY_CONTINUITY_SCENARIOS))
            + ((INTERRUPTED_UPDATE_SCENARIO,) if crash_at else ())
            + ((DAMAGED_AFTER_CRASH_SCENARIO,) if after_crash else ())
            + (MACOS_KEYCHAIN_SCENARIOS if macos_keychain else ())
            + ((LINUX_KEYRING_SCENARIO,) if linux_keyring else ())
            + (self.metal_scenarios if metal else ())
            + ((RELEVANCE_MAPPING_SCENARIO,) if self.relevance_mapping else ())
            + ((WORKER_RECOVERY_SCENARIO,) if self.worker_recovery and accelerator in WORKER_RECOVERY_LANES else ())
        )


_PROFILES = {
    QUICK: Profile(
        name=QUICK,
        scenarios=(
            "install_exact_wheel:candidate",
            "host_setup",
            "durable_memory_readback",
            "first_mcp_recall",
            "unauthenticated_routes_refused",
            READER_SCENARIO,
            "doctor_campaign",
            *FULL_REMOVAL_SCENARIOS,
            "no_daemon_left_listening",
        ),
        use_model_blob_cache=True,
        allow_weak_encryption=True,
    ),
    UPDATE: Profile(
        name=UPDATE,
        scenarios=(
            "install_exact_wheel:baseline",
            "baseline_update_capability",
            "baseline_execution_profile",
            "baseline_host_setup",
            # The predecessor moves into a managed runtime, as installed.
            "baseline_managed_runtime",
            "baseline_workspace_absorbed",
            "baseline_index_ready",
            "baseline_memory_readback",
            "baseline_daemon_running_for_update",
            "baseline_pipeline_snapshot",
            "candidate_source_frozen",
            # A forced rollback at each switch boundary before the update's
            # decision, then the locks the two runtimes share.
            "candidate_rollback_restores_predecessor:update-checkpoint-sealed",
            "predecessor_candidate_lock_exclusion",
            "candidate_rollback_restores_predecessor:update-projection-converged",
            "candidate_rollback_restores_predecessor:update-runtime-selected",
            "candidate_rollback_restores_predecessor:update-data-verified",
            "predecessor_memory_after_rollbacks",
            "candidate_source_update",
            "candidate_real_search",
            "candidate_runtime_resolved",
            "candidate_pipeline_convergence",
            "candidate_relay_stable_path",
            "candidate_daemon_continuity",
            "candidate_update_noop",
            "post_update_memory_readback",
            "candidate_doctor_campaign",
            "candidate_storage_retirement",
            READER_SCENARIO,
            *FULL_REMOVAL_SCENARIOS,
            "no_daemon_left_listening",
        ),
        use_model_blob_cache=True,
        allow_weak_encryption=True,
        requires_baseline=True,
        # The predecessor stays resident so the update takes the ordinary
        # live switch and automatic restart path.
        keeps_daemon_running=True,
        accepts_crash_boundary=True,
        accepts_accelerator=True,
        relevance_mapping=True,
        worker_recovery=True,
    ),
    PUBLISHED: Profile(
        name=PUBLISHED,
        scenarios=(
            "install_exact_wheel:baseline",
            "package_index_ready",
            "daecore_install",
            "execution_profile_setup",
            "memory_write",
            "memory_read_back_content",
            "index_published",
            "managed_python_left_no_trace",
            "relay_attached_before_update",
            "update_stops_beside_a_live_owner",
            "published_update",
            "published_real_search",
            "published_runtime_resolved",
            "published_pipeline_convergence",
            "published_update_noop",
            "old_relay_reaches_the_new_daemon",
            "old_relay_starts_the_new_daemon",
            "post_update_memory_readback",
            READER_SCENARIO,
            *FULL_REMOVAL_SCENARIOS,
            "no_daemon_left_listening",
        ),
        use_model_blob_cache=True,
        allow_weak_encryption=True,
        requires_baseline=True,
        # The floor release stays resident, as it does for a person who
        # updates in the middle of their work.
        keeps_daemon_running=True,
        accepts_crash_boundary=True,
    ),
    RELEASE: Profile(
        name=RELEASE,
        scenarios=(
            "install_exact_wheel:candidate",
            ISOLATED_UPDATE_SCENARIO,
            "checkpoint_create",
            "checkpoint_restore",
            "index_published",
            "platform_key_storage",
            "daemon_listening_after_start",
            "first_mcp_recall",
            "unauthenticated_routes_refused",
            "doctor_provisioned",
            READER_SCENARIO,
            "two_model_default",
            "classifier_opt_in",
            "classifier_removal",
            "classifier_removal_keeps_memory",
            "uninstall_retains_memory_bundle",
            "setup_adopts_retained_memory",
            *FULL_REMOVAL_SCENARIOS,
            "no_daemon_left_listening",
        ),
        use_model_blob_cache=False,
        allow_weak_encryption=False,
        measurements=(
            "status_warm",
            "memory_write_ack",
            "version_probe",
            "recall_first",
            "recall_warm",
            "refresh_warm_rebuild",
            "daemon_restart",
            # The first recall through the real relay on a cold launcher with
            # the required models resident: the number the cold-start
            # optimization admission rule compares against recall_warm.
            "recall_cold",
        ),
        accepts_accelerator=True,
        # A Mac run proves automatic selection before the explicit choice.
        metal_scenarios=("daecore_install", "metal_auto_selection", "metal_explicit_selection"),
        relevance_mapping=True,
    ),
}


def names() -> tuple[str, ...]:
    """All accepted CLI spellings, in stable display order."""
    return tuple(_PROFILES)


def choices(flag: str) -> str:
    """The ``--profile`` choices whose contract sets ``flag``, as a refusal names them."""
    return " or ".join(name for name, profile in _PROFILES.items() if getattr(profile, flag))


def resolve(name: str) -> Profile:
    """Return one exact profile; callers get no fallback."""
    try:
        return _PROFILES[name]
    except KeyError as exc:
        raise ValueError(f"unknown installation-verifier profile: {name!r}") from exc


__all__ = [
    "APPROVED_THRESHOLDS_MS",
    "FULL_REMOVAL_SCENARIOS",
    "INTERRUPTED_UPDATE_SCENARIO",
    "MACOS_KEYCHAIN_SCENARIOS",
    "PUBLISHED",
    "QUICK",
    "RELEASE",
    "RELEVANCE_MAPPING_SCENARIO",
    "UPDATE",
    "Profile",
    "choices",
    "measurement_limit",
    "names",
    "resolve",
]
