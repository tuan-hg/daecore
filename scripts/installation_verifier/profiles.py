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
RELEASE = "release"

#: Owed when an update is interrupted at a durable boundary and must recover.
INTERRUPTED_UPDATE_SCENARIO = "candidate_update_interrupted"
#: Owed when the run uses an isolated keychain on a disposable Mac.
MACOS_KEYCHAIN_SCENARIOS = ("macos_keychain_isolated", "macos_keychain_roundtrip", "macos_keychain_restored")
#: Owed by a Metal run whose profile maps a recall back to the memory it seeded.
RELEVANCE_MAPPING_SCENARIO = "qualified_relevance_mapping"
#: Owed by every profile: its exercise ends as a user leaves, with a purge, the
#: installer's own removal, and proof that nothing setup installed remains.
FULL_REMOVAL_SCENARIOS = ("purge_removes_installation", "installer_removes_package", "no_installation_residue")


@dataclass(frozen=True)
class Profile:
    """One complete verifier obligation set.

    ``requires_baseline`` installs a predecessor and updates it to the
    candidate, so only such a profile takes the baseline options.
    ``keeps_daemon_running`` keeps the sandbox daemon resident across the run.
    ``accepts_crash_boundary`` and ``accepts_accelerator`` admit
    ``--update-crash-at`` and a non-CPU ``--accelerator``. A Metal run also owes
    ``metal_scenarios`` and, with ``metal_relevance_mapping``, the relevance
    mapping of the memory the profile's exercise seeded.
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
    metal_relevance_mapping: bool = False

    def required_scenarios(self, *, crash_at: str | None, macos_keychain: bool, accelerator: str) -> tuple[str, ...]:
        """Every scenario a run started with these options must record."""
        metal = accelerator == "metal"
        return (
            self.scenarios
            + ((INTERRUPTED_UPDATE_SCENARIO,) if crash_at else ())
            + (MACOS_KEYCHAIN_SCENARIOS if macos_keychain else ())
            + (self.metal_scenarios if metal else ())
            + ((RELEVANCE_MAPPING_SCENARIO,) if metal and self.metal_relevance_mapping else ())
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
            "doctor_campaign",
            *FULL_REMOVAL_SCENARIOS,
            "no_daemon_left_listening",
        ),
        use_model_blob_cache=False,
        allow_weak_encryption=True,
        # Model-free by construction: the cold launcher is proven here as a
        # behavior, and measured in the release lane where the required models
        # make the number comparable with recall_warm.
    ),
    UPDATE: Profile(
        name=UPDATE,
        scenarios=(
            "install_exact_wheel:baseline",
            "baseline_matches_installed_runtime",
            "baseline_update_capability",
            "baseline_key_custody",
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
            "candidate_runtime_resolved",
            "candidate_pipeline_convergence",
            "candidate_relay_stable_path",
            "candidate_daemon_continuity",
            "candidate_update_noop",
            "post_update_memory_readback",
            "candidate_doctor_campaign",
            "candidate_storage_retirement",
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
        metal_relevance_mapping=True,
    ),
    RELEASE: Profile(
        name=RELEASE,
        scenarios=(
            "install_exact_wheel:candidate",
            "update_refuses_to_replace_the_verified_artifact",
            "checkpoint_create",
            "checkpoint_restore",
            "index_published",
            "platform_key_storage",
            "daemon_listening_after_start",
            "first_mcp_recall",
            "unauthenticated_routes_refused",
            "doctor_provisioned",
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
        metal_relevance_mapping=True,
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
    "FULL_REMOVAL_SCENARIOS",
    "INTERRUPTED_UPDATE_SCENARIO",
    "MACOS_KEYCHAIN_SCENARIOS",
    "QUICK",
    "RELEASE",
    "RELEVANCE_MAPPING_SCENARIO",
    "UPDATE",
    "Profile",
    "choices",
    "names",
    "resolve",
]
