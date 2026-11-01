"""Closed installed-runtime verification profiles.

Profiles are product contracts, not receipt labels.  Each one names the
scenarios it must drive, whether it may reuse the verifier-owned model blob
cache, and which performance measurements it owes.  Keeping this closed stops
an arbitrary ``--profile`` string from producing a receipt that looks governed
while silently running the release scenario.
"""
from __future__ import annotations

from dataclasses import dataclass

QUICK = "quick"
UPDATE = "update"
RELEASE = "release"


@dataclass(frozen=True)
class Profile:
    """One complete verifier obligation set."""

    name: str
    scenarios: tuple[str, ...]
    use_model_blob_cache: bool
    allow_weak_encryption: bool
    measurements: tuple[str, ...] = ()
    requires_baseline: bool = False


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
            "no_daemon_left_listening",
        ),
        use_model_blob_cache=True,
        allow_weak_encryption=True,
        requires_baseline=True,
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
            "uninstall_retains_memory_bundle",
            "setup_adopts_retained_memory",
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
    ),
}


def names() -> tuple[str, ...]:
    """All accepted CLI spellings, in stable display order."""
    return tuple(_PROFILES)


def resolve(name: str) -> Profile:
    """Return one exact profile; callers get no fallback."""
    try:
        return _PROFILES[name]
    except KeyError as exc:
        raise ValueError(f"unknown installation-verifier profile: {name!r}") from exc


__all__ = ["Profile", "QUICK", "RELEASE", "UPDATE", "names", "resolve"]
