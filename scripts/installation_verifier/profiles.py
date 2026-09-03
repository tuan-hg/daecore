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
            "deep_doctor",
            "no_daemon_left_listening",
        ),
        use_model_blob_cache=False,
        allow_weak_encryption=True,
        # The only lane that drives a cold launcher; its first recall is the
        # cold-start measurement the optimization admission rule reads.
        measurements=("recall_cold",),
    ),
    UPDATE: Profile(
        name=UPDATE,
        scenarios=(
            "install_exact_wheel:baseline",
            "baseline_update_capability",
            "baseline_host_setup",
            "baseline_workspace_absorbed",
            "baseline_index_ready",
            "baseline_memory_readback",
            "baseline_daemon_running_for_update",
            "candidate_source_update",
            "candidate_runtime_resolved",
            "candidate_relay_stable_path",
            "candidate_daemon_continuity",
            "candidate_update_noop",
            "post_update_memory_readback",
            "candidate_deep_doctor",
            "candidate_doctor_evidence_current",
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
            "doctor_deep",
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
