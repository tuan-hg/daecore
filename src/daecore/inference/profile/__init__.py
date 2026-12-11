"""Execution-profile authority for the three release-fixed model roles.

One deep module answers, for install, update, indexing, watched-file deltas,
query embedding, reranking, classification, health, Doctor, repair, and
status alike: which release-registered profile is active, where each role
executes, which embedding pairings are compatible, what is pending or
suspect, and how a broken state is repaired. Product callers ask this
authority instead of inferring behavior from
``onnxruntime.get_available_providers()`` or first-provider-wins ordering.

Interface map (each name re-exported here):

- registration:  :mod:`~daecore.inference.profile.registry` — the fixed
  release profiles, realization keys, and embedding-compatibility contracts.
- resolution:    :mod:`~daecore.inference.profile.resolve` — deterministic
  hardware rules for ``auto`` plus explicit-override validation.
- state:         :mod:`~daecore.inference.profile.state` — the persisted
  operating record, its fail-safe interpretation (:func:`active_profile`,
  :func:`placement`), and activation/pending/suspect writers.
- degradation:   :mod:`~daecore.inference.profile.circuit` — the one bounded
  retry/circuit-breaker policy shared by accelerated sessions — and
  :mod:`~daecore.inference.profile.incidents`, the classifier roles'
  per-provider incident circuits.
"""
from __future__ import annotations

from pathlib import Path

from daecore.inference.hardware import CPU_PROVIDER, CUDA_PROVIDER, WEBGPU_PROVIDER
from daecore.inference.profile.circuit import (
    LATCH_AFTER_CONSECUTIVE_FAILURES,
    LATCHED_RETRY_CAP_SECONDS,
    LATCHED_RETRY_SECONDS,
    RETRY_COOLDOWN_SECONDS,
    BreakerSnapshot,
    ResidencyRefused,
    breaker_snapshot,
    breaker_snapshots,
    note_failure,
    note_success,
    reset_breakers_for_tests,
    should_attempt,
)
from daecore.inference.profile.contracts import (
    PROFILE_STATE_REPAIR,
    EmbeddingCompatibilityContract,
    ExecutionProfile,
    HardwareSnapshot,
    ModelRole,
    ProfileError,
    ProfileNotSupported,
    ProfileStateError,
    Resolution,
    RolePlacement,
)
from daecore.inference.profile.incidents import (
    BLOCKED,
    CLOSED,
    HALF_OPEN,
    OPEN,
    USE_CAMPAIGN,
    USE_PRIMARY,
    Decision,
    ProviderCircuits,
    circuits_for,
    default_circuits,
    reset_provider_circuits_for_tests,
)
from daecore.inference.profile.registry import (
    COMPATIBILITY_CONTRACTS,
    FLOOR_PROFILE,
    PROFILES,
    SUPPORTED_MODES,
    get_compatibility_contract,
    get_profile,
    profile_for_mode,
)
from daecore.inference.profile.resolve import (
    classify_gpu_vendor,
    probe_hardware,
    resolve_auto,
    resolve_requested,
    supported_modes,
)
from daecore.inference.profile.speed_record import (
    SpeedCheck,
    cpu_kept_by_timing,
    cpu_timed_faster,
    gpu_recheck_due,
    gpu_runtime_identity,
    load_speed_check,
    mark_speed_check_stale,
    speed_check_path,
    write_speed_check,
)
from daecore.inference.profile.state import (
    ActiveProfile,
    ProfileRecord,
    StateView,
    active_profile,
    build_activation_record,
    clear_suspect,
    distribution_for_mode,
    invalidate_cache,
    load_state,
    load_state_strict,
    placement,
    record_from_payload,
    record_pending,
    record_suspect,
    relocation_profile_change,
    remove_state,
    restore_record,
    roles_payload,
    state_path,
    write_activation,
)


def select_update_target(accelerator, profile_record, pre_python):
    """The profile an update activates, with the mode, source, and reason it records.

    An explicit override may select only a release-registered profile this
    machine supports (``auto`` re-resolves from hardware and the GPU timing
    setup stored). Only setup's acceleration change sends an override, and it
    times a GPU route before the candidate starts; an ``auto`` route still
    untimed here means the device changed in between, so the candidate refuses
    before maintenance. An ordinary update preserves the recorded accelerator
    and selects this release's models.
    The persisted record is the authority, never a fresh hardware probe.
    Without a record the mode the active runtime realizes is adopted once,
    as an explicit migration, after which the record is authoritative.
    """
    from daecore.inference.hardware import detect_runtime_mode

    if accelerator:
        resolution = resolve_requested(accelerator)
        if resolution.needs_timing:
            from daecore.runtime_contracts import ACCELERATOR_RECHECK_COMMAND

            raise ProfileError(f'{resolution.profile.label} was not timed against the CPU on this device; '
                               f'run `{ACCELERATOR_RECHECK_COMMAND}`')
        return resolution.profile, accelerator, 'explicit', resolution.reason
    if profile_record is not None:
        requested_mode = profile_record.requested_mode
        requested_source = profile_record.requested_source
        target_profile = get_profile(
            profile_record.active_profile,
        )
        if target_profile is None:
            target_profile = profile_for_mode(profile_record.mode)
            return (
                target_profile, requested_mode, requested_source,
                f'{profile_record.active_profile} replaced by '
                f'{target_profile.profile_id}; kept {profile_record.mode}',
            )
        return (
            target_profile, requested_mode, requested_source,
            profile_record.selection_reason,
        )
    adopted_mode = detect_runtime_mode(pre_python)
    return (
        profile_for_mode(adopted_mode), 'auto', 'auto',
        f'adopted from the active runtime ({adopted_mode})',
    )


def effective_suspect(
    active: ActiveProfile, *, home: Path | None = None, provider_circuits: dict | None = None,
) -> dict[str, dict[str, str]] | None:
    """Combine raw profile markers with the active classifier ledger's truth.

    Classifier degradation is never copied into the operating record. An
    incident on an inactive provider cannot degrade a selected CPU profile.
    """
    classifier_roles = (ModelRole.BULK_CLASSIFICATION,)
    scopes = {role.value for role in classifier_roles}
    markers = {
        scope: dict(marker)
        for scope, marker in (active.record.suspect or {}).items()
        if scope not in scopes
    } if active.record is not None else {}
    from daecore.classifier.installation import installed

    if not installed(home):
        return markers or None
    snapshot = circuits_for(home).snapshot_all() if provider_circuits is None else provider_circuits
    for role in classifier_roles:
        placement = active.profile.placement(role)
        entry = snapshot.get(f'{role.value}:{placement.provider}', {})
        degradation = entry.get('degradation')
        if placement.provider != CPU_PROVIDER:
            degradation = snapshot.get('ledger', {}).get('degradation') or degradation
        if degradation is not None:
            markers[role.value] = dict(degradation)
    return markers or None


def activation_proven(home: Path | None = None) -> bool:
    """Whether the operating record holds a passing provider-and-model proof:
    acceleration finished and no role or profile marked suspect."""
    record = load_state(home).record
    return (
        record is not None
        and record.verification.get('result') == 'pass'
        and record.acceleration_unfinished is None
        and effective_suspect(active_profile(home), home=home) is None
    )


def status_snapshot(
    home: Path | None = None,
    *,
    include_live: bool = True,
) -> dict:
    """One bounded, content-free view of the realized system.

    Bounded by the small installation record, the profile memo and in-memory
    breaker state, so health surfaces may call it per request.
    ``include_live=False`` drops the process-local breaker block for callers
    outside the daemon, whose breaker history is not the serving truth.
    """
    from daecore.classifier.installation import installed

    classifier_installed = installed(home)
    active = active_profile(home)
    record = active.record
    provider_circuits = circuits_for(home).snapshot_all() if classifier_installed else {}
    result = {
        "active_profile": active.profile.profile_id,
        "label": active.profile.label,
        "mode": active.profile.mode,
        "provenance": active.provenance,
        "detail": active.detail,
        "repair": active.repair,
        "requested_mode": record.requested_mode if record else None,
        "requested_source": record.requested_source if record else None,
        "selection_reason": record.selection_reason if record else None,
        "embedding_compatibility": (
            active.profile.embedding_compatibility.contract_id
        ),
        "roles": {
            entry.role.value: {
                "provider": entry.provider,
                "realization": entry.realization,
            }
            for entry in active.profile.placements
        },
        "runtime": dict(record.active_runtime) if record else None,
        "verification": dict(record.verification) if record else None,
        "acceleration_unfinished": (
            dict(record.acceleration_unfinished)
            if record and record.acceleration_unfinished
            else None
        ),
        "pending": dict(record.pending) if record and record.pending else None,
        "suspect": effective_suspect(active, home=home, provider_circuits=provider_circuits),
        "live": breaker_snapshots() if include_live else None,
        # Provider incident circuits are durable (they survive restarts), so
        # they render for every caller, daemon or not — from the ledger of
        # the home this snapshot describes.
        "provider_circuits": provider_circuits,
    }
    if not classifier_installed:
        role = ModelRole.BULK_CLASSIFICATION.value
        for key in ('roles', 'suspect', 'live', 'provider_circuits'):
            if isinstance(result.get(key), dict):
                result[key] = {name: value for name, value in result[key].items()
                               if name != role and not name.startswith(role + ':')}
    return result


def realization_chain(role: ModelRole, realization: str) -> tuple[str, ...] | None:
    """The provider chain a registered profile builds ``role`` on for ``realization``, or None."""
    return next((entry.provider_chain for spec in PROFILES.values() for entry in spec.placements
                 if entry.role == role and entry.realization == realization), None)


def realization_on(role: ModelRole, provider: str) -> str | None:
    """The one realization registered profiles build ``role`` as when ``provider`` leads, or None."""
    found = {entry.realization for spec in PROFILES.values() for entry in spec.placements
             if entry.role == role and entry.provider == provider}
    return found.pop() if len(found) == 1 else None


def embed_compat_mismatch(conn, *, active: ActiveProfile | None = None) -> str | None:
    """Why live chunk inserts may not embed into this index, or ``None``.

    The delta path embeds with the ACTIVE profile's corpus realization; those
    vectors may enter the served generation only when its complete execution
    identity matches the active corpus writer. Compatibility alone permits a
    query/corpus pairing; it does not permit mixing corpus realizations inside
    one generation.
    """
    from daecore.storage.index import metadata

    stored = metadata.get_meta(conn, "embed_compat_contract")
    stored_provider = metadata.get_meta(conn, "corpus_embed_provider")
    stored_corpus = metadata.get_meta(conn, "corpus_embed_realization")
    stored_query = metadata.get_meta(conn, "query_embed_realization")
    if not all((stored, stored_provider, stored_corpus, stored_query)):
        return (
            "index has no complete embedding execution identity; live updates "
            "are paused until `daecore refresh --all` rebuilds it"
        )
    if active is None:
        active = active_profile()
    contract = active.profile.embedding_compatibility
    corpus_placement = active.profile.placement(ModelRole.CORPUS_EMBEDDING)
    corpus = corpus_placement.realization
    query = active.profile.placement(ModelRole.QUERY_EMBEDDING).realization
    if stored != contract.contract_id:
        return (
            f"index vectors record embedding-compatibility contract {stored!r} "
            f"but the active profile serves {contract.contract_id!r}; live "
            "updates are paused until `daecore refresh --all` rebuilds the index"
        )
    registered = get_compatibility_contract(stored)
    if registered is None or not registered.approves_corpus(corpus):
        return (
            f"the active corpus-embedding realization {corpus!r} is not "
            f"approved by compatibility contract {stored!r}; run "
            "`daecore refresh --all`"
        )
    if (
        stored_provider != corpus_placement.provider
        or stored_corpus != corpus
        or stored_query != query
    ):
        return (
            "the active embedding execution does not match the realization "
            "that produced this index; live updates are paused until "
            "`daecore refresh --all` rebuilds the runtime/index pair"
        )
    return None


__all__ = [
    'select_update_target',
    "SpeedCheck",
    "cpu_kept_by_timing",
    "cpu_timed_faster",
    "gpu_recheck_due",
    "gpu_runtime_identity",
    "load_speed_check",
    "mark_speed_check_stale",
    "speed_check_path",
    "write_speed_check",
    "CPU_PROVIDER",
    "CUDA_PROVIDER",
    "WEBGPU_PROVIDER",
    "COMPATIBILITY_CONTRACTS",
    "FLOOR_PROFILE",
    "PROFILES",
    "PROFILE_STATE_REPAIR",
    "SUPPORTED_MODES",
    "ActiveProfile",
    "EmbeddingCompatibilityContract",
    "ExecutionProfile",
    "HardwareSnapshot",
    "ModelRole",
    "ProfileError",
    "ProfileNotSupported",
    "ProfileRecord",
    "ProfileStateError",
    "Resolution",
    "RolePlacement",
    "StateView",
    "activation_proven",
    "active_profile",
    "embed_compat_mismatch",
    "build_activation_record",
    "classify_gpu_vendor",
    "record_from_payload",
    "clear_suspect",
    "distribution_for_mode",
    "effective_suspect",
    "get_compatibility_contract",
    "realization_chain",
    "get_profile",
    "invalidate_cache",
    "load_state",
    "load_state_strict",
    "placement",
    "probe_hardware",
    "profile_for_mode",
    "record_pending",
    "record_suspect",
    "relocation_profile_change",
    "remove_state",
    "restore_record",
    "resolve_auto",
    "resolve_requested",
    "roles_payload",
    "state_path",
    "status_snapshot",
    "supported_modes",
    "write_activation",
    "BLOCKED",
    "CLOSED",
    "HALF_OPEN",
    "LATCH_AFTER_CONSECUTIVE_FAILURES",
    "LATCHED_RETRY_CAP_SECONDS",
    "LATCHED_RETRY_SECONDS",
    "OPEN",
    "RETRY_COOLDOWN_SECONDS",
    "USE_CAMPAIGN",
    "USE_PRIMARY",
    "BreakerSnapshot",
    "Decision",
    "ProviderCircuits",
    "ResidencyRefused",
    "breaker_snapshot",
    "breaker_snapshots",
    "circuits_for",
    "default_circuits",
    "note_failure",
    "note_success",
    "reset_breakers_for_tests",
    "reset_provider_circuits_for_tests",
    "should_attempt",
]
