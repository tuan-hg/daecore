"""Read-only status authority for the three managed model roles.

One place answers "what model serves this role, where, and is it ready" for
the embedder, reranker, and classifier, at two deliberate depths. The exact
records (:func:`model_role_statuses`) hash present managed artifacts and are
what the assurance inventory provider and Doctor's model checks consume. The
bounded summary (:func:`serving_summary`) answers the one-shot ``status``
question — ready, degraded, or unavailable — from sentinel and persisted
verification stamps alone: it never hashes an artifact, loads a session,
downloads, or starts the daemon.

Everything here is offline and mutation-free. Every role is release-managed
and verifies against its exact registered artifact manifest; there is no
custom-directory or ambient fastembed-cache posture.
"""
from __future__ import annotations

from dataclasses import dataclass, replace

from daecore.inference.model.assets import (
    BundleStatus,
    ManagedBundle,
    bundle_quick_state,
    expected_download_bytes,
    expected_installed_bytes,
    managed_bundle_status,
)

POSTURE_MANAGED = "managed"


@dataclass(frozen=True, slots=True)
class RoleStatus:
    """One configured role's model identity, posture, and on-disk evidence.

    ``ready`` means the managed bundle verified against its exact registered
    manifest. ``state`` is the shared layer's exact verdict.
    """

    role: str
    model_id: str
    posture: str
    ready: bool
    state: str
    applicable: bool = True
    hf_repo: str | None = None
    revision: str | None = None
    realization: str | None = None
    location: str | None = None
    expected_download_bytes: int | None = None
    expected_installed_bytes: int | None = None
    # Bytes for exactly the missing/corrupt artifacts — what a preparation
    # would actually transfer and publish, as opposed to the whole manifest's
    # totals above.
    missing_download_bytes: int | None = None
    missing_installed_bytes: int | None = None
    missing: tuple[str, ...] = ()
    corrupt: tuple[str, ...] = ()
    detail: str = ""


def _managed_fields(bundle: ManagedBundle, status: BundleStatus) -> dict:
    detail = ""
    if status.missing:
        detail = f"missing: {', '.join(status.missing)}"
    if status.corrupt:
        corrupt = f"corrupt: {', '.join(status.corrupt)}"
        detail = f"{detail}; {corrupt}" if detail else corrupt
    needed = {*status.missing, *status.corrupt}
    return {
        "posture": POSTURE_MANAGED,
        "ready": status.verified,
        "state": status.state,
        "hf_repo": bundle.hf_repo,
        "revision": bundle.revision,
        "location": str(bundle.dir()),
        "expected_download_bytes": expected_download_bytes(bundle.artifacts),
        "expected_installed_bytes": expected_installed_bytes(bundle.artifacts),
        "missing_download_bytes": sum(
            item.download_bytes
            for item in bundle.artifacts
            if item.local_path in needed
        ),
        "missing_installed_bytes": sum(
            item.local_bytes
            for item in bundle.artifacts
            if item.local_path in needed
        ),
        "missing": status.missing,
        "corrupt": status.corrupt,
        "detail": detail,
    }


def embedder_status(config, *, trust_persisted_stamp: bool = False) -> RoleStatus:
    """Posture and readiness of the configured embedder."""
    from daecore.inference.model.registry import embed_bundle

    model_id = str(config.embedder_model)
    bundle = embed_bundle(model_id)
    if bundle is None:
        return RoleStatus(
            role="embedder", model_id=model_id, posture=POSTURE_MANAGED,
            ready=False, state="unknown", detail="release model is not registered",
        )
    return RoleStatus(
        role="embedder",
        model_id=model_id,
        **_managed_fields(
            bundle,
            managed_bundle_status(
                bundle, trust_persisted_stamp=trust_persisted_stamp,
            ),
        ),
    )


def reranker_applicable(model_id: str) -> bool:
    """Whether this runtime can serve a registered reranker realization.

    Applicability follows the SAME provider chain the serving path selects
    realizations from (``rerank_providers``, the active execution profile's
    reranking placement) — deriving it from a different provider
    snapshot would let status report a role both "not applicable" and "still
    required", a contradiction the assurance ledger can never repair. Fails
    closed to ``True`` when the provider chain itself raises: an unknown
    accelerator state must read as "the reranker is still required" rather
    than silently excusing it.
    """
    from daecore.inference.roles.lora_reranker import RERANK_BUNDLE_SPECS

    spec = RERANK_BUNDLE_SPECS.get(model_id)
    if spec is None:
        return True
    try:
        from daecore.inference.providers import rerank_providers

        available = set(str(value) for value in rerank_providers())
    except Exception:  # noqa: BLE001 - provider applicability must fail closed when unknown
        return True
    return any(item.required_provider in available for item in spec.realizations)


def selected_reranker_realization(model_id: str):
    """The release-fixed realization the current provider chain would serve,
    or ``None`` when no supported provider is available — or when the provider
    chain cannot even be inspected. Callers distinguish the two through
    :func:`reranker_applicable`, which fails closed to ``True`` on the same
    inspection failure: (applicable, no realization) reads as "still required,
    provider state unknown", never as the documented degradation."""
    from daecore.inference.roles.lora_reranker import RERANK_BUNDLE_SPECS

    spec = RERANK_BUNDLE_SPECS.get(model_id)
    if spec is None:
        return None
    try:
        from daecore.inference.providers import rerank_providers
        from daecore.inference.roles.lora_reranker import (
            RerankerProviderUnavailable,
            select_serving_realization,
        )

        try:
            return select_serving_realization(spec, rerank_providers())
        except RerankerProviderUnavailable:
            return None
    except Exception:  # noqa: BLE001 — an uninspectable chain selects nothing
        return None


def reranker_status(config, *, trust_persisted_stamp: bool = False) -> RoleStatus:
    """Posture and readiness of the configured reranker."""
    from daecore.inference.roles.lora_reranker import RERANK_BUNDLE_SPECS

    model_id = str(config.reranker_model)
    spec = RERANK_BUNDLE_SPECS.get(model_id)
    if spec is None:
        return RoleStatus(
            role="reranker", model_id=model_id, posture=POSTURE_MANAGED,
            ready=False, state="unknown", detail="release model is not registered",
        )
    applicable = reranker_applicable(model_id)
    realization = selected_reranker_realization(model_id)
    if realization is None:
        if applicable:
            return RoleStatus(
                role="reranker", model_id=model_id, posture=POSTURE_MANAGED,
                ready=False, state="unknown", applicable=True,
                hf_repo=spec.hf_repo, revision=spec.revision,
                detail="provider state could not be inspected; the reranker is still required",
            )
        return RoleStatus(
            role="reranker", model_id=model_id, posture=POSTURE_MANAGED,
            ready=False, state="not-applicable", applicable=False,
            hf_repo=spec.hf_repo, revision=spec.revision,
            detail="no supported accelerator; search serves fusion order",
        )
    try:
        bundle = spec.managed_bundle()
        spec.serving_identity(realization)
    except ValueError as exc:
        return RoleStatus(
            role="reranker", model_id=model_id, posture=POSTURE_MANAGED,
            ready=False, state="unknown", applicable=applicable,
            hf_repo=spec.hf_repo, revision=spec.revision,
            realization=realization.realization,
            detail=f"registered realization is unusable: {exc}",
        )
    fields = _managed_fields(
        bundle,
        managed_bundle_status(
            bundle, trust_persisted_stamp=trust_persisted_stamp,
        ),
    )
    fields["applicable"] = applicable
    fields["realization"] = realization.realization
    return RoleStatus(role="reranker", model_id=model_id, **fields)


def classifier_status(*, trust_persisted_stamp: bool = False) -> RoleStatus:
    """Posture and readiness of the classifier bundle."""
    from daecore.inference.roles.classifier_artifacts import CLASSIFIER_BUNDLE

    bundle = CLASSIFIER_BUNDLE.managed_bundle()
    return RoleStatus(
        role="classifier",
        model_id=CLASSIFIER_BUNDLE.bundle_id,
        **_managed_fields(
            bundle,
            managed_bundle_status(
                bundle, trust_persisted_stamp=trust_persisted_stamp,
            ),
        ),
    )


def model_role_statuses(
    config, *, trust_persisted_stamp: bool = False, classifier_installed: bool | None = None,
) -> tuple[RoleStatus, ...]:
    """Exact per-role evidence for every configured role, in role order.

    ``trust_persisted_stamp`` threads to :func:`managed_bundle_status` for
    callers that need serving-gate trust rather than hash-exact evidence
    (the preparation plan's pre-transfer disclosure). Doctor keeps the
    hash-exact default.
    """
    from daecore.classifier_installation import installed

    classifier_installed = installed() if classifier_installed is None else classifier_installed
    kw = {"trust_persisted_stamp": trust_persisted_stamp}
    roles = (
        embedder_status(config, **kw),
        reranker_status(config, **kw),
    )
    return (*roles, classifier_status(**kw)) if classifier_installed else roles


@dataclass(frozen=True, slots=True)
class RoleServingState:
    """One role's bounded quick state for the serving summary.

    ``state`` is ``ready`` | ``staging`` | ``unverified`` | ``missing`` |
    ``not-applicable`` | ``unknown``. Quick states are stamp-trusted, never
    hash-proven: ``unverified`` and ``unknown`` mean the cheap probe cannot
    vouch, and Doctor owns the exact evidence.
    """

    role: str
    state: str
    model_id: str | None = None


@dataclass(frozen=True, slots=True)
class ServingSummary:
    """The bounded ready/degraded/unavailable answer for one-shot status.

    ``unavailable`` means the required embedder has nothing servable
    published; ``degraded`` means serving continues in a reduced shape
    (fusion-only reranking, labeling paused) or a role's
    state cannot be read at all; ``ready`` means every applicable role has
    published verified bytes — stamp-trusted, or sentinel-published without
    a fresh cheap re-proof (``unverified``, still named in ``detail``).
    ``detail`` names every non-ready role state, or is empty when all roles
    are stamp-trusted.
    """

    posture: str  # ready | degraded | unavailable
    roles: tuple[RoleServingState, ...]
    detail: str


def _quick_role_state(role: str, resolve_bundle) -> RoleServingState:
    try:
        bundle = resolve_bundle()
    except Exception:  # noqa: BLE001 — a quick probe reports, never raises
        return RoleServingState(role, "unknown")
    if bundle is None:
        return RoleServingState(role, "missing")
    try:
        return RoleServingState(role, bundle_quick_state(bundle))
    except Exception:  # noqa: BLE001 — a quick probe reports, never raises
        return RoleServingState(role, "unknown")


def _quick_reranker_state(model_id: str) -> RoleServingState:
    """Read the persisted reranker placement without probing providers.

    The execution profile is the serving authority. Re-running provider
    discovery here would import accelerator runtimes and can preload native
    libraries, which is incompatible with the bounded one-shot status path.
    """
    try:
        from daecore.inference.profile import ModelRole, active_profile
        from daecore.inference.roles.lora_reranker import RERANK_BUNDLE_SPECS

        placement = active_profile().profile.placement(ModelRole.RERANKING)
        if not placement.served:
            return RoleServingState("reranker", "not-applicable")
        if placement.model_id != model_id or placement.realization is None:
            return RoleServingState("reranker", "unknown")
        spec = RERANK_BUNDLE_SPECS.get(model_id)
        if spec is None:
            return RoleServingState("reranker", "unknown")
        realization = next(
            (item for item in spec.realizations if item.realization == placement.realization),
            None,
        )
    except Exception:  # noqa: BLE001 — a quick probe reports, never raises
        return RoleServingState("reranker", "unknown")
    if realization is None:
        # The persisted placement names no release-registered realization.
        return RoleServingState("reranker", "unknown")
    return _quick_role_state("reranker", spec.managed_bundle)


def serving_summary(config=None) -> ServingSummary:
    """The concise model serving posture from bounded on-disk evidence.

    Never downloads, hashes an artifact, loads a model session, or starts
    the daemon: every role resolves its registered bundle and reads only the
    publication sentinel, persisted verification stamp, and staging lock.
    The embedder is required, so nothing-servable-published there is
    ``unavailable``; a missing, staging, or unreadable optional role is
    ``degraded``; Doctor owns the exact per-artifact evidence and repair.
    A published-but-cheaply-unvouched bundle (``unverified``) still counts
    servable — it was verified at publication, status never re-hashes by
    design, and treating it as degraded would mark healthy read-only or
    restamped installations degraded forever. The detail line still names
    it so the state stays visible.

    ``config`` is optional because model identities are release-fixed, not
    configuration inputs: a caller that deliberately loads no configuration
    (one-shot ``status``) gets the same release identities from their shared
    owner.
    """
    if config is None:
        from daecore.model_ids import EMBEDDER_MODEL_ID, RERANKER_MODEL_ID

        embedder_model = EMBEDDER_MODEL_ID
        reranker_model = RERANKER_MODEL_ID
    else:
        embedder_model = str(config.embedder_model)
        reranker_model = str(config.reranker_model)

    def _embed_bundle():
        from daecore.inference.model.registry import embed_bundle

        return embed_bundle(embedder_model)

    def _classifier_bundle():
        from daecore.inference.roles.classifier_artifacts import CLASSIFIER_BUNDLE

        return CLASSIFIER_BUNDLE.managed_bundle()

    embedder = _quick_role_state("embedder", _embed_bundle)
    reranker = _quick_reranker_state(reranker_model)
    from daecore.classifier_installation import installed

    roles = (replace(embedder, model_id=embedder_model), replace(reranker, model_id=reranker_model))
    if installed():
        from daecore.inference.roles.classifier_artifacts import CLASSIFIER_BUNDLE

        classifier = _quick_role_state("classifier", _classifier_bundle)
        roles = (*roles, replace(classifier, model_id=CLASSIFIER_BUNDLE.hf_repo))

    servable = ("ready", "unverified", "not-applicable")
    if embedder.state in ("missing", "staging", "unknown"):
        posture = "unavailable"
    elif all(state.state in servable for state in roles):
        posture = "ready"
    else:
        posture = "degraded"
    detail = ", ".join(
        f"{state.role} {state.state}"
        for state in roles
        if state.state not in ("ready", "not-applicable")
    )
    return ServingSummary(posture=posture, roles=roles, detail=detail)


def models_staging_in_progress() -> bool:
    """True while ANY registered managed bundle is being staged, any process.

    A probe, never a wait: it takes each lock non-blockingly and gives it
    straight back, so asking can never become the blocking it detects. It
    covers installed roles — the reranker and classifier downloads are the
    longest, so a probe that watched only the embedder would go quiet for
    exactly the waits its consumers (the MCP staging notice) exist to
    explain. Cheap when idle: a bundle without a staging sibling on disk is
    answered from one stat."""
    from daecore.classifier_installation import installed
    from daecore.inference.model.assets import model_stage_in_progress
    from daecore.inference.model.registry import EMBED_MODEL_SPECS, embed_bundle
    from daecore.inference.roles.classifier_artifacts import CLASSIFIER_BUNDLE
    from daecore.inference.roles.lora_reranker import RERANK_BUNDLE_SPECS

    bundles = [embed_bundle(model_id) for model_id in EMBED_MODEL_SPECS]
    for spec in RERANK_BUNDLE_SPECS.values():
        try:
            bundles.append(spec.managed_bundle())
        except ValueError:
            continue
    try:
        if installed():
            bundles.append(CLASSIFIER_BUNDLE.managed_bundle())
    except ValueError:
        pass
    return any(
        model_stage_in_progress(bundle.dir())
        for bundle in bundles
        if bundle is not None
    )


__all__ = [
    "POSTURE_MANAGED",
    "RoleServingState",
    "RoleStatus",
    "ServingSummary",
    "classifier_status",
    "embedder_status",
    "model_role_statuses",
    "models_staging_in_progress",
    "reranker_applicable",
    "reranker_status",
    "selected_reranker_realization",
    "serving_summary",
]
