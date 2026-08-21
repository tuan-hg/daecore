"""Read-only status authority for the three managed model roles.

One place answers "what model serves this role, where, and is it ready" for
the embedder, reranker, and classifier. The CLI ``models status`` command,
the assurance inventory provider, and Doctor's repair probes consume these
records instead of re-deriving posture rules. ``reports stats`` deliberately
uses its cheaper serving-identity view and does not hash every bundle.

Everything here is offline and mutation-free. Every role is release-managed
and verifies against its exact registered artifact manifest; there is no
custom-directory or ambient fastembed-cache posture.
"""
from __future__ import annotations

from dataclasses import dataclass

from daecore.inference.model.assets import (
    BundleStatus,
    ManagedBundle,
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
    # Download bytes for exactly the missing/corrupt artifacts — what a
    # `models prepare` would actually transfer, as opposed to the whole
    # manifest's totals above.
    missing_download_bytes: int | None = None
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
        "missing": status.missing,
        "corrupt": status.corrupt,
        "detail": detail,
    }


def embedder_status(config) -> RoleStatus:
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
        **_managed_fields(bundle, managed_bundle_status(bundle)),
    )


def reranker_applicable(model_id: str) -> bool:
    """Whether this runtime can serve a registered reranker realization.

    Applicability follows the SAME provider chain the serving path selects
    realizations from (``rerank_providers``, which honors the operator's
    ``DAECORE_USE_GPU`` intent) — deriving it from a different provider
    snapshot would let status report a role both "not applicable" and "still
    required", a contradiction the assurance ledger can never repair. Fails
    closed to ``True`` when the provider chain itself raises: an unknown
    accelerator state must read as "the reranker is still required" rather
    than silently excusing it.
    """
    from daecore.inference.lora_reranker import RERANK_BUNDLE_SPECS

    spec = RERANK_BUNDLE_SPECS.get(model_id)
    if spec is None:
        return True
    try:
        from daecore.inference.providers import rerank_providers

        available = set(str(value) for value in rerank_providers())
    except Exception:  # provider applicability must fail closed when unknown
        return True
    return any(
        realization.required_provider is None
        or realization.required_provider in available
        for realization in (spec, *spec.serving_realizations)
    )


def selected_reranker_realization(model_id: str):
    """The release-fixed realization the current provider chain would serve,
    or ``None`` when no supported provider is available — or when the provider
    chain cannot even be inspected. Callers distinguish the two through
    :func:`reranker_applicable`, which fails closed to ``True`` on the same
    inspection failure: (applicable, no realization) reads as "still required,
    provider state unknown", never as the documented degradation."""
    from daecore.inference.lora_reranker import RERANK_BUNDLE_SPECS

    spec = RERANK_BUNDLE_SPECS.get(model_id)
    if spec is None:
        return None
    try:
        from daecore.inference.lora_reranker import (
            RerankerProviderUnavailable,
            _select_serving_realization,
        )
        from daecore.inference.providers import rerank_providers

        try:
            return _select_serving_realization(spec, rerank_providers())
        except RerankerProviderUnavailable:
            return None
    except Exception:  # noqa: BLE001 — an uninspectable chain selects nothing
        return None


def reranker_status(config) -> RoleStatus:
    """Posture and readiness of the configured reranker."""
    from daecore.inference.lora_reranker import RERANK_BUNDLE_SPECS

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
        bundle = realization.managed_bundle()
    except ValueError as exc:
        return RoleStatus(
            role="reranker", model_id=model_id, posture=POSTURE_MANAGED,
            ready=False, state="unknown", applicable=applicable,
            hf_repo=spec.hf_repo, revision=spec.revision,
            realization=realization.realization,
            detail=f"registered realization is unusable: {exc}",
        )
    fields = _managed_fields(bundle, managed_bundle_status(bundle))
    fields["applicable"] = applicable
    fields["realization"] = realization.realization
    return RoleStatus(role="reranker", model_id=model_id, **fields)


def classifier_status() -> RoleStatus:
    """Posture and readiness of the classifier bundle."""
    from daecore.inference.classifier import CLASSIFIER_BUNDLE

    bundle = CLASSIFIER_BUNDLE.managed_bundle()
    return RoleStatus(
        role="classifier",
        model_id=CLASSIFIER_BUNDLE.bundle_id,
        **_managed_fields(bundle, managed_bundle_status(bundle)),
    )


def model_role_statuses(config) -> tuple[RoleStatus, RoleStatus, RoleStatus]:
    """Exact per-role evidence for every configured role, in role order."""
    return (embedder_status(config), reranker_status(config), classifier_status())


def models_staging_in_progress() -> bool:
    """True while ANY registered managed bundle is being staged, any process.

    A probe, never a wait: it takes each lock non-blockingly and gives it
    straight back, so asking can never become the blocking it detects. It
    covers all three roles — the reranker and classifier downloads are the
    longest, so a probe that watched only the embedder would go quiet for
    exactly the waits its consumers (the MCP staging notice) exist to
    explain. Cheap when idle: a bundle without a staging sibling on disk is
    answered from one stat."""
    from daecore.inference.classifier import CLASSIFIER_BUNDLE
    from daecore.inference.lora_reranker import RERANK_BUNDLE_SPECS
    from daecore.inference.model.assets import model_stage_in_progress
    from daecore.inference.model.registry import EMBED_MODEL_SPECS, embed_bundle

    bundles = [embed_bundle(model_id) for model_id in EMBED_MODEL_SPECS]
    for spec in RERANK_BUNDLE_SPECS.values():
        for realization in (spec, *spec.serving_realizations):
            try:
                bundles.append(realization.managed_bundle())
            except ValueError:
                continue
    try:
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
    "RoleStatus",
    "classifier_status",
    "embedder_status",
    "model_role_statuses",
    "models_staging_in_progress",
    "reranker_applicable",
    "reranker_status",
    "selected_reranker_realization",
]
