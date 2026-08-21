"""Read-only status authority for the three managed model roles.

One place answers "what model serves this role, where, and is it ready" for
the embedder, reranker, and classifier. The CLI ``models status`` command,
the assurance inventory provider, and Doctor's repair probes consume these
records instead of re-deriving posture rules. ``reports stats`` deliberately
uses its cheaper serving-identity view and does not hash every bundle.

Everything here is offline and mutation-free: managed bundles are verified
against their exact registered manifests through the shared managed-artifact
layer; custom (bring-your-own) directories and fastembed-native cache
locations are probed for presence only and are never called "verified" —
there is no registered manifest to verify them against.
"""
from __future__ import annotations

import os
import tempfile
from dataclasses import dataclass
from pathlib import Path

from daecore.inference.model.assets import (
    BundleStatus,
    ManagedBundle,
    expected_download_bytes,
    expected_installed_bytes,
    managed_bundle_status,
)

POSTURE_MANAGED = "managed"
POSTURE_CUSTOM = "custom"
POSTURE_NATIVE = "native"


@dataclass(frozen=True, slots=True)
class RoleStatus:
    """One configured role's model identity, posture, and on-disk evidence.

    ``ready`` means: a managed bundle verified against its exact registered
    manifest, or a custom/native bundle whose anchor file is present. The
    ``state`` for managed roles is the shared layer's exact verdict
    (``verified``/``staging``/``unstable``/``incomplete``/``corrupt``/
    ``missing``); custom and native roles report ``present``/``missing``
    because presence is all that can honestly be claimed for unmanaged bytes.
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


def model_cache_candidates(name: str) -> list[Path]:
    """Candidate on-disk locations for a Hugging Face / fastembed model bundle.

    Presence heuristic for UNMANAGED (fastembed-native) ids only — managed
    roles are verified against their registered manifests and never consult
    this. Existence of any one candidate means the model is available locally
    and a re-download is unnecessary.
    """
    name_dash = name.replace('/', '--')
    name_path = name.replace('/', os.sep)
    hub_override = os.environ.get('HF_HUB_CACHE')
    hf_home = os.environ.get('HF_HOME')
    if hub_override:
        hub_cache = Path(hub_override).expanduser()
    elif hf_home:
        hub_cache = Path(hf_home).expanduser() / 'hub'
    else:
        xdg_cache = os.environ.get('XDG_CACHE_HOME')
        cache_root = (
            Path(xdg_cache).expanduser()
            if xdg_cache
            else Path.home() / '.cache'
        )
        hub_cache = cache_root / 'huggingface' / 'hub'
    fastembed_env = os.environ.get('FASTEMBED_CACHE_PATH')
    fastembed_cache = (
        Path(fastembed_env).expanduser()
        if fastembed_env
        else Path(tempfile.gettempdir()) / 'fastembed_cache'
    )
    leaf = name.rsplit('/', 1)[-1]
    return [
        hub_cache / f'models--{name_dash}',
        hub_cache.parent / 'fastembed_cache' / name_path,
        hub_cache.parent / name_path,
        fastembed_cache / f'models--{name_dash}',
        fastembed_cache / name_path,
        fastembed_cache / f'fast-{leaf}',
    ]


def _custom_embedder_dir() -> Path | None:
    """Resolve the bring-your-own embedder directory with the SAME rules the
    loader uses, so presence checks can never disagree with what the runtime
    will actually open. (The reranker resolves its custom directory through
    ``installation_lora_dir`` / ``_bundle_dir_for_model_id`` in
    :func:`reranker_status` — there is deliberately no generic per-role
    resolver here for a future caller to mistake for one.)"""
    try:
        from daecore.inference.lora_embedder import _resolve_default_onnx_dir

        return Path(_resolve_default_onnx_dir())
    except Exception:  # noqa: BLE001 — an unresolvable bundle is simply "not present"
        return None


def _custom_dir_present(directory: Path | None) -> bool:
    """Whether an unmanaged ONNX role has the minimum loadable shape.

    Presence is still not verification, but tokenizer-only directories cannot
    be called ready when every loader also requires an ONNX graph.
    """
    if not directory:
        return False
    root = Path(directory)
    return (root / 'tokenizer.json').is_file() and any(
        (root / name).is_file() for name in ('model_int8.onnx', 'model.onnx')
    )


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
    if model_id.startswith("daecore/"):
        directory = _custom_embedder_dir()
        present = _custom_dir_present(directory)
        return RoleStatus(
            role="embedder",
            model_id=model_id,
            posture=POSTURE_CUSTOM,
            ready=present,
            state="present" if present else "missing",
            location=str(directory) if directory else None,
        )
    bundle = embed_bundle(model_id)
    if bundle is not None:
        return RoleStatus(
            role="embedder",
            model_id=model_id,
            **_managed_fields(bundle, managed_bundle_status(bundle)),
        )
    anchor = next(
        (path for path in model_cache_candidates(model_id) if path.exists()), None
    )
    return RoleStatus(
        role="embedder",
        model_id=model_id,
        posture=POSTURE_NATIVE,
        ready=anchor is not None,
        state="present" if anchor is not None else "missing",
        location=str(anchor) if anchor is not None else None,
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
    from daecore.config.loader import installation_lora_dir
    from daecore.inference.lora_reranker import (
        RERANK_BUNDLE_SPECS,
        _bundle_dir_for_model_id,
    )

    model_id = str(config.reranker_model)
    if model_id.startswith("daecore/"):
        explicit = installation_lora_dir("reranker")
        if explicit:
            directory = Path(explicit)
            present = _custom_dir_present(directory)
            return RoleStatus(
                role="reranker",
                model_id=model_id,
                posture=POSTURE_CUSTOM,
                ready=present,
                state="present" if present else "missing",
                location=str(directory),
            )
        spec = RERANK_BUNDLE_SPECS.get(model_id)
        if spec is not None:
            applicable = reranker_applicable(model_id)
            realization = selected_reranker_realization(model_id)
            if realization is None:
                if applicable:
                    # Applicability failed closed but no realization could be
                    # selected: the provider chain could not be inspected.
                    # "not-applicable" here would excuse a role that is still
                    # required — report the unknown honestly instead.
                    return RoleStatus(
                        role="reranker",
                        model_id=model_id,
                        posture=POSTURE_MANAGED,
                        ready=False,
                        state="unknown",
                        applicable=True,
                        hf_repo=spec.hf_repo,
                        revision=spec.revision,
                        detail=(
                            "provider state could not be inspected; "
                            "the reranker is still required"
                        ),
                    )
                return RoleStatus(
                    role="reranker",
                    model_id=model_id,
                    posture=POSTURE_MANAGED,
                    ready=False,
                    state="not-applicable",
                    applicable=False,
                    hf_repo=spec.hf_repo,
                    revision=spec.revision,
                    detail="no supported accelerator; search serves fusion order",
                )
            try:
                bundle = realization.managed_bundle()
            except ValueError as exc:
                # A registered realization without an artifact manifest is a
                # registration inconsistency; status reports it, never raises
                # out of the assurance provider or the CLI.
                return RoleStatus(
                    role="reranker",
                    model_id=model_id,
                    posture=POSTURE_MANAGED,
                    ready=False,
                    state="unknown",
                    applicable=applicable,
                    hf_repo=spec.hf_repo,
                    revision=spec.revision,
                    realization=realization.realization,
                    detail=f"registered realization is unusable: {exc}",
                )
            fields = _managed_fields(bundle, managed_bundle_status(bundle))
            fields["applicable"] = applicable
            fields["realization"] = realization.realization
            return RoleStatus(role="reranker", model_id=model_id, **fields)
        directory = _bundle_dir_for_model_id(model_id)
        present = _custom_dir_present(directory)
        return RoleStatus(
            role="reranker",
            model_id=model_id,
            posture=POSTURE_CUSTOM,
            ready=present,
            state="present" if present else "missing",
            location=str(directory),
        )
    anchor = next(
        (path for path in model_cache_candidates(model_id) if path.exists()), None
    )
    return RoleStatus(
        role="reranker",
        model_id=model_id,
        posture=POSTURE_NATIVE,
        ready=anchor is not None,
        state="present" if anchor is not None else "missing",
        location=str(anchor) if anchor is not None else None,
    )


def classifier_status() -> RoleStatus:
    """Posture and readiness of the classifier bundle."""
    from daecore import envconf
    from daecore.inference.classifier import CLASSIFIER_BUNDLE

    override = envconf.get("DAECORE_CLASSIFIER_DIR")
    if override:
        from daecore.inference.classifier import available

        directory = Path(str(override))
        # `available()` resolves through the same override precedence the
        # write path stamps with, so the status can never call a directory
        # ready while every stamp silently degrades to deterministic mode.
        servable = directory.is_dir() and available()
        if servable:
            state = "present"
        elif directory.is_dir():
            state = "incomplete"
        else:
            state = "missing"
        return RoleStatus(
            role="classifier",
            model_id=CLASSIFIER_BUNDLE.bundle_id,
            posture=POSTURE_CUSTOM,
            ready=servable,
            state=state,
            location=str(directory),
            detail=(
                ""
                if servable or state == "missing"
                else "does not resolve to a servable classifier bundle; "
                "facet stamping degrades to deterministic mode"
            ),
        )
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
    "POSTURE_CUSTOM",
    "POSTURE_MANAGED",
    "POSTURE_NATIVE",
    "RoleStatus",
    "classifier_status",
    "embedder_status",
    "model_cache_candidates",
    "model_role_statuses",
    "models_staging_in_progress",
    "reranker_applicable",
    "reranker_status",
    "selected_reranker_realization",
]
