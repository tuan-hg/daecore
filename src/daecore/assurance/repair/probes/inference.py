"""Model-cache probes used by assurance repair verification."""

from __future__ import annotations

from pathlib import Path

from daecore import envconf
from daecore.assurance.repair.probes.findings import ProbeFinding


def _check_embedder_cache(config) -> ProbeFinding:
    """Surface the embedder delivery state through the shared status authority."""
    from daecore.inference.model.status import POSTURE_MANAGED, embedder_status

    record = embedder_status(config)
    if record.ready:
        return ProbeFinding(
            'embedder', 'OK', f'{record.model_id} {record.state} at {record.location}'
        )
    if record.posture == POSTURE_MANAGED:
        detail = f' ({record.detail})' if record.detail else ''
        return ProbeFinding(
            'embedder', 'WARN',
            f'{record.model_id} {record.state}{detail} — run `daecore models prepare`',
        )
    return ProbeFinding(
        'embedder', 'WARN',
        f'{record.model_id} not found locally — run `daecore models prepare`',
    )


def _check_reranker_cache(config) -> ProbeFinding:
    name = config.reranker_model
    if name.startswith('daecore/'):
        # Explicit bring-your-own bundle path wins; trust the operator's dir.
        # Resolved through the SAME authority the status layer reads
        # (`installation_lora_dir`), not a config-object attribute — a daemon
        # holding a pinned config must not disagree with `models status`.
        try:
            from daecore.config.loader import installation_lora_dir
            bundle_dir = installation_lora_dir('reranker')
        except Exception:  # noqa: BLE001 — probes report, never crash
            bundle_dir = None
        if bundle_dir:
            # Same presence predicate as the status authority (the loader's
            # anchor file), not bare directory existence — an empty or
            # half-copied dir must not read OK here and missing there.
            from daecore.inference.model.status import _custom_dir_present
            if not _custom_dir_present(Path(bundle_dir)):
                return ProbeFinding(
                    'reranker', 'FAIL',
                    f'{name} bundle missing or incomplete at {bundle_dir}',
                )
            return ProbeFinding('reranker', 'OK', f'{name} at {bundle_dir}')
        # No configured override: probe the managed bundle the runtime resolves
        # via `make_reranker`, so a correctly download-on-demand-staged default
        # reranker reports OK instead of a spurious "set lora_dir" WARN. Only
        # WARN when the bundle is genuinely not staged yet.
        try:
            from daecore.inference.lora_reranker import (
                RERANK_BUNDLE_SPECS,
                rerank_bundle_ready,
            )
            from daecore.inference.model.status import (
                reranker_applicable,
                selected_reranker_realization,
            )
            spec = RERANK_BUNDLE_SPECS.get(name)
        except Exception as exc:  # noqa: BLE001 — probes report, never crash
            return ProbeFinding(
                'reranker', 'WARN',
                f'{name} (bundle path unresolvable: {type(exc).__name__}; '
                'set [reranker].lora_dir in the configuration authority)',
            )
        if spec is None:
            # Unknown daecore/ id with no configured override: a
            # bring-your-own bundle that hasn't been placed on disk.
            return ProbeFinding(
                'reranker', 'WARN',
                f'{name} (unknown bundle id; set [reranker].lora_dir in '
                'the configuration authority)',
            )
        if not reranker_applicable(name):
            # No realization's provider exists on this hardware, so the bundle
            # can never stage or serve: `models prepare` reports the same
            # degradation, so a "prepare" hint would loop forever. The gpu
            # check owns the hardware story; this check steps aside.
            return ProbeFinding(
                'reranker', 'SKIP',
                f'{name} has no supported accelerator on this machine — '
                'search serves fusion-only (see the gpu check)',
            )
        realization = selected_reranker_realization(name)
        if realization is None:
            # Applicability failed closed but no realization was selected:
            # the provider chain could not be inspected. The role is still
            # required — an unknown must never read as the documented
            # fusion-only degradation.
            return ProbeFinding(
                'reranker', 'WARN',
                f'{name} provider state could not be inspected — '
                'the reranker is still required',
            )
        try:
            staged_dir = realization.managed_bundle().dir()
        except ValueError as exc:  # registration inconsistency, not a crash
            return ProbeFinding(
                'reranker', 'WARN',
                f'{name} registered realization is unusable: {exc}',
            )
        if rerank_bundle_ready(realization):
            return ProbeFinding('reranker', 'OK', f'{name} staged at {staged_dir}')
        return ProbeFinding(
            'reranker', 'WARN',
            f'{name} not staged at {staged_dir} — run `daecore models prepare`',
        )
    for candidate in _model_cache_candidates(name):
        if candidate.exists():
            return ProbeFinding('reranker', 'OK', f'{name} cached at {candidate}')
    return ProbeFinding(
        'reranker', 'WARN',
        f'{name} not found in local model caches — run `daecore setup`',
    )


def _check_classifier_cache(config) -> ProbeFinding:
    """Surface the classifier staging state.

    The classifier is opt-in and fail-soft: when neither an explicit
    ``DAECORE_CLASSIFIER_DIR`` nor a staged bundle resolves, facet
    stamping degrades silently to deterministic/observation mode. That silent
    degradation is exactly the latent leak this check exists to catch.

    Outcomes:
      - OK         — an env-override dir or a verified managed bundle resolves.
      - ACTIVATION — the feature is APPLICABLE (an index exists, so facet
                     stamping is meaningful) but the bundle is not staged. Loud
                     (exit-1) so an install that never prepared the classifier
                     cannot read as success. Run ``daecore models prepare``.
      - WARN       — applicable but mis-configured (env override points at a
                     non-directory): a config error, not plain inactivity.
      - SKIP       — not applicable yet (no index built), so stamping has
                     nothing to stamp; staying loud here would be false noise.
    """
    from daecore.inference import classifier as cc
    from daecore.storage.index_generations import index_exists

    override = envconf.get('DAECORE_CLASSIFIER_DIR')
    if override:
        path = Path(str(override))
        if not path.is_dir():
            return ProbeFinding(
                'classifier', 'WARN',
                f'DAECORE_CLASSIFIER_DIR={path} is not a directory — '
                'facet stamping degraded to deterministic/observation',
            )
        # Servability, not bare existence: an empty or incomplete override
        # dir silently degrades every stamp to deterministic mode, which is
        # exactly the latent state this check exists to surface.
        if cc.available():
            return ProbeFinding('classifier', 'OK', f'classifier dir at {path} (env override)')
        return ProbeFinding(
            'classifier', 'WARN',
            f'DAECORE_CLASSIFIER_DIR={path} does not resolve to a servable '
            'bundle — facet stamping degraded to deterministic/observation',
        )
    if cc.classifier_bundle_ready():
        return ProbeFinding(
            'classifier', 'OK', f'classifier staged at {cc._classifier_bundle_dir()}'
        )
    # Applicability predicate: the classifier only matters once there is an
    # index to stamp facets onto. On a fresh install with no index yet, an
    # unstaged classifier is not an inactive-applicable feature — it is a
    # not-yet-applicable one, so SKIP rather than fire loud.
    index_applicable = False
    try:
        index_applicable = index_exists(config.index_path)
    except Exception:  # noqa: BLE001 — config shape guard; default to not-applicable
        index_applicable = False
    if not index_applicable:
        return ProbeFinding(
            'classifier', 'SKIP',
            'classifier not staged and no index built yet — '
            'facet stamping not applicable until `daecore refresh`',
        )
    return ProbeFinding(
        'classifier', 'ACTIVATION',
        'classifier not staged — facet stamping degraded to '
        'deterministic/observation; run `daecore models prepare` to activate it',
    )


def _model_cache_candidates(name: str) -> list[Path]:
    # Single source of truth lives in the shared status authority; repair
    # consumes it so the probe can't drift from what status reports.
    from daecore.inference.model.status import model_cache_candidates
    return model_cache_candidates(name)
