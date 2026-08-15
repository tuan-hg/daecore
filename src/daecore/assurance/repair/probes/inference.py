"""Model-cache probes used by assurance repair verification."""

from __future__ import annotations

from pathlib import Path

from daecore import envconf
from daecore.assurance.repair.probes.findings import ProbeFinding


def _check_reranker_cache(config) -> ProbeFinding:
    name = config.reranker_model
    if name.startswith('daecore/'):
        # Explicit bring-your-own bundle path wins; trust the operator's dir.
        bundle_dir = getattr(config, 'reranker_lora_dir', None)
        if bundle_dir:
            if not Path(bundle_dir).exists():
                return ProbeFinding('reranker', 'FAIL', f'{name} bundle missing at {bundle_dir}')
            return ProbeFinding('reranker', 'OK', f'{name} at {bundle_dir}')
        # No configured override: probe the AUTO-STAGED bundle dir the runtime
        # resolves via `make_reranker`, so a correctly download-on-demand-staged
        # default reranker reports OK instead of a spurious "set lora_dir"
        # WARN. Only WARN when the bundle is genuinely not staged yet.
        try:
            from daecore.inference.lora_reranker import (
                RERANK_BUNDLE_SPECS,
                _bundle_dir_for_model_id,
                _bundle_staged_ok,
            )
            staged_dir = _bundle_dir_for_model_id(name)
            spec = RERANK_BUNDLE_SPECS.get(name)
        except Exception as exc:  # noqa: BLE001 — probes report, never crash
            return ProbeFinding(
                'reranker', 'WARN',
                f'{name} (bundle path unresolvable: {type(exc).__name__}; '
                'set [reranker].lora_dir in the configuration authority)',
            )
        if spec is not None and spec.required_provider is not None:
            # A provider-gated bundle on hardware without that provider can
            # never stage or serve: `warm` refuses before download, so a
            # "run `daecore runtime warm`" hint would loop forever. The gpu
            # check owns the hardware story; this check steps aside.
            try:
                from daecore.inference.accelerator import detect_accelerator_status
                available = list(detect_accelerator_status().providers)
            except Exception:  # noqa: BLE001 — probe failure keeps the staging report
                available = None
            if available is not None and spec.required_provider not in available:
                return ProbeFinding(
                    'reranker', 'SKIP',
                    f'{name} requires {spec.required_provider}, which this '
                    'machine does not offer — search serves fusion-only '
                    '(see the gpu check)',
                )
        if spec is not None and _bundle_staged_ok(staged_dir, spec):
            return ProbeFinding('reranker', 'OK', f'{name} staged at {staged_dir}')
        if spec is None:
            # Unknown daecore/ id with no configured override: a
            # bring-your-own bundle that hasn't been placed on disk.
            return ProbeFinding(
                'reranker', 'WARN',
                f'{name} (unknown bundle id; set [reranker].lora_dir in '
                'the configuration authority)',
            )
        return ProbeFinding(
            'reranker', 'WARN',
            f'{name} not staged at {staged_dir} — run `daecore runtime warm`',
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
      - OK         — an env-override dir or a staged bundle resolves.
      - ACTIVATION — the feature is APPLICABLE (an index exists, so facet
                     stamping is meaningful) but the bundle is not staged. Loud
                     (exit-1) so an install that never warmed the classifier
                     cannot read as success. Run ``daecore runtime warm``.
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
        if path.is_dir():
            return ProbeFinding('classifier', 'OK', f'classifier dir at {path} (env override)')
        return ProbeFinding(
            'classifier', 'WARN',
            f'DAECORE_CLASSIFIER_DIR={path} is not a directory — '
            'facet stamping degraded to deterministic/observation',
        )
    staged = cc._classifier_bundle_dir()
    if cc._classifier_staged_ok(staged, cc.CLASSIFIER_BUNDLE):
        return ProbeFinding('classifier', 'OK', f'classifier staged at {staged}')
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
        'deterministic/observation; run `daecore runtime warm` to activate it',
    )


def _model_cache_candidates(name: str) -> list[Path]:
    # Single source of truth lives in the low-level warm helper; repair consumes
    # it so the probe can't drift between the health check and the warm-skip.
    from daecore.inference.warm import model_cache_candidates
    return model_cache_candidates(name)
