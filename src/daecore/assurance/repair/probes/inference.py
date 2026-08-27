"""Model-cache probes used by assurance repair verification."""

from __future__ import annotations

from daecore.assurance.repair.probes.findings import ProbeFinding


def _check_embedder_cache(config) -> ProbeFinding:
    """Surface the embedder delivery state through the shared status authority."""
    from daecore.inference.model.status import embedder_status

    record = embedder_status(config)
    if record.ready:
        return ProbeFinding(
            'embedder', 'OK', f'{record.model_id} {record.state} at {record.location}'
        )
    detail = f' ({record.detail})' if record.detail else ''
    return ProbeFinding(
        'embedder', 'WARN',
        f'{record.model_id} {record.state}{detail} — run `daecore models prepare`',
    )


def _check_reranker_cache(config) -> ProbeFinding:
    name = config.reranker_model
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
            f'{name} registration could not be inspected: {type(exc).__name__}',
        )
    if spec is None:
        return ProbeFinding('reranker', 'FAIL', f'{name} is not release-registered')
    if not reranker_applicable(name):
        return ProbeFinding(
            'reranker', 'SKIP',
            f'{name} has no supported accelerator on this machine — '
            'search serves fusion-only (see the gpu check)',
        )
    realization = selected_reranker_realization(name)
    if realization is None:
        return ProbeFinding(
            'reranker', 'WARN',
            f'{name} provider state could not be inspected — the reranker is still required',
        )
    try:
        staged_dir = realization.managed_bundle().dir()
    except ValueError as exc:
        return ProbeFinding(
            'reranker', 'WARN', f'{name} registered realization is unusable: {exc}',
        )
    if rerank_bundle_ready(realization):
        return ProbeFinding('reranker', 'OK', f'{name} staged at {staged_dir}')
    return ProbeFinding(
        'reranker', 'WARN',
        f'{name} not staged at {staged_dir} — run `daecore models prepare`',
    )


def _check_classifier_cache(config) -> ProbeFinding:
    """Surface the classifier staging state.

    When the managed bundle is absent, facet stamping degrades silently to
    deterministic/observation mode. That silent
    degradation is exactly the latent leak this check exists to catch.

    Outcomes:
      - OK         — the verified managed bundle resolves.
      - ACTIVATION — the feature is APPLICABLE (an index exists, so facet
                     stamping is meaningful) but the bundle is not staged. Loud
                     (exit-1) so an install that never prepared the classifier
                     cannot read as success. Run ``daecore models prepare``.
      - SKIP       — not applicable yet (no index built), so stamping has
                     nothing to stamp; staying loud here would be false noise.
    """
    from daecore.inference import classifier as cc
    from daecore.storage.index_generations import index_exists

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


def _check_model_cache() -> ProbeFinding:
    """Surface model-cache accounting: staging residue and collection blockers.

    Read-only and hash-free (`inspect_model_cache` never streams payloads).
    Blockers mean bounded cache collection is constrained — bytes that look
    reclaimable are pinned by a runtime lease or an unreadable ledger — which
    an operator otherwise discovers only as unexplained disk growth. That is
    a documented safe steady state (an older installed runtime may predate
    ownership records and stays protected until replaced), so blockers
    surface as INFO evidence: they must not fail Doctor on a healthy install
    or route into the model-preparation repair, which cannot release a
    lease it does not own. An uninspectable cache stays WARN — accounting
    that cannot be read at all is a real fault preparation can rebuild.
    """
    from daecore.inference.model.cache import inspect_model_cache

    try:
        cache = inspect_model_cache()
    except Exception as exc:  # noqa: BLE001 — probes report, never crash
        return ProbeFinding(
            'model-cache', 'WARN',
            f'model cache could not be inspected: {type(exc).__name__}: {exc}',
        )
    detail = (
        f'{cache.managed_bundles} bundle(s), '
        f'{cache.unique_bundle_bytes} unique payload byte(s)'
    )
    if cache.staging_bytes:
        detail += f', {cache.staging_bytes} resumable staging byte(s)'
    if cache.blockers:
        shown = '; '.join(cache.blockers[:3])
        more = len(cache.blockers) - 3
        if more > 0:
            shown += f' (+{more} more)'
        return ProbeFinding(
            'model-cache', 'INFO',
            f'cache collection constrained — {shown} · {detail}',
        )
    return ProbeFinding('model-cache', 'OK', detail)
