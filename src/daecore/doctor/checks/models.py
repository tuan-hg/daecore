"""Model-cache (embedder/reranker/classifier/admission-prototypes) doctor checks."""

from __future__ import annotations

import json
from pathlib import Path

from daecore import envconf
from daecore.doctor.checks._common import DoctorFinding


def _check_embedder_cache(config) -> DoctorFinding:
    """Best-effort: check if the configured embedder is locally cached."""
    name = config.embedder_model
    # `daecore/...` is a local LoRA bundle — check the configured dir or default.
    if name.startswith('daecore/'):
        bundle_dir = getattr(config, 'embedder_lora_dir', None)
        if not bundle_dir:
            try:
                from daecore.inference.lora_embedder import (
                    _resolve_default_onnx_dir,
                )
                bundle_dir = str(_resolve_default_onnx_dir())
            except Exception:
                return DoctorFinding('embedder', 'WARN', f'{name} (LoRA path unresolvable; set [embedder].lora_dir in the configuration authority)')
        bundle_path = Path(bundle_dir)
        if not bundle_path.exists():
            return DoctorFinding('embedder', 'FAIL', f'{name} bundle missing at {bundle_path}')
        return DoctorFinding('embedder', 'OK', f'{name} bundle at {bundle_path}')
    # Hugging Face / fastembed model — heuristic across both cache roots.
    candidates = _model_cache_candidates(name)
    for c in candidates:
        if c.exists():
            return DoctorFinding('embedder', 'OK', f'{name} cached at {c}')
    return DoctorFinding(
        'embedder', 'WARN',
        f'{name} not found in local model caches — run `daecore setup` to pre-download',
    )


def _check_reranker_cache(config) -> DoctorFinding:
    name = config.reranker_model
    if name.startswith('daecore/'):
        # Explicit bring-your-own bundle path wins; trust the operator's dir.
        bundle_dir = getattr(config, 'reranker_lora_dir', None)
        if bundle_dir:
            if not Path(bundle_dir).exists():
                return DoctorFinding('reranker', 'FAIL', f'{name} bundle missing at {bundle_dir}')
            return DoctorFinding('reranker', 'OK', f'{name} at {bundle_dir}')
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
        except Exception as exc:  # noqa: BLE001 — doctor reports, never crashes
            return DoctorFinding(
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
                return DoctorFinding(
                    'reranker', 'SKIP',
                    f'{name} requires {spec.required_provider}, which this '
                    'machine does not offer — search serves fusion-only '
                    '(see the gpu check)',
                )
        if spec is not None and _bundle_staged_ok(staged_dir, spec):
            return DoctorFinding('reranker', 'OK', f'{name} staged at {staged_dir}')
        if spec is None:
            # Unknown daecore/ id with no configured override: a
            # bring-your-own bundle that hasn't been placed on disk.
            return DoctorFinding(
                'reranker', 'WARN',
                f'{name} (unknown bundle id; set [reranker].lora_dir in '
                'the configuration authority)',
            )
        return DoctorFinding(
            'reranker', 'WARN',
            f'{name} not staged at {staged_dir} — run `daecore runtime warm`',
        )
    for candidate in _model_cache_candidates(name):
        if candidate.exists():
            return DoctorFinding('reranker', 'OK', f'{name} cached at {candidate}')
    return DoctorFinding(
        'reranker', 'WARN',
        f'{name} not found in local model caches — run `daecore setup`',
    )


def _check_classifier_cache(config) -> DoctorFinding:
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
            return DoctorFinding('classifier', 'OK', f'classifier dir at {path} (env override)')
        return DoctorFinding(
            'classifier', 'WARN',
            f'DAECORE_CLASSIFIER_DIR={path} is not a directory — '
            'facet stamping degraded to deterministic/observation',
        )
    staged = cc._classifier_bundle_dir()
    if cc._classifier_staged_ok(staged, cc.CLASSIFIER_BUNDLE):
        return DoctorFinding('classifier', 'OK', f'classifier staged at {staged}')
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
        return DoctorFinding(
            'classifier', 'SKIP',
            'classifier not staged and no index built yet — '
            'facet stamping not applicable until `daecore refresh`',
        )
    return DoctorFinding(
        'classifier', 'ACTIVATION',
        'classifier not staged — facet stamping degraded to '
        'deterministic/observation; run `daecore runtime warm` to activate it',
    )


def _model_cache_candidates(name: str) -> list[Path]:
    # Single source of truth lives in the low-level warm helper; doctor consumes
    # it so the probe can't drift between the health check and the warm-skip.
    from daecore.inference.warm import model_cache_candidates
    return model_cache_candidates(name)


def _check_admission_prototypes(config) -> DoctorFinding:
    """Surface the health of the corpus-admission Stage-3 prototype axis: the
    in-wheel knowledge-vs-junk exemplar set (``data/admission_prototypes.jsonl``,
    loaded via ``admission.prototypes.load_prototypes()``) and its fingerprint-
    keyed embedded-vector cache under ``<home>/admission/prototype_cache/``.

    This covers only the STATIC prototype artifact and its embedder-global
    vector cache -- both available without a live index. The per-workspace
    admission-decision cache and an uncertain-band-rate signal need real
    per-workspace history to measure against and are a separate, later check.

    Outcomes:
      - FAIL -- the in-wheel prototype set fails to load, or loads with an
        empty knowledge or junk class. ``ProtoScorer`` requires at least one
        exemplar of each class and raises on first use in that state, so
        Stage 3 would be broken for every workspace until the package data
        is repaired.
      - WARN -- a thin-but-nonzero class (fewer than the ``mean_top3`` mode's
        own nearest-neighbor count, degrading that mode to mean-of-all), or a
        present cache file is corrupt/unparseable (``ProtoScorer`` treats this
        as a cache miss and replaces it on the next Stage-3 pass).
      - OK -- the prototype set loads with both classes populated, and the
        vector cache either has not been needed yet (the designed lazy state)
        or parses with non-empty vectors.
    """
    from daecore.admission.prototypes import _MEAN_TOP_K, ProtoScorer, load_prototypes

    try:
        prototypes = load_prototypes()
    except Exception as exc:  # noqa: BLE001 — doctor reports, never crashes
        return DoctorFinding(
            'admission-prototypes', 'FAIL',
            f'in-wheel prototype set failed to load ({type(exc).__name__}: {exc}) — '
            'Stage-3 admission fails open on every student abstention (no semantic '
            'exclude) until the daecore package data is repaired (reinstall daecore).',
        )

    n_knowledge = sum(1 for p in prototypes if p.label == 'knowledge')
    n_junk = sum(1 for p in prototypes if p.label == 'junk')
    counts_detail = f'{n_knowledge} knowledge / {n_junk} junk exemplars'

    if n_knowledge == 0 or n_junk == 0:
        return DoctorFinding(
            'admission-prototypes', 'FAIL',
            f'prototype set has {counts_detail} — scoring requires at least one '
            'exemplar of each class and raises on first use; Stage 3 is broken '
            'until data/admission_prototypes.jsonl is repaired.',
        )

    warnings: list[str] = []
    if n_knowledge < _MEAN_TOP_K or n_junk < _MEAN_TOP_K:
        warnings.append(
            f'prototype set is thin ({counts_detail}); fewer than the mean_top3 '
            f"mode's own k={_MEAN_TOP_K} in a class degrades that mode to "
            'mean-of-all (harmless for the default nearest mode) — verify '
            'data/admission_prototypes.jsonl was not truncated'
        )

    # Pure path/fingerprint computation below -- constructing a ProtoScorer
    # never embeds (that happens lazily inside .score_batch/._ensure_loaded,
    # neither of which this check calls), so this cannot itself trigger the
    # embed pass it exists to report on.
    def _unused_embed_fn(_texts):
        raise AssertionError('admission-prototypes doctor check must never embed')

    from daecore.inference.model_registry import admission_embedder_fingerprint

    scorer = ProtoScorer(
        embed_fn=_unused_embed_fn,
        embedder_fingerprint=admission_embedder_fingerprint(
            config.embedder_model
        ),
        prototypes=prototypes,
    )
    cache_path = scorer._cache_path()
    cache_detail = f'vector cache warm at {cache_path}'

    if not cache_path.exists():
        cache_detail = (
            f'vector cache not yet created at {cache_path}; it will be built '
            'automatically if Stage-3 admission needs it'
        )
    else:
        try:
            raw = json.loads(cache_path.read_text(encoding='utf-8'))
            know_vecs, junk_vecs = raw['knowledge_vectors'], raw['junk_vectors']
            if not know_vecs or not junk_vecs:
                raise ValueError('empty knowledge_vectors or junk_vectors')
        except Exception as exc:  # noqa: BLE001 — doctor reports, never crashes
            # `ProtoScorer._read_cache` treats these same failure shapes as a
            # cache miss and silently re-embeds + overwrites on the next
            # Stage-3 pass -- self-healing, so this WARNs rather than FAILs
            # (same tier as "not yet created").
            warnings.append(
                f'vector cache at {cache_path} is corrupt/unparseable '
                f'({type(exc).__name__}: {exc}); self-heals on the next Stage-3 pass'
            )
        else:
            cache_detail = (
                f'vector cache warm at {cache_path} '
                f'({len(know_vecs)} knowledge / {len(junk_vecs)} junk vectors)'
            )

    if warnings:
        return DoctorFinding(
            'admission-prototypes', 'WARN', f'{counts_detail}; ' + '; '.join(warnings),
        )
    return DoctorFinding('admission-prototypes', 'OK', f'{counts_detail}; {cache_detail}')
