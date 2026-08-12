"""The warm command: embedder, reranker, and classifier warmup."""
from __future__ import annotations

import sys
import time
from contextlib import nullcontext

from daecore.cli import exit_codes


def cmd_warm(args, *, config_override=None, connected: bool = False):
    # Pre-download the resolved (config-or-env) models, not the env-time
    # defaults — otherwise users with a TOML LoRA config would download
    # bge-base unnecessarily and never download their LoRA.
    import daecore.cli.retrieval_commands as _pkg
    from daecore import storage, term
    from daecore.inference.comprehension_classifier import (
        CLASSIFIER_BUNDLE,
        _classifier_bundle_dir,
        _classifier_staged_ok,
    )
    from daecore.inference.warm import (
        models_already_warm,
        record_warm,
        warm_classifier,
        warm_embedder,
        warm_reranker,
    )
    config = config_override if config_override is not None else _pkg._load_config(args)
    if not _pkg._approved_install_config_matches(config):
        return exit_codes.FAILED
    embedder = config.embedder_model
    reranker = config.reranker_model
    # `cmd_setup` runs the same allow-list check that `make_embedder` /
    # `make_reranker` enforce at runtime. Without it, a user with
    # `DAECORE_EMBED_MODEL=evil/typosquat` would download a malicious
    # model at setup time before the runtime guard had a chance to fire.
    try:
        storage._check_model_allowed(
            embedder, storage.ALLOWED_EMBEDDER_MODELS, 'embedder',
        )
        storage._check_model_allowed(
            reranker, storage.ALLOWED_RERANKER_MODELS, 'reranker',
        )
    except ValueError as e:
        term.step('fail', 'model not allowed', detail=str(e), stream=sys.stdout)
        term.fix_hint('daecore reports stats', stream=sys.stdout)
        return exit_codes.FAILED
    def _classifier_staged() -> bool:
        try:
            return _classifier_staged_ok(_classifier_bundle_dir(), CLASSIFIER_BUNDLE)
        except Exception:  # noqa: BLE001 — an unresolvable bundle dir means "not staged"
            return False

    # Skip the cold load entirely only when ALL bundles are present. The
    # classifier is part of "warm" now (the doctor remediation points users
    # here), so its staged state gates the skip alongside the embedder/reranker
    # cache — the configured model id is the version key, so a model change
    # re-warms.
    emb_rer_warm = models_already_warm(embedder, reranker)
    clf_staged = _classifier_staged()
    if emb_rer_warm and clf_staged:
        if not connected:
            term.summary('models already warm -- nothing to download', stream=sys.stdout)
        return exit_codes.OK
    lifecycle = (
        nullcontext(None)
        if connected
        else term.lifecycle('Model preparation', stream=sys.stdout)
    )
    with lifecycle as flow:
        if flow is not None:
            flow.stage(
                'resolved',
                'Resolving model bundles',
                detail=f'{embedder} · {reranker} · comprehension classifier',
            )
            flow.stage(
                'preflight',
                'Validating model allowlist and cache',
                detail='downloading only missing approved bundles',
            )
        t0 = time.perf_counter()
        reranker_available = True
        # A cold first warm downloads the model bundle over the network and then
        # cold-loads it — seconds to minutes with nothing to show. term.task
        # keeps each blocking download visibly alive.
        if emb_rer_warm:
            term.step('skip', 'embedder', detail=f'{embedder} (cached)', stream=sys.stdout)
            term.step('skip', 'reranker', detail=f'{reranker} (cached)', stream=sys.stdout)
        else:
            if flow is not None:
                flow.stage('apply', 'Warming embedder bundle', detail=str(embedder))
            with term.task('embedder', stream=sys.stdout) as t:
                try:
                    warm_embedder(embedder)
                    t.stop(detail=str(embedder))
                except Exception as exc:
                    t.stop('fail', detail=f'download failed: {exc}')
                    term.fix_hint('daecore runtime warm', stream=sys.stdout)
                    if flow is not None:
                        flow.finish(
                            'failed',
                            detail='embedder cache could not be verified',
                        )
                    return exit_codes.FAILED
            if flow is not None:
                flow.stage('apply', 'Warming reranker bundle', detail=str(reranker))
            with term.task('reranker', stream=sys.stdout) as t:
                try:
                    warm_reranker(reranker)
                    t.stop(detail=str(reranker))
                except Exception as exc:
                    if getattr(exc, 'degradation_code', None) == (
                        'reranker-provider-unavailable'
                    ):
                        reranker_available = False
                        t.stop(
                            'warn',
                            detail=(
                                f'skipped: {exc}; search will serve fusion-only'
                            ),
                        )
                    else:
                        t.stop('fail', detail=f'download failed: {exc}')
                        term.fix_hint('daecore runtime warm', stream=sys.stdout)
                        if flow is not None:
                            flow.finish(
                                'failed',
                                detail='reranker cache could not be verified',
                            )
                        return exit_codes.FAILED
            # The marker represents both configured inference bundles. A
            # provider-skipped reranker is not warm, and recording it would
            # suppress the retry after CUDA becomes available.
            if reranker_available:
                record_warm(embedder, reranker)
        # Classifier staging is fail-soft: deterministic stamping remains.
        if clf_staged:
            term.step(
                'skip',
                'classifier',
                detail='comprehension-classifier (cached)',
                stream=sys.stdout,
            )
        else:
            if flow is not None:
                flow.stage(
                    'apply',
                    'Warming classifier bundle',
                    detail='comprehension-classifier',
                )
            with term.task('classifier', stream=sys.stdout) as t:
                warm_classifier(config)
                if _classifier_staged():
                    t.stop(detail='comprehension-classifier')
                else:
                    t.stop('warn', detail='staging failed; facet stamping degraded')
                    term.fix_hint('daecore runtime warm', stream=sys.stdout)
        elapsed = term._fmt_secs(time.perf_counter() - t0)
        if flow is not None:
            flow.stage('verify', 'Verifying warmed bundles', detail='cache receipts current')
            detail = (
                f'models cached in {elapsed}'
                if emb_rer_warm or reranker_available
                else f'available models cached in {elapsed}; reranker skipped'
            )
            flow.finish('complete', detail=detail)
        return exit_codes.OK
