"""Setup's model step: disclose the transfer, then prepare the models.

Setup and update prepare models before activation, and startup never
downloads or stages. The step starts by disclosing exactly what it would
transfer. A failed step is retried with `daecore setup`; on an installed
system `daecore update --models` runs this step to repair the models.
"""
from __future__ import annotations

import sys
import time
from contextlib import nullcontext

from daecore import exit_codes
from daecore.term import format_bytes


def cmd_models_prepare(args, *, config_override=None, connected: bool = False,
                       rerun: str = 'daecore setup', memory_wait=None, on_failure=None) -> int:
    """Download, verify, and probe the configured models; report honestly.

    A rendering shell over the ONE shared orchestration
    (`inference.model_preparation.prepare_models`) — setup calls this step,
    `update --models` runs it for the installed version and a code update
    prepares through the same function, so all produce the same on-disk state
    for the same fault; a failure names ``rerun``. Exit codes: 0 when every configured role was delivered,
    byte-verified, and functionally probed; 4 when a documented degradation
    stands (no supported reranker accelerator, or the classifier could not
    stage — fusion-only search / unavailable labeling); 1 when a required
    component failed. A failed embedder stops the run; a hard reranker
    failure still prepares the classifier before exiting 1. Probing runs on
    EVERY invocation, even when the bytes already
    verify: byte identity cannot prove a session still constructs after a
    runtime change, and update prepares through the new runtime for exactly
    that proof. A check refused for memory waits and tries again for as long
    as ``memory_wait`` allows; left out, the shared bounded wait applies.
    ``on_failure`` receives each failed role's outcome, so setup's receipt
    can name the cause and its fix after this step's rows are gone. A
    caller that passes it closes with that fix itself, so these rows carry
    no fix of their own.
    The daemon owns in-memory loading in
    the background — a successful run means verified, servable bytes on
    disk, never a warm daemon.
    """
    from daecore import term
    from daecore.config import load_config
    from daecore.daemon.runtime import lease_runtime_targets
    from daecore.inference.model.cache import collect_model_cache
    from daecore.inference.model_preparation import (
        PREPARE_DEGRADED,
        PREPARE_FAILED,
        prepare_models,
    )
    from daecore.inference.model_progress import model_preparation_observer
    from daecore.storage.index import model_policy

    config = config_override if config_override is not None else load_config()
    from daecore.inference.memory_budget import pin_gpu_reserve_mb

    pin_gpu_reserve_mb(config.resources.gpu_reserve_mb)
    embedder = config.embedder_model
    reranker = config.reranker_model
    # The same release-identity check `make_embedder` / `make_reranker`
    # enforce at runtime (and `prepare_models` re-checks). This is defense in
    # depth for hand-built Config objects outside the authority loader.
    try:
        model_policy.check_model_allowed(
            embedder, model_policy.ALLOWED_EMBEDDER_MODELS, 'embedder',
        )
        model_policy.check_model_allowed(
            reranker, model_policy.ALLOWED_RERANKER_MODELS, 'reranker',
        )
    except ValueError as e:
        term.step('fail', 'Model identity mismatch', detail=str(e), stream=sys.stdout)
        term.fix_hint('daecore status', stream=sys.stdout)
        return exit_codes.FAILED
    # Disclose the owed work before any transfer: the missing bundles, the
    # expected bytes when known, and the disk they need. The plan and the run
    # resolve bundles through the same status/registry authority, so what is
    # shown is what is staged. A provable shortfall refuses here, before any
    # download starts; an unknown size is reported as unknown, never invented.
    from daecore.classifier.installation import installed
    from daecore.inference.model_preparation import preparation_plan

    plan = preparation_plan(config)
    for transfer in plan.transfers:
        size = (
            f'{format_bytes(transfer.download_bytes)} to download'
            if transfer.download_bytes is not None
            else 'download size unknown'
        )
        parts = term.count(len(transfer.artifacts), 'artifact') if transfer.artifacts else 'state unknown'
        term.step(
            'info',
            f'{transfer.role.capitalize()} model',
            detail=f'{transfer.identity} — {parts} · {size}',
            stream=sys.stdout,
        )
    if plan.transfers:
        # Known sizes always show; an unknown remainder is flagged, never
        # allowed to erase the bytes that ARE known.
        if plan.known_download_bytes:
            total_part = f'{format_bytes(plan.known_download_bytes)} to download'
            if plan.has_unknown_sizes:
                total_part += ' plus an unknown remainder'
        elif plan.has_unknown_sizes:
            total_part = 'total download size unknown'
        else:
            total_part = f'{format_bytes(0)} to download'
        term.step(
            'info',
            'Transfer total',
            detail=(
                total_part
                + ' · '
                + (f'{format_bytes(plan.free_disk_bytes)} free on the model volume'
                   if plan.free_disk_bytes is not None
                   else 'free disk space unknown')
            ),
            stream=sys.stdout,
        )
    from daecore.artifact_cleanup import prepare_model_capacity
    from daecore.inference.model_progress import report_capacity_preparation

    capacity = prepare_model_capacity(config, initial=plan)
    if not report_capacity_preparation(capacity, rerun='the command again', stream=sys.stdout, error_stream=sys.stderr):
        return exit_codes.FAILED
    plan = capacity.after
    lifecycle = (
        nullcontext(None)
        if connected
        else term.lifecycle(
            f'Preparing {term.count(len(plan.transfers), "local model")}' if plan.transfers
            else 'Checking the local models',
            stream=sys.stdout,
        )
    )
    with lifecycle as flow:
        if flow is not None:
            flow.stage(
                'resolved',
                'Resolving model bundles',
                detail=f'{embedder} · {reranker}' + (' · classifier' if installed() else ''),
            )
            flow.stage(
                'preflight',
                'Verifying registered artifacts',
                detail=(
                    'downloading only missing or unverified bytes'
                    if plan.transfers
                    else 'all bundles verified; probing only'
                ),
            )
        t0 = time.perf_counter()
        from daecore.retrieval.searcher import require_relevance_mapping

        result = prepare_models(
            config, observe=model_preparation_observer(config, rerun=rerun, fixes=on_failure is None),
            collect=lambda: collect_model_cache(runtime_targets=lease_runtime_targets),
            require_mapping=lambda reranker: require_relevance_mapping(reranker, config.embedder_model),
            memory_wait=memory_wait,
        )
        failed = [o for o in result.roles if o.state == PREPARE_FAILED]
        for outcome in failed if on_failure is not None else ():
            on_failure(outcome)
        degraded = [o.role for o in result.roles if o.state == PREPARE_DEGRADED]
        # A refused folder already closed its row with the fix that names the rerun.
        if (failed or degraded) and on_failure is None and not any(o.remedy for o in result.roles):
            term.fix_hint(rerun, stream=sys.stdout)
        elapsed = term.fmt_secs(time.perf_counter() - t0)
        cache = result.cache
        if cache is not None and (cache.deleted or cache.errors or cache.blockers):
            if cache.deleted:
                term.step(
                    'info',
                    'Model cache',
                    detail=(
                        f'removed {term.count(cache.deleted, "stale item")} · '
                        f'{format_bytes(cache.bytes_removed)} addressed bytes'
                    ),
                    stream=sys.stdout,
                )
            elif cache.errors:
                term.step(
                    'warn', 'Model cache', detail=cache.errors[0], stream=sys.stdout,
                )
            elif cache.blockers:
                term.step(
                    'info',
                    'Model cache',
                    detail=cache.blockers[0],
                    stream=sys.stdout,
                )
        if flow is not None:
            if failed:
                flow.finish(
                    'failed',
                    detail=f'{failed[0].role} bundle could not be verified',
                )
                return exit_codes.FAILED
            flow.stage(
                'verify',
                'Verifying prepared bundles',
                detail=(
                    'registered manifests match'
                    if not degraded
                    else f'degraded roles skipped: {", ".join(degraded)}'
                ),
            )
            if degraded:
                flow.finish(
                    'partial',
                    detail=f'prepared with degradation ({", ".join(degraded)}) in {elapsed}',
                )
            else:
                flow.finish('complete', detail=f'models verified in {elapsed}')
        if failed:
            return exit_codes.FAILED
        return exit_codes.PARTIAL if degraded else exit_codes.OK
