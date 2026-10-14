"""The hidden exact `models prepare` recovery command.

Installation and update prepare models before activation, and startup
never downloads or stages; this route exists for guided recovery when
Doctor or a readiness refusal proves bundles are missing or corrupt.
Explicit invocation is consent — the command disclosed what it is, and
the run starts by disclosing exactly what it would transfer.
"""
from __future__ import annotations

import sys
import time
from contextlib import nullcontext

from daecore import exit_codes
from daecore.term import format_bytes


def cmd_models_prepare(args, *, config_override=None, connected: bool = False) -> int:
    """Download, verify, and probe the configured models; report honestly.

    A rendering shell over the ONE shared orchestration
    (`inference.model_preparation.prepare_models`) — install calls this command,
    update runs it through the new runtime, and Doctor names this exact command
    when diagnosis proves it is needed. All mutation owners produce the same
    on-disk state for the same fault. Exit codes: 0 when every configured role was delivered,
    byte-verified, and functionally probed; 4 when a documented degradation
    stands (no supported reranker accelerator, or the classifier could not
    stage — fusion-only search / deterministic stamping); 1 when a required
    component failed. A failed embedder stops the run; a hard reranker
    failure still prepares the classifier before exiting 1. Probing runs on
    EVERY invocation, even when the bytes already
    verify: byte identity cannot prove a session still constructs after a
    runtime change, and update runs this through the new runtime for exactly
    that proof. The daemon owns in-memory loading in
    the background — a successful run means verified, servable bytes on
    disk, never a warm daemon.
    """
    from daecore import term
    from daecore.config import load_config
    from daecore.inference.model_preparation import (
        PREPARE_DEGRADED,
        PREPARE_FAILED,
        prepare_models,
    )
    from daecore.inference.model_progress import model_preparation_observer
    from daecore.storage.index import model_policy

    config = config_override if config_override is not None else load_config()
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
    # byte moves; an unknown size is reported as unknown, never invented.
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
    if plan.disk_sufficient is False:
        # A full disk can keep the daemon, and with it the daily cleanup, from
        # starting at all, so that same cleanup runs here before any refusal.
        from daecore.artifact_cleanup import reclaim_space
        from daecore.paths import home

        cleanup = reclaim_space(home(), index_path=config.index_path)
        term.step(
            'info',
            'Cleanup',
            detail=(
                f"removed {format_bytes(cleanup['bytes_reclaimed'])} of unused Daecore files"
                if cleanup['bytes_reclaimed'] else 'no unused Daecore files to remove'
            ),
            stream=sys.stdout,
        )
        if cleanup['errors']:
            term.step('warn', 'Cleanup incomplete', detail=cleanup['errors'][0], stream=sys.stderr)
        plan = preparation_plan(config)
    if plan.disk_sufficient is False:
        term.step(
            'fail',
            'Not enough disk space for model preparation',
            detail=(
                f'requires at least {format_bytes(plan.known_required_disk_bytes)} '
                f'but only {format_bytes(plan.free_disk_bytes)} is free; nothing '
                'was downloaded'
            ),
            stream=sys.stderr,
        )
        term.fix_hint(
            f'free {format_bytes(plan.known_required_disk_bytes - plan.free_disk_bytes)} '
            'on the model volume, then run the command again',
            stream=sys.stderr,
        )
        return exit_codes.FAILED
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
                detail=f'{embedder} · {reranker} · classifier',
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
        result = prepare_models(
            config, observe=model_preparation_observer(config, rerun='daecore models prepare'),
        )
        failed = [o for o in result.roles if o.state == PREPARE_FAILED]
        degraded = [o.role for o in result.roles if o.state == PREPARE_DEGRADED]
        # A refused folder already closed its row with the fix that names this command.
        if (failed or degraded) and not any(o.remedy for o in result.roles):
            term.fix_hint('daecore models prepare', stream=sys.stdout)
        elapsed = term._fmt_secs(time.perf_counter() - t0)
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
