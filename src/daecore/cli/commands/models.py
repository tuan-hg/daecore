"""Setup's model step: disclose the transfer, then prepare the models.

Setup and update prepare models before activation, and startup never
downloads or stages. The step starts by disclosing exactly what it would
transfer. A failed step is retried with `daecore setup`; on an installed
system `daecore update --models` runs this step to repair the models.
"""
from __future__ import annotations

import sys
import time
from contextlib import contextmanager, nullcontext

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
    stands (no supported reranker accelerator, so fusion-only search); 1 when
    a required component failed. A failed embedder stops the run. Probing runs on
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
    from daecore.artifact_cleanup import prepare_model_capacity
    from daecore.config import load_config
    from daecore.inference.memory_budget import pin_gpu_reserve_mb
    from daecore.inference.model_preparation import preparation_plan
    from daecore.inference.model_progress import report_capacity_preparation

    config = config_override if config_override is not None else load_config()
    pin_gpu_reserve_mb(config.resources.gpu_reserve_mb)
    if not _names_release_models(config):
        return exit_codes.FAILED
    # The plan and the run resolve bundles through the same status and registry authority, so what is shown is what is
    # staged. A provable shortfall refuses here, before any download starts.
    plan = preparation_plan(config)
    if plan.transfers:
        _disclose(plan)
    capacity = prepare_model_capacity(config, initial=plan)
    if not report_capacity_preparation(capacity, rerun='the command again', stream=sys.stdout, error_stream=sys.stderr):
        return exit_codes.FAILED
    with nullcontext() if connected else _opened(config, capacity.after.transfers) as flow:
        started = time.perf_counter()
        result = _prepare(config, rerun=rerun, memory_wait=memory_wait, on_failure=on_failure)
        elapsed = term.fmt_secs(time.perf_counter() - started)
        _report_cache(result.cache)
        return _close(flow, result, elapsed)


def _names_release_models(config) -> bool:
    """The same release-identity check that loading and preparing the models enforce, for hand-built Config objects
    outside the authority loader."""
    from daecore import term
    from daecore.storage.index import model_policy

    try:
        model_policy.check_model_allowed(config.embedder_model, model_policy.ALLOWED_EMBEDDER_MODELS, 'embedder')
        model_policy.check_model_allowed(config.reranker_model, model_policy.ALLOWED_RERANKER_MODELS, 'reranker')
    except ValueError as exc:
        term.step('fail', 'Model identity mismatch', detail=str(exc), stream=sys.stdout)
        term.fix_hint('daecore status', stream=sys.stdout)
        return False
    return True


def _disclose(plan) -> None:
    """Every missing bundle, the expected bytes and the disk they need. A size nobody knows is reported as unknown."""
    from daecore import term

    for transfer in plan.transfers:
        size = (f'{format_bytes(transfer.download_bytes)} to download' if transfer.download_bytes is not None
                else 'download size unknown')
        parts = term.count(len(transfer.artifacts), 'artifact') if transfer.artifacts else 'state unknown'
        term.step('info', f'{transfer.role.capitalize()} model', detail=f'{transfer.identity} — {parts} · {size}',
                  stream=sys.stdout)
    free = plan.free_disk_bytes
    room = f'{format_bytes(free)} free on the model volume' if free is not None else 'free disk space unknown'
    term.step('info', 'Transfer total', detail=f'{_total(plan)} · {room}', stream=sys.stdout)


def _total(plan) -> str:
    """The bytes of every known transfer. An unknown one is flagged and never erases those that are known."""
    if plan.has_unknown_sizes and not plan.known_download_bytes:
        return 'total download size unknown'
    remainder = ' plus an unknown remainder' if plan.has_unknown_sizes else ''
    return f'{format_bytes(plan.known_download_bytes)} to download{remainder}'


@contextmanager
def _opened(config, transfers):
    from daecore import term

    title = f'Preparing {term.count(len(transfers), "local model")}' if transfers else 'Checking the local models'
    with term.lifecycle(title, stream=sys.stdout) as flow:
        flow.stage('resolved', 'Resolving model bundles', detail=f'{config.embedder_model} · {config.reranker_model}')
        flow.stage('preflight', 'Verifying registered artifacts',
                   detail=('downloading only missing or unverified bytes' if transfers
                           else 'all bundles verified; probing only'))
        yield flow


def _prepare(config, *, rerun: str, memory_wait, on_failure):
    from daecore import term
    from daecore.daemon.runtime import lease_runtime_targets
    from daecore.inference.model.cache import collect_model_cache
    from daecore.inference.model_preparation import PREPARE_FAILED, PREPARE_READY, prepare_models
    from daecore.inference.model_progress import model_preparation_observer
    from daecore.retrieval.searcher import require_relevance_mapping

    result = prepare_models(
        config, observe=model_preparation_observer(config, rerun=rerun, fixes=on_failure is None),
        collect=lambda: collect_model_cache(runtime_targets=lease_runtime_targets),
        require_mapping=lambda reranker: require_relevance_mapping(reranker, config.embedder_model),
        memory_wait=memory_wait,
    )
    if on_failure is not None:
        for outcome in result.roles:
            if outcome.state == PREPARE_FAILED:
                on_failure(outcome)
    elif result.state != PREPARE_READY and not any(outcome.remedy for outcome in result.roles):
        # A refused folder already closed its row with the fix that names the rerun.
        term.fix_hint(rerun, stream=sys.stdout)
    return result


def _report_cache(cache) -> None:
    from daecore import term

    if cache is None:
        return
    if cache.deleted:
        removed = f'removed {term.count(cache.deleted, "stale item")} · {format_bytes(cache.bytes_removed)} addressed bytes'
        term.step('info', 'Model cache', detail=removed, stream=sys.stdout)
    elif cache.errors:
        term.step('warn', 'Model cache', detail=cache.errors[0], stream=sys.stdout)
    elif cache.blockers:
        term.step('info', 'Model cache', detail=cache.blockers[0], stream=sys.stdout)


def _close(flow, result, elapsed: str) -> int:
    from daecore.inference.model_preparation import PREPARE_DEGRADED, PREPARE_FAILED

    failed, degraded = ([outcome.role for outcome in result.roles if outcome.state == state]
                        for state in (PREPARE_FAILED, PREPARE_DEGRADED))
    if flow is not None:
        _show_result(flow, failed, ', '.join(degraded), elapsed)
    if failed:
        return exit_codes.FAILED
    return exit_codes.PARTIAL if degraded else exit_codes.OK


def _show_result(flow, failed: list[str], degraded: str, elapsed: str) -> None:
    if failed:
        flow.finish('failed', detail=f'{failed[0]} bundle could not be verified')
        return
    flow.stage('verify', 'Verifying prepared bundles',
               detail=f'degraded roles skipped: {degraded}' if degraded else 'registered manifests match')
    if degraded:
        flow.finish('partial', detail=f'prepared with degradation ({degraded}) in {elapsed}')
    else:
        flow.finish('complete', detail=f'models verified in {elapsed}')
