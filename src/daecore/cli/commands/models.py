"""The model step of setup and of `daecore update --models`: say what it needs, then prepare the models."""
from __future__ import annotations

import sys
from contextlib import contextmanager, nullcontext

from daecore import exit_codes
from daecore.term import format_bytes


def cmd_models_prepare(args, *, config_override=None, connected: bool = False,
                       rerun: str = 'daecore setup', memory_wait=None, on_failure=None) -> int:
    """Prepare both models and report how each ended: 0 when both are ready, 4 when search works without the reranker,
    1 when a model it needs failed.

    Every run tests the models, even when their files verify, because only a test shows that they still load after a
    runtime change. ``on_failure`` receives each failed model's outcome for a caller that closes with the fix itself,
    so the rows here then carry none.
    """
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
    _disclose(plan)
    capacity = prepare_model_capacity(config, initial=plan)
    if not report_capacity_preparation(capacity, rerun='the command again', stream=sys.stdout, error_stream=sys.stderr):
        return exit_codes.FAILED
    with nullcontext() if connected else _opened(capacity.after.transfers) as flow:
        result = _prepare(config, rerun=rerun, memory_wait=memory_wait, on_failure=on_failure)
        _report_cache(result.cache)
        return _close(flow, result)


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
    """What each missing model will download. A size nobody knows is reported as unknown."""
    from daecore import term
    from daecore.inference.model_progress import model_name

    for transfer in plan.transfers:
        size = (f'{format_bytes(transfer.download_bytes)} to download' if transfer.download_bytes is not None
                else 'download size unknown')
        term.step('info', model_name(transfer.role), detail=f'{size} · {transfer.identity}', stream=sys.stdout)


@contextmanager
def _opened(transfers):
    from daecore import term

    title = f'Preparing {term.count(len(transfers), "local model")}' if transfers else 'Checking the local models'
    with term.lifecycle(title, stream=sys.stdout) as flow:
        flow.stage('preflight', 'Checking the model files')
        yield flow


def _prepare(config, *, rerun: str, memory_wait, on_failure):
    from daecore import term
    from daecore.daemon.runtime import lease_runtime_targets
    from daecore.inference.model.cache import collect_model_cache
    from daecore.inference.model_preparation import PREPARE_FAILED, PREPARE_READY, prepare_models
    from daecore.inference.model_progress import model_preparation_observer
    from daecore.retrieval.searcher import require_relevance_mapping

    result = prepare_models(
        config, observe=model_preparation_observer(rerun=rerun, fixes=on_failure is None),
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
        removed = f'removed {term.count(cache.deleted, "old file")} · {format_bytes(cache.bytes_removed)}'
        term.step('info', 'Model cache', detail=removed, stream=sys.stdout)
    elif cache.errors:
        term.step('warn', 'Model cache', detail=cache.errors[0], stream=sys.stdout)
    elif cache.blockers:
        term.step('info', 'Model cache', detail=cache.blockers[0], stream=sys.stdout)


def _close(flow, result) -> int:
    from daecore.inference.model_preparation import PREPARE_DEGRADED, PREPARE_FAILED

    # The rows above already say which model it was, and why.
    status, title, code = {
        PREPARE_FAILED: ('failed', 'Models not ready', exit_codes.FAILED),
        PREPARE_DEGRADED: ('partial', 'Models ready, with a warning', exit_codes.PARTIAL),
    }.get(result.state, ('complete', 'Models ready', exit_codes.OK))
    if flow is not None:
        flow.finish(status, title=title)
    return code
