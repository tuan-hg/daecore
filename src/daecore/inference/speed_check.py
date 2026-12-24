"""Time this device's GPU against its CPU on the real reranker and document embedding model.

Automatic acceleration keeps a GPU route only when it ranks searches clearly faster than the CPU,
because agents wait on search; indexing runs in the background, so the embedding model is timed for
the record only. Setup runs the timing in a separate process of the runtime that would serve the GPU
route: :func:`measure` loads one model's two sessions at a time, warms each up, then times them in
turn, and :func:`time_device` turns the result into the stored
:class:`~daecore.inference.profile.SpeedCheck`.
"""
from __future__ import annotations

import contextlib
import json
import re
import statistics
import subprocess
import time
from collections.abc import Callable
from contextlib import AbstractContextManager

from daecore.inference.profile import SpeedCheck, gpu_runtime_identity
from daecore.storage.index.model_policy import EMBED_MODEL, RERANKER_MODEL

# The GPU stays only when the CPU takes at least this much longer per passage. A closer result goes to the
# CPU, which needs no GPU runtime or driver and less memory.
MARGIN = 1.25
# Timings that spread past this fraction of their median are noise, not a measurement to act on.
_SPREAD = 0.5
# The timed runs stop here, so a device too slow to time finishes setup instead of holding it.
CAP_SECONDS = 180.0
# Building the sessions comes before the cap: shader compilation and the CPU realization's load.
_PROCESS_SECONDS = CAP_SECONDS + 300.0
_REPEATS = 3
_ROWS = 8
# About half the reranker's 1,024-token passage envelope, and a shorter document for the embedder.
_RERANK_WORDS = 500
_EMBED_WORDS = 250
_WORDS = ('memory', 'decision', 'reason', 'session', 'agent', 'search', 'index', 'record', 'evidence',
          'change', 'source', 'review', 'query', 'answer', 'design', 'release', 'device', 'driver')
_QUERY = 'which decision changed how search ranks evidence on this device'
_CPU = 'CPUExecutionProvider'


class TimingIncomplete(Exception):
    """The timed runs could not finish: the time cap, or a model the device had no memory for."""


class GpuRefused(Exception):
    """The GPU could not build or run a model, for a reason that is not temporary."""


def _text(seed: int, words: int) -> str:
    return ' '.join(_WORDS[(seed * 7 + index * 5) % len(_WORDS)] for index in range(words))


class _Budget:
    def __init__(self, cap: float, clock):
        self._clock, self._cap, self._left = clock, cap, cap

    def timed(self, run) -> float:
        started = self._clock()
        run()
        elapsed = self._clock() - started
        self._left -= elapsed
        if self._left < 0:
            raise TimingIncomplete(f'the timing did not finish within {self._cap:.0f} s')
        return elapsed


def _alternate(budget: _Budget, gpu, cpu, rows: int) -> tuple[list[float], list[float]]:
    """Seconds per row for each route: one warm-up each, then repeats in turn."""
    budget.timed(gpu)
    budget.timed(cpu)
    gpu_times, cpu_times = [], []
    for _ in range(_REPEATS):
        gpu_times.append(budget.timed(gpu) / rows)
        cpu_times.append(budget.timed(cpu) / rows)
    return gpu_times, cpu_times


def provider_refused(exc: BaseException) -> bool:
    """Whether a GPU step failed because the provider could not build or run the models on this device.

    Only that keeps the CPU until the adapter, driver or runtime changes. A typed accelerator failure other
    than the provider's own, memory, the model queue, a deadline, a file or a model still being staged leaves
    the device untimed instead, to be tried again, even when the provider's error wraps it. Runtime
    verification applies the same rule in its own script.
    """
    from daecore.inference.failures import CAPACITY, QUEUE, accelerator_failure, classify_fault
    from daecore.inference.model.assets import ModelAssetsReadOnly
    from daecore.inference.model.registry import ModelStagingInProgress
    from daecore.inference.model.stage_lock import ModelStageBusy

    cause, seen = exc, set()
    while cause is not None and id(cause) not in seen:
        if isinstance(cause, OSError | ModelAssetsReadOnly | ModelStageBusy | ModelStagingInProgress):
            return False
        seen.add(id(cause))
        cause = cause.__cause__
    fault = accelerator_failure(exc)
    if fault is not None:
        return fault.code == 'gpu_provider_failed'
    return classify_fault(exc) not in (CAPACITY, QUEUE)


def _gpu_step(step):
    """Run a GPU step, telling a provider that refused the models from a step that could not finish."""
    try:
        return step()
    except (TimingIncomplete, GpuRefused):
        raise
    except Exception as exc:  # noqa: BLE001 - every GPU failure is classified here
        if provider_refused(exc):
            raise GpuRefused(str(exc)) from exc
        raise TimingIncomplete(f'the GPU could not finish the timing ({exc})') from exc


def measure(profile_id: str, *, reranker_model: str, embedder_model: str, cap: float = CAP_SECONDS,
            clock=time.perf_counter) -> dict:
    """Time both routes in this process, on ``clock``; runs in the runtime that would serve ``profile_id``.

    A GPU that cannot run a model is timed once more with the package files this release leaves out put
    back, so a device that needs one is not recorded as refused.
    """
    from daecore.inference.model_preparation import retry_with_every_file

    result, failure = _measure(profile_id, reranker_model, embedder_model, cap, clock)
    if failure is not None and retry_with_every_file(failure):
        result, _failure = _measure(profile_id, reranker_model, embedder_model, cap, clock)
    return result


def _measure(profile_id: str, reranker_model: str, embedder_model: str, cap: float,
             clock) -> tuple[dict, BaseException | None]:
    """One timing, and what stopped the GPU's part of it, if anything did."""
    from daecore.inference.model.registry import filter_embed_providers, register_embed_model
    from daecore.inference.profile import ModelRole, get_profile
    from daecore.inference.providers import resident_intra_op_threads
    from daecore.inference.roles.embedding import create_embedder
    from daecore.inference.roles.lora_reranker import make_reranker

    gpu_profile = get_profile(profile_id)
    budget = _Budget(cap, clock)
    passages = [_text(seed, _RERANK_WORDS) for seed in range(_ROWS)]
    documents = [_text(seed, _EMBED_WORDS) for seed in range(_ROWS)]
    try:
        with contextlib.ExitStack() as sessions:
            gpu = _gpu_step(lambda: make_reranker(
                providers=list(gpu_profile.placement(ModelRole.RERANKING).provider_chain), model_id=reranker_model))
            sessions.callback(gpu.close)
            cpu = make_reranker(providers=[_CPU], model_id=reranker_model)
            sessions.callback(cpu.close)
            gpu_times, cpu_times = _alternate(
                budget, lambda: _gpu_step(lambda: list(gpu.rerank(_QUERY, passages))),
                lambda: list(cpu.rerank(_QUERY, passages)), _ROWS)
            result = {'reranker': {'gpu': gpu_times, 'cpu': cpu_times,
                                   'gpu_pace': gpu.measured_pace(), 'cpu_pace': cpu.measured_pace()}}
    except GpuRefused as refused:
        return {'refused': str(refused)}, refused.__cause__
    except TimingIncomplete as incomplete:
        return {'incomplete': str(incomplete)}, incomplete.__cause__
    # The embedding model's speed is for the record and never decides the route, but a GPU route runs it on the
    # GPU too, so a GPU that refuses it cannot serve.
    try:
        with contextlib.ExitStack() as sessions:
            path = register_embed_model(embedder_model)
            chain = filter_embed_providers(
                embedder_model, list(gpu_profile.placement(ModelRole.CORPUS_EMBEDDING).provider_chain))
            threads = resident_intra_op_threads()
            gpu = _gpu_step(lambda: create_embedder(embedder_model, providers=chain, threads=threads,
                                                    specific_model_path=path))
            sessions.callback(gpu.close)
            cpu = create_embedder(embedder_model, providers=[_CPU], threads=threads, specific_model_path=path)
            sessions.callback(cpu.close)
            gpu_times, cpu_times = _alternate(
                budget, lambda: _gpu_step(lambda: list(gpu.embed(documents))), lambda: list(cpu.embed(documents)),
                _ROWS)
            result['embedder'] = {'gpu': gpu_times, 'cpu': cpu_times}
    except GpuRefused as cause:
        return {'refused': f'the embedding model could not run: {cause}'}, cause.__cause__
    except TimingIncomplete as unfinished:
        result['embedder'] = {'unfinished': str(unfinished)}
        return result, unfinished.__cause__
    return result, None


def _median_and_spread(samples: list[float]) -> tuple[float, float]:
    median = statistics.median(samples)
    return median, ((max(samples) - min(samples)) / median if median > 0 else float('inf'))


def _summary(timings: dict | None) -> dict | None:
    if not timings or 'gpu' not in timings:
        return timings
    summary = {f'{route}_ms': round(statistics.median(timings[route]) * 1000, 1) for route in ('gpu', 'cpu')}
    summary.update({key: timings[key] for key in ('gpu_pace', 'cpu_pace') if key in timings})
    return summary


def judge(gpu: list[float], cpu: list[float], *, label: str, unstable_keeps: str) -> tuple[str, str, str]:
    """The outcome, the route it keeps, and why, from seconds per passage on each route.

    Noise matters only when it could change the answer: a GPU whose slowest run still beats the CPU's
    fastest by the margin wins, and one whose fastest run cannot beat the CPU's slowest loses, however
    much the runs vary. Only between those does a wide spread leave the device untimed.
    """
    gpu_median, gpu_spread = _median_and_spread(gpu)
    cpu_median, cpu_spread = _median_and_spread(cpu)
    settled = min(cpu) >= MARGIN * max(gpu) or max(cpu) < MARGIN * min(gpu)
    if not settled and max(gpu_spread, cpu_spread) > _SPREAD:
        return ('unstable', unstable_keeps,
                f'the GPU ({label}) and CPU timings varied too much to compare, so the current route stays')
    timings = f'{gpu_median * 1000:.0f} ms against {cpu_median * 1000:.0f} ms per passage'
    if cpu_median >= MARGIN * gpu_median:
        return 'gpu', 'gpu', f'the GPU ({label}) ranked {cpu_median / gpu_median:.1f} times faster than the CPU ({timings})'
    return 'cpu', 'cpu', f'the GPU ({label}) was not clearly faster than the CPU ({timings})'


def adapter_name(detail: str | None) -> str | None:
    """An adapter's name as people read it: NVIDIA's listing without its index and UUID."""
    if not detail:
        return None
    return re.sub(r'\s*\(UUID:[^)]*\)$', '', re.sub(r'^GPU \d+:\s*', '', detail)) or detail


def _check(profile, hardware, outcome: str, kept: str, reason: str, *, reranker=None, embedder=None) -> SpeedCheck:
    from daecore.time_utils import utc_now

    return SpeedCheck(mode=profile.mode, profile=profile.profile_id, runtime=gpu_runtime_identity(profile.mode),
                      adapter=hardware.gpu_detail, driver=hardware.gpu_driver, outcome=outcome, kept=kept,
                      reason=reason, measured_at=utc_now().isoformat(), reranker=reranker, embedder=embedder)


def refused(profile, hardware, cause: str) -> SpeedCheck:
    """The result for a GPU that cannot run on this driver: the CPU serves until the driver changes."""
    return _check(profile, hardware, 'refused', 'cpu', f'the GPU ({adapter_name(hardware.gpu_detail) or profile.label}) '
                  f'cannot run Daecore\'s models on this driver: {cause}')


def incomplete(profile, hardware, kept: str, cause: str) -> SpeedCheck:
    """An optional comparison could not run. Retain the prior route and the reason for a manual retry."""
    return _check(profile, hardware, 'unstable', kept, f'the GPU could not be timed ({cause})')


def time_device(profile, hardware, *, python: str, unstable_keeps: str) -> SpeedCheck:
    """Time ``profile``'s GPU route against the CPU in ``python``'s runtime, on this release's models.

    :func:`stage_models` comes first, outside the time limits. A device the timing cannot compare
    keeps ``unstable_keeps``, the route already serving.
    """
    from daecore.inference.failures import AcceleratorError
    from daecore.inference.probe import run_python_probe

    label = adapter_name(hardware.gpu_detail) or profile.label
    script = (
        'from daecore.inference.speed_check import measure\n'
        f'print(json.dumps(measure({profile.profile_id!r}, reranker_model={RERANKER_MODEL!r}, '
        f'embedder_model={EMBED_MODEL!r})))\n'
    )
    try:
        completed = run_python_probe(script, python=python, timeout=_PROCESS_SECONDS)
    except subprocess.TimeoutExpired:
        return _check(profile, hardware, 'unstable', unstable_keeps,
                      f'the GPU ({label}) could not be timed within {_PROCESS_SECONDS:.0f} s, so the current route stays')
    except AcceleratorError as exc:
        return _check(profile, hardware, 'unstable', unstable_keeps,
                      f'the GPU ({label}) could not be timed ({exc}), so the current route stays')
    lines = completed.stdout.strip().splitlines()
    try:
        result = json.loads(lines[-1]) if completed.returncode == 0 and lines else None
    except ValueError:
        result = None
    if not isinstance(result, dict):
        from daecore.inference.accelerator import failure_cause

        return _check(profile, hardware, 'unstable', unstable_keeps,
                      f'the GPU ({label}) timing stopped ({failure_cause(completed.stderr) or "no result"}), '
                      'so the current route stays')
    if 'refused' in result:
        return refused(profile, hardware, str(result['refused']))
    if 'incomplete' in result:
        return _check(profile, hardware, 'unstable', unstable_keeps,
                      f'{result["incomplete"]}, so the GPU ({label}) was not timed and the current route stays')
    reranker = result['reranker']
    outcome, kept, reason = judge(reranker['gpu'], reranker['cpu'], label=label, unstable_keeps=unstable_keeps)
    return _check(profile, hardware, outcome, kept, reason,
                  reranker=_summary(reranker), embedder=_summary(result.get('embedder')))


def stage_models(showing: Callable[[str], AbstractContextManager]) -> None:
    """Download and verify the models the timing loads, without loading them. ``showing`` surrounds each one's part."""
    from daecore.inference.model.registry import register_embed_model
    from daecore.inference.roles.reranker_files import stage_reranker

    with showing('embedder'):
        register_embed_model(EMBED_MODEL)
    with showing('reranker'):
        stage_reranker(RERANKER_MODEL)


__all__ = [
    'CAP_SECONDS',
    'incomplete',
    'MARGIN',
    'GpuRefused',
    'TimingIncomplete',
    'adapter_name',
    'judge',
    'measure',
    'refused',
    'stage_models',
    'time_device',
]
