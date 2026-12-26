"""Bound all model work to one user-wide native batch at a time.

CUDA sessions return unused arena regions at the final batch, after every
batch of background work, or sooner under memory pressure, so an agent's
request finds the memory index work used. Running another model during that release can stall every
stream; the scheduler keeps the models within the same device budget. CPU calls share this boundary.
Serving sessions adopt their dispatch ticket in the worker that runs them.
"""
from __future__ import annotations

import threading
import time
from contextlib import nullcontext
from typing import Any

from daecore.inference import onnx_runtime
from daecore.inference.execution import (
    MODEL_SCHEDULER,
    final_inference_batch,
    inference_wait,
    request_budget,
)
from daecore.inference.failures import AcceleratorError, is_capacity_refusal


def device_serialization(providers):
    """Share the user-wide scheduler with short native placement proofs."""
    return MODEL_SCHEDULER.hold(provider=next(iter(providers), 'unknown'), operation='provider proof')


class LockedSession:
    """One model batch and its working-memory lifetime.

    The lease ends with the native call, not tokenization or a full request.
    Other session attributes delegate unchanged.
    """

    def __new__(cls, session=None, **kwargs):
        return session if isinstance(session, cls) else super().__new__(cls)

    def __init__(self, session: Any, *, memory=None, plan=None) -> None:
        if session is self:
            return
        # object.__setattr__ so __getattr__ can never recurse on these internals
        # (e.g. if a caller copies/pickles a partially constructed wrapper).
        object.__setattr__(self, '_session', session)
        self._memory = memory
        self._plan = plan
        self._retry_pressure = False
        try:
            providers = list(session.get_providers())
        except Exception:  # noqa: BLE001 - an unknown provider remains serialized
            providers = []
        self._provider = providers[0] if providers else 'unknown'
        # Remote proxies dispatch tickets; the worker owns their native lease.
        self._remote = getattr(session, 'worker_served', False) is True

        self._timing = threading.local()
        self._run_options = None
        if 'CUDAExecutionProvider' in providers and not self._remote:
            self._run_options = onnx_runtime.load().RunOptions()
            self._run_options.add_run_config_entry('memory.enable_memory_arena_shrinkage', 'gpu:0')

    @property
    def last_run_seconds(self) -> float | None:
        """Native work only, excluding time queued behind another model."""
        if self._remote:
            return self._session.last_run_seconds
        return getattr(self._timing, 'seconds', None)

    def run(self, *args, **kwargs):
        with MODEL_SCHEDULER.hold(provider=self._provider) if not self._remote else nullcontext():
            feeds = args[1] if len(args) > 1 else kwargs.get('input_feed', {})
            try:
                with self._memory.batch(self._plan, feeds) if self._memory is not None else nullcontext():
                    # A smaller retry fitting does not undo the pressure that
                    # caused it. Release unused memory on that real batch, and
                    # after every batch outside an agent's request: searches
                    # come first, so index work keeps no idle arena.
                    shrink = (self._retry_pressure or final_inference_batch() or request_budget() is None
                              or self._memory is None or self._memory.pressure)
                    if shrink and self._run_options is not None and len(args) < 3 and kwargs.get('run_options') is None:
                        kwargs['run_options'] = self._run_options
                    started = time.perf_counter()
                    try:
                        result = self._session.run(*args, **kwargs)
                    finally:
                        self._timing.seconds = time.perf_counter() - started
            except Exception as exc:
                self._retry_pressure = (self._retry_pressure or is_capacity_refusal(exc)
                                        or self._memory is not None and self._memory.pressure)
                raise
            else:
                self._retry_pressure = False
            return result

    def device_memory(self):
        # A reading only sizes the next batch: it takes a free turn or none, and
        # without one the batch is planned conservatively instead of delayed.
        with inference_wait('never'):
            try:
                if self._memory is not None:
                    return self._memory.capacity()
                if self._remote:
                    return self._session.device_memory()
                from daecore.inference.memory_budget import MEMORY_BUDGET

                return MEMORY_BUDGET.observe(self._provider)
            except AcceleratorError:
                return None  # like the remote reading, it never owns model recovery

    @property
    def execution_identity(self):
        if self._remote:
            return self._session.execution_identity
        if self._session is None:
            return None
        return self._memory.identity if self._memory is not None else id(self._session)

    def close(self):
        if self._memory is None:
            close = getattr(self._session, 'close', None)
            if callable(close):
                close()
            return
        with MODEL_SCHEDULER.hold(provider=self._provider, operation='session release', background_timeout=None):
            previous, self._session = self._session, None
            del previous
            memory, self._memory = self._memory, None
            memory.released()

    def __del__(self):
        memory = getattr(self, '_memory', None)
        if memory is not None:
            session, self._session, self._memory = self._session, None, None
            retained = [session]
            def release():
                retained.clear()
                memory.released()
            MODEL_SCHEDULER.defer_cleanup(release)

    def __getattr__(self, name: str):
        # Reached only for attributes not resolved normally. Guard internal
        # names so a wrapper missing _session raises AttributeError rather than
        # recursing through __getattr__ forever.
        if name.startswith('_'):
            raise AttributeError(name)
        return getattr(self._session, name)
