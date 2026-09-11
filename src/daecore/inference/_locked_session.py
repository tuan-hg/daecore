"""Bound accelerator work to one native batch at a time.

CUDA sessions return unused arena regions after each batch. Running another
model during that release can stall every stream; this shared gate keeps the
three models within the same device budget. CPU calls remain concurrent.
DirectML retains its worker boundary and uses the same per-batch gate.
"""
from __future__ import annotations

import threading
import time
from contextlib import nullcontext
from typing import Any

_ACCELERATOR_RUN_LOCK = threading.Lock()


def device_serialization(providers):
    """Share the serving gate with short native placement proofs."""
    if any(str(provider) != 'CPUExecutionProvider' for provider in providers):
        return _ACCELERATOR_RUN_LOCK
    return nullcontext()


class LockedSession:
    """One accelerator batch and its working-memory lifetime.

    The gate ends with the native call, not tokenization or a full request.
    Other session attributes delegate unchanged.
    """

    def __init__(self, session: Any) -> None:
        # object.__setattr__ so __getattr__ can never recurse on these internals
        # (e.g. if a caller copies/pickles a partially constructed wrapper).
        object.__setattr__(self, '_session', session)
        try:
            providers = set(session.get_providers())
        except Exception:  # an unknown provider remains serialized
            providers = set()
        # One native accelerator batch; CPU callers can overlap.
        object.__setattr__(
            self, '_run_lock',
            _ACCELERATOR_RUN_LOCK if providers != {'CPUExecutionProvider'} else None,
        )

        self._timing = threading.local()
        self._run_options = None
        if 'CUDAExecutionProvider' in providers:
            import onnxruntime as ort

            self._run_options = ort.RunOptions()
            self._run_options.add_run_config_entry('memory.enable_memory_arena_shrinkage', 'gpu:0')

    @property
    def last_run_seconds(self) -> float | None:
        """Native work only, excluding time queued behind another model."""
        return getattr(self._timing, 'seconds', None)

    def run(self, *args, **kwargs):
        if self._run_options is not None and len(args) < 3 and kwargs.get('run_options') is None:
            kwargs['run_options'] = self._run_options
        with self._run_lock if self._run_lock is not None else nullcontext():
            started = time.perf_counter()
            try:
                return self._session.run(*args, **kwargs)
            finally:
                self._timing.seconds = time.perf_counter() - started

    def __getattr__(self, name: str):
        # Reached only for attributes not resolved normally. Guard internal
        # names so a wrapper missing _session raises AttributeError rather than
        # recursing through __getattr__ forever.
        if name.startswith('_'):
            raise AttributeError(name)
        return getattr(self._session, name)
