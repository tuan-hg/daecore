"""Bound accelerator work to one native batch at a time.

CUDA sessions return unused arena regions after each batch. Running another
model during that release can stall every stream; this shared gate keeps the
three models within the same device budget. CPU calls remain concurrent.
CUDA and Vulkan serving sessions share an isolated worker and this batch gate.
"""
from __future__ import annotations

import threading
import time
from contextlib import nullcontext
from typing import Any

from daecore.inference.execution import ACCELERATOR_GATE


def device_serialization(providers):
    """Share the serving gate with short native placement proofs."""
    if any(str(provider) != 'CPUExecutionProvider' for provider in providers):
        return ACCELERATOR_GATE.hold(operation='provider proof')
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
        except Exception:  # noqa: BLE001 untriaged - an unknown provider remains serialized
            providers = set()
        # One native accelerator batch; CPU callers can overlap.
        self._remote = getattr(session, 'isolated_accelerator', False) is True
        self._serialized = providers != {'CPUExecutionProvider'} and not self._remote

        self._timing = threading.local()
        self._run_options = None
        if 'CUDAExecutionProvider' in providers and not self._remote:
            import onnxruntime as ort

            self._run_options = ort.RunOptions()
            self._run_options.add_run_config_entry('memory.enable_memory_arena_shrinkage', 'gpu:0')

    @property
    def last_run_seconds(self) -> float | None:
        """Native work only, excluding time queued behind another model."""
        if self._remote:
            return self._session.last_run_seconds
        return getattr(self._timing, 'seconds', None)

    def run(self, *args, **kwargs):
        if self._run_options is not None and len(args) < 3 and kwargs.get('run_options') is None:
            kwargs['run_options'] = self._run_options
        with ACCELERATOR_GATE.hold() if self._serialized else nullcontext():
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
