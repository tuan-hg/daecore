"""Serialize startup memory reclamation with model work and worker replacement."""
from __future__ import annotations

from collections.abc import Callable

from daecore.inference.execution import MODEL_SCHEDULER
from daecore.inference.hardware import CUDA_PROVIDER


def trim_idle_worker(generation: int, trim: Callable[[int], bool]) -> bool:
    """Borrow only the existing Windows handle while its generation is pinned."""
    from daecore.inference.sessions.model_worker import _GPU_WORKER as worker

    # Dispatch excludes queued or running batches. The transport lock pins this child through the call.
    with MODEL_SCHEDULER.dispatch(provider=CUDA_PROVIDER, operation='startup trim', background_timeout=0):
        if not worker._lock.acquire(blocking=False):
            return False
        try:
            if worker._closing or not worker._released.is_set() or not worker.generation_is_live(generation):
                return False
            return trim(worker._process.sentinel)
        finally:
            worker._lock.release()
