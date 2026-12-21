"""Serialize startup memory reclamation with model work and worker replacement."""
from __future__ import annotations

from collections.abc import Callable

from daecore.inference.execution import MODEL_SCHEDULER


def trim_idle_worker(
    provider: str, generation: int, trim: Callable[[int], bool], *, cpu_generation: int | None,
) -> bool:
    """Borrow only the existing Windows handle while its generation is pinned."""
    from daecore.inference.sessions.model_worker import _CPU_WORKER
    from daecore.inference.sessions.model_worker import _GPU_WORKER as worker

    # Dispatch excludes queued or running batches. The transport lock pins this child through the call.
    with MODEL_SCHEDULER.dispatch(provider=provider, operation='startup trim', background_timeout=0):
        if cpu_generation is not None and not _CPU_WORKER.generation_is_live(cpu_generation):
            return False
        if not worker._lock.acquire(blocking=False):
            return False
        try:
            if worker._closing or not worker._released.is_set() or not worker.generation_is_live(generation):
                return False
            return trim(worker._process.sentinel)
        finally:
            worker._lock.release()
