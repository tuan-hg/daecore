"""Serialize onnxruntime ``InferenceSession.run()`` for execution providers that
are not safe under concurrent calls on the same device.

The DirectML execution provider is NOT thread-safe for concurrent ``Run()`` —
and the hazard is DEVICE-level, not session-level. Two DML ``Run()`` calls that
overlap corrupt the native heap (Windows access violation / 0xc0000374) even
when they are on DIFFERENT ``InferenceSession`` objects, because the DML EP
shares device/allocator state across sessions in one process. daecore runs the
embedder, the classifier, AND the reranker on DML from several
threads at once (the WAL drainer embeds + classifies, recall worker threads
rerank, a background rebuild bulk-embeds), so any two of those overlapping on
the GPU is a crash.

Therefore all non-concurrency-safe (DirectML / unknown-EP) sessions share ONE
process-wide lock — ``_NONCONCURRENT_RUN_LOCK`` — so no two DML ``Run()`` calls
ever overlap, regardless of which session each is on. A per-session lock is
insufficient (it would let two different DML sessions run concurrently and
crash). On a single GPU this costs almost no throughput: DML already serializes
each session to one D3D12 command queue, and cross-session interleaving is not
true parallelism on one device.

The CPU and CUDA execution providers ARE documented safe for concurrent
``Run()``, so sessions bound to those run lock-free to preserve real parallelism
(the interactive query embedder is CPU and is hit by every concurrent recall).
Any provider NOT in the known-safe set is serialized conservatively, so a future
EP with unknown thread-safety defaults to safe rather than to a latent crash.
"""
from __future__ import annotations

import threading
from typing import Any

# Execution providers documented thread-safe for concurrent Run() on a single
# session. Everything else (DirectML today; any unknown future EP) is serialized.
_CONCURRENT_SAFE_PROVIDERS = frozenset({
    'CPUExecutionProvider',
    'CUDAExecutionProvider',
})

# ONE process-wide lock shared by every non-concurrency-safe (DML/unknown)
# session. DirectML's thread-unsafety is device-wide, so serialization must be
# cross-session, not per-session.
_NONCONCURRENT_RUN_LOCK = threading.Lock()


def device_serialization(providers):
    """The shared device lock when any of ``providers`` is not concurrent-safe;
    a no-op context otherwise.

    For engines whose ONNX sessions cannot be wrapped in
    :class:`LockedSession` (fastembed owns its own ``InferenceSession``):
    callers hold this around each bounded inference batch, releasing it
    between batches so interactive work on the same device interleaves
    instead of waiting out a whole bulk update.
    """
    import contextlib

    if any(str(p) not in _CONCURRENT_SAFE_PROVIDERS for p in providers):
        return _NONCONCURRENT_RUN_LOCK
    return contextlib.nullcontext()


def _needs_run_lock(session: Any) -> bool:
    try:
        providers = set(session.get_providers())
    except Exception:  # noqa: BLE001 — unknown session shape -> serialize defensively
        return True
    return not providers.issubset(_CONCURRENT_SAFE_PROVIDERS)


class LockedSession:
    """Wrap an onnxruntime ``InferenceSession``, serializing ``.run()`` against
    the shared device lock when the bound execution provider is not
    concurrency-safe. Every other attribute (``get_inputs``, ``get_providers``,
    …) delegates to the wrapped session unchanged, so the wrapper is a drop-in
    replacement at the construction site.
    """

    def __init__(self, session: Any) -> None:
        # object.__setattr__ so __getattr__ can never recurse on these internals
        # (e.g. if a caller copies/pickles a partially constructed wrapper).
        object.__setattr__(self, '_session', session)
        # Shared device lock for DML/unknown EPs; None for concurrency-safe EPs.
        object.__setattr__(
            self, '_run_lock',
            _NONCONCURRENT_RUN_LOCK if _needs_run_lock(session) else None,
        )

    def run(self, *args, **kwargs):
        lock = self._run_lock
        if lock is None:
            return self._session.run(*args, **kwargs)
        with lock:
            return self._session.run(*args, **kwargs)

    def __getattr__(self, name: str):
        # Reached only for attributes not resolved normally. Guard internal
        # names so a wrapper missing _session raises AttributeError rather than
        # recursing through __getattr__ forever.
        if name.startswith('_'):
            raise AttributeError(name)
        return getattr(self._session, name)
