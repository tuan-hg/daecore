"""ONNX execution-provider selection, backed by the execution-profile authority.

Shared by both write-side (indexer bulk embedding) and read-side (searcher
reranker init) callers. Lives in the inference package because indexer and
searcher both depend on it and importing one from the other inverts the
layering.

Every selector answers from the active release-registered execution profile
(``daecore.inference.profile``) — the persisted record install/update wrote —
never from ``onnxruntime.get_available_providers()`` or install-order
precedence. An installation without a healthy record serves the CPU floor
with the corruption visible in status, health, and Doctor. Registered models
still validate their exact serving realization separately.
"""
from __future__ import annotations

import threading

from daecore.inference.profile import ModelRole, placement

_cuda_dlls_preloaded = False
_cuda_preload_lock = threading.Lock()


def _ensure_cuda_ready(providers: list[str]) -> list[str]:
    """Register the NVIDIA pip wheels' DLL directories before CUDA session use.

    ``onnxruntime-gpu`` resolves cuBLAS/cuDNN from the ``nvidia-*`` pip
    packages only after ``onnxruntime.preload_dlls()`` adds their directories
    to the process DLL search path; without it, CUDA session creation fails
    on Windows with a missing ``cublasLt64_12.dll`` even though every wheel
    is installed. Runs once per process; CPU/DirectML wheels do not expose
    the hook and need no preload. Failures stay silent here — session
    creation surfaces the real error to its caller.
    """
    global _cuda_dlls_preloaded
    if 'CUDAExecutionProvider' not in providers or _cuda_dlls_preloaded:
        return providers
    with _cuda_preload_lock:
        if _cuda_dlls_preloaded:
            return providers
        try:
            import contextlib
            import sys

            import onnxruntime as ort

            preload = getattr(ort, 'preload_dlls', None)
            if callable(preload):
                # preload_dlls prints discovery lines; stdout may be an MCP
                # stdio channel, so route them to stderr.
                with contextlib.redirect_stdout(sys.stderr):
                    preload(directory='')
        except Exception:  # noqa: BLE001 - session creation reports the error
            return providers
        _cuda_dlls_preloaded = True
    return providers


def _role_chain(role: ModelRole) -> list[str]:
    return _ensure_cuda_ready(list(placement(role).provider_chain))


def _embedder_providers() -> list[str]:
    """Providers for bulk corpus/document embedding (indexer and deltas).

    The active profile's corpus-embedding placement: DirectML-first under the
    DirectML profile, CPU under the CPU and CUDA-hybrid profiles (the
    registered int8 embedder graph has no CUDA realization). The registered
    model's own provider exclusions still apply at construction.
    """
    return _role_chain(ModelRole.CORPUS_EMBEDDING)


def query_path_providers() -> list[str]:
    """Providers for query-time embedding (single-shot inference).

    CPU under every registered profile: the release embedding-compatibility
    contract pairs CPU query vectors with CPU/DirectML corpus vectors, and
    single-query dispatch overhead outweighs accelerator compute anyway.
    """
    return _role_chain(ModelRole.QUERY_EMBEDDING)


def rerank_providers() -> list[str]:
    """Providers for query-time cross-encoder reranking (batched inference).

    The active profile's reranking placement chain. Empty when the profile
    serves no reranking realization (the CPU profile) — callers consult
    ``placement(ModelRole.RERANKING).served`` before constructing, and the
    registered reranker never accepts a silent CPU fallback.
    """
    return _role_chain(ModelRole.RERANKING)


def bulk_classifier_providers() -> list[str]:
    """Providers for bulk-ingest facet classification.

    The active profile's bulk-classification placement. Distinct from the
    asynchronous write classifier, which stays on CPU under every profile
    because accelerator sessions are thread-affine on the write path.
    """
    return _role_chain(ModelRole.BULK_CLASSIFICATION)


def write_classifier_providers() -> list[str]:
    """Providers for asynchronous durable-memory classification.

    This route is separate from bulk ingest because the long-lived write
    classifier crosses worker threads. The release profile keeps it on CPU;
    callers ask the named role instead of borrowing another CPU-shaped route.
    """
    return _role_chain(ModelRole.WRITE_CLASSIFICATION)


def _configured_intra_op_threads() -> int | None:
    """Return the positive global ORT override, or ``None`` for auto."""
    from daecore import envconf

    try:
        override = int(envconf.get('DAECORE_ORT_INTRA_OP_THREADS') or 0)
    except (TypeError, ValueError):
        return None
    return override if override > 0 else None


def resident_intra_op_threads() -> int:
    """Intra-op thread cap for long-lived ONNX sessions.

    ``DAECORE_ORT_INTRA_OP_THREADS`` overrides; 0/unset means auto —
    ``min(4, cpu_count)``. Resident sessions serve small batches (single write
    classifies, query embeds) where four workers cover the latency need; the
    bulk paths follow the active profile (see the provider selectors above),
    where under an accelerated placement the CPU pool only executes declared
    control nodes, so the cap does not gate ingest throughput on GPU
    machines. CPU-only bulk work can raise the cap via the env var.
    """
    import os

    override = _configured_intra_op_threads()
    if override is not None:
        return override
    return max(1, min(4, os.cpu_count() or 1))


def admission_intra_op_threads() -> int:
    """Thread cap for the bounded CPU-only Stage-3 admission pass.

    Unlike daemon-resident query sessions, admission embeds a bulk file set and
    releases its dedicated model afterward. Use up to one and a half workers per
    physical core, bounded by the logical-core count and eighteen. That includes
    useful SMT capacity without entering the measured twenty-thread
    oversubscription cliff. The global ORT override remains authoritative.
    """
    import os

    override = _configured_intra_op_threads()
    if override is not None:
        return override
    logical = max(1, os.cpu_count() or 1)
    physical = None
    try:
        import psutil

        physical = psutil.cpu_count(logical=False)
    except Exception:  # noqa: BLE001 - topology probing must degrade safely
        pass
    if not physical:
        physical = max(1, (logical + 1) // 2)
    topology_target = (3 * int(physical) + 1) // 2
    return max(1, min(18, logical, topology_target))


def resident_session_options(
    *,
    log_severity_level: int | None = None,
    intra_op_threads: int | None = None,
):
    """``ort.SessionOptions`` for daemon-resident / long-lived sessions:
    capped thread pools, worker spinning DISABLED.

    Default ORT CPU sessions spawn roughly one intra-op worker per core with
    spin-waiting enabled (``session.intra_op.allow_spinning`` defaults to
    ``1``); on a long-lived daemon that native pool can keep burning CPU while
    the process is idle — observed as an idle `daecore serve` holding ~12 of
    20 logical cores until killed. Spin-waiting buys microseconds of dispatch
    latency, irrelevant at these batch sizes; politeness wins for every session
    this process keeps resident. Applies to GPU sessions too (their CPU pool
    serves fallback nodes).
    """
    import onnxruntime as ort

    if intra_op_threads is not None and intra_op_threads < 1:
        raise ValueError('intra-op thread count must be positive')
    so = ort.SessionOptions()
    so.intra_op_num_threads = (
        intra_op_threads
        if intra_op_threads is not None
        else resident_intra_op_threads()
    )
    so.inter_op_num_threads = 1
    so.add_session_config_entry('session.intra_op.allow_spinning', '0')
    so.add_session_config_entry('session.inter_op.allow_spinning', '0')
    if log_severity_level is not None:
        so.log_severity_level = log_severity_level
    return so


__all__ = [
    '_embedder_providers',
    'admission_intra_op_threads',
    'bulk_classifier_providers',
    'query_path_providers',
    'rerank_providers',
    'resident_intra_op_threads',
    'resident_session_options',
    'write_classifier_providers',
]
