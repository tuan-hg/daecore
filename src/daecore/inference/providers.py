"""ONNX execution-provider selection.

Shared by both write-side (indexer warm-rebuild) and read-side (searcher
reranker init). Lives in the inference package because indexer and searcher
both depend on it and importing one from the other inverts the layering.

``_embedder_providers`` is GPU-first (bulk inference dominates).
``query_path_providers`` is always CPU (single-query dispatch overhead
outweighs GPU compute). Embedding and reranking share the same
CUDA-before-DirectML auto-selection; registered models validate their exact
serving realization separately.
"""
from __future__ import annotations

import threading

from daecore import envconf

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


def _detect_best_providers() -> list[str]:
    """Auto-detect the best available ONNX Runtime execution provider.

    Preference order: CUDA > DML > CPU. The CUDA runtime is only ever
    present deliberately (the accelerator switch installs it), so its
    presence outranks DirectML; DML remains the broad Windows option because
    it works on any DX12 GPU (NVIDIA, AMD, Intel) with no driver-version
    coupling. CUDA-first also prevents a second installed ONNX distribution
    from shadowing an explicit CUDA selection.

    Trusts ``ort.get_available_providers()`` — if the runtime advertises
    a provider, the corresponding wheel was installed deliberately and
    the hardware is presumed functional. Failures at session-create
    time fall back to CPU silently in fastembed, so the worst-case is
    "no faster than the explicit-CPU default."
    """
    try:
        import onnxruntime as ort
        available = set(ort.get_available_providers())
    except ImportError:
        return ['CPUExecutionProvider']
    if 'CUDAExecutionProvider' in available:
        return _ensure_cuda_ready(['CUDAExecutionProvider', 'CPUExecutionProvider'])
    if 'DmlExecutionProvider' in available:
        return ['DmlExecutionProvider', 'CPUExecutionProvider']
    return ['CPUExecutionProvider']


def _embedder_providers() -> list[str]:
    """ONNX execution providers for the indexer (bulk) path.

    **Default is GPU** — when ``DAECORE_USE_GPU`` is unset, picks the best
    available provider (CUDA > DML > CPU) via ``_detect_best_providers()``.
    Indexer uses GPU because it embeds 1000+ chunks at once; bulk
    inference is where GPU dominates. Query path stays on CPU.

    ``DAECORE_USE_GPU`` accepted values (case-insensitive):
      *unset* / ``gpu`` / ``auto`` / ``1`` / ``on`` / ``true`` → auto-detect best GPU,
                                                                 fall back to CPU
      ``dml``  / ``directml``                            → force DirectML
      ``cuda``                                           → force CUDA
      ``cpu``  / ``0`` / ``off`` / ``false`` / ``no``    → force CPU

    Override at the user level via ``.mcp.json`` env block or shell. The
    auto-detect path is silent on success (no log spam); failures at
    session-create time fall back to CPU inside fastembed.
    """
    mode = envconf.get('DAECORE_USE_GPU').lower()
    if mode in ('cpu', '0', 'off', 'false', 'no'):
        return ['CPUExecutionProvider']
    if mode in ('dml', 'directml'):
        return ['DmlExecutionProvider', 'CPUExecutionProvider']
    if mode == 'cuda':
        return _ensure_cuda_ready(['CUDAExecutionProvider', 'CPUExecutionProvider'])
    return _detect_best_providers()


def query_path_providers() -> list[str]:
    """Providers for query-time embedding (single-shot inference).

    Always CPU. DML/CUDA add ~50ms per-call dispatch overhead that
    outweighs their compute speedup at single-query batch size.
    """
    return ['CPUExecutionProvider']


def rerank_providers() -> list[str]:
    """Providers for query-time cross-encoder reranking (batched inference).

    Distinct from ``query_path_providers()``: the embedder runs one query,
    while the reranker cross-encodes as many as 50 long query/passage pairs.

    Provider selection is identical to the bulk embedder path; the registered
    reranker then validates the exact realized provider and never accepts a
    silent CPU fallback.
    """
    return _embedder_providers()


def _configured_intra_op_threads() -> int | None:
    """Return the positive global ORT override, or ``None`` for auto."""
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
    bulk paths run GPU-first (see the provider selectors above), where the CPU
    pool only executes fallback nodes, so the cap does not gate ingest
    throughput on GPU machines. CPU-only bulk work can raise the cap via the
    env var.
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
    '_detect_best_providers',
    '_embedder_providers',
    'admission_intra_op_threads',
    'query_path_providers',
    'rerank_providers',
    'resident_intra_op_threads',
    'resident_session_options',
]
