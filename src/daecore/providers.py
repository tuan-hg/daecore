"""ONNX execution-provider selection.

Shared by both write-side (indexer warm-rebuild) and read-side (searcher
reranker init). Lives at package root because indexer and searcher both
depend on it and importing one from the other inverts the layering.

``_embedder_providers`` is GPU-first (bulk inference dominates).
``query_path_providers`` is always CPU (single-query dispatch overhead
outweighs GPU compute). ``rerank_providers`` is GPU-first again because
the reranker batches 20+ long passages where compute dominates.
``_detect_best_providers`` is the shared auto-detect path.
"""
from __future__ import annotations

import os
from daecore import envconf


def _detect_best_providers() -> list[str]:
    """Auto-detect the best available ONNX Runtime execution provider.

    Preference order: DML > CUDA > CPU. DML wins on Windows because it
    works on any DX12 GPU (NVIDIA, AMD, Intel) and ships a single wheel
    with no driver-version coupling. CUDA only matters on Linux/NVIDIA
    where DML is unavailable.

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
    if 'DmlExecutionProvider' in available:
        return ['DmlExecutionProvider', 'CPUExecutionProvider']
    if 'CUDAExecutionProvider' in available:
        return ['CUDAExecutionProvider', 'CPUExecutionProvider']
    return ['CPUExecutionProvider']


def _embedder_providers() -> list[str]:
    """ONNX execution providers for the indexer (bulk) path.

    **Default is GPU** — when ``DAECORE_USE_GPU`` is unset, picks the best
    available provider (DML > CUDA > CPU) via ``_detect_best_providers()``.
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
        return ['CUDAExecutionProvider', 'CPUExecutionProvider']
    return _detect_best_providers()


def query_path_providers() -> list[str]:
    """Providers for query-time embedding (single-shot inference).

    Always CPU. DML/CUDA add ~50ms per-call dispatch overhead that
    outweighs their compute speedup at single-query batch size.
    """
    return ['CPUExecutionProvider']


def rerank_providers() -> list[str]:
    """Providers for query-time cross-encoder reranking (batched inference).

    Distinct from ``query_path_providers()``: the embedder runs single-query
    where dispatch overhead dominates compute, but the reranker batches
    20+ candidates of long real-corpus passages (~600+ tokens each padded
    to max_length=512). At that scale ONNX session.run takes ~1200ms p50
    on CPU (measured on n=270 expanded eval), so DML compute speedup
    easily dominates the ~50ms per-call dispatch overhead.

    Auto-detects DML > CUDA > CPU. Honors ``DAECORE_USE_GPU`` for explicit
    overrides (same env-var semantics as ``_embedder_providers()``).
    Failures at session-create time fall back to CPU inside the runtime.
    """
    mode = envconf.get('DAECORE_USE_GPU').lower()
    if mode in ('cpu', '0', 'off', 'false', 'no'):
        return ['CPUExecutionProvider']
    if mode in ('dml', 'directml'):
        return ['DmlExecutionProvider', 'CPUExecutionProvider']
    if mode == 'cuda':
        return ['CUDAExecutionProvider', 'CPUExecutionProvider']
    return _detect_best_providers()


__all__ = [
    '_detect_best_providers',
    '_embedder_providers',
    'query_path_providers',
    'rerank_providers',
]
