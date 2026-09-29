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

    The active profile's corpus placement: CUDA under the CUDA profile,
    CPU under the CPU and DirectML profiles. Graph exclusions also apply
    to explicit provider requests at construction.
    """
    return _role_chain(ModelRole.CORPUS_EMBEDDING)


def query_path_providers() -> list[str]:
    """Providers for query-time embedding (single-shot inference).

    Queries use the qualified CUDA or CPU realization selected by the profile.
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
    asynchronous write classifier, whose placement is its own: only a
    thread-safe provider may serve the write path, which crosses threads.
    """
    return _role_chain(ModelRole.BULK_CLASSIFICATION)


def write_classifier_providers() -> list[str]:
    """Providers for asynchronous durable-memory classification.

    This route is separate from bulk ingest because the long-lived write
    classifier crosses worker threads: CUDA sessions are thread-safe and the
    CUDA profile serves writes there, DirectML's worker serialises every
    caller and keeps writes on CPU. Callers ask the named role instead of
    borrowing another route.
    """
    return _role_chain(ModelRole.WRITE_CLASSIFICATION)


def classifier_providers(role: ModelRole) -> list[str]:
    """The provider chain of one classifier role, through its named helper.

    The classifier resolves its chain here rather than through the role
    directly so a caller that pins one of the named helpers — the admission
    benchmark pins bulk classification to CPU for a controlled run — is
    honoured by every session the classifier builds.
    """
    if role is ModelRole.WRITE_CLASSIFICATION:
        return write_classifier_providers()
    return bulk_classifier_providers()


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
    useful SMT capacity with a bounded host-derived allocation. The current
    model's local thread sweep retained this cap; affinity bounds it on
    restricted hosts. The global ORT override remains authoritative.
    """
    override = _configured_intra_op_threads()
    if override is not None:
        return override
    from daecore.cpu_capacity import available_cpu_count

    logical = available_cpu_count()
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
    providers: list[str] | None = None,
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
    if providers and providers[0] == 'DmlExecutionProvider':
        so.enable_mem_pattern = False
        so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    if log_severity_level is not None:
        so.log_severity_level = log_severity_level
    return so


def provider_entries(
    providers: list[str],
    *,
    cuda_memory_limit_bytes: int | None = None,
) -> list:
    """The ``providers`` argument every product session is built with.

    CUDA always runs with TensorFloat-32 disabled: ONNX Runtime enables it by
    default on Ampere and later, which rounds fp32 matrix products to ten
    mantissa bits and moved the release classifier's posteriors by 7.5e-4
    against the CPU reference, past the 1e-4 parity gate; with it off the
    same graph agrees to 2e-6. Provider parity is a release invariant, so
    the option is not per caller. ``cuda_memory_limit_bytes`` caps the CUDA
    arena at the budget a batch plan was made against, extended only by what
    a request needs, so exceeding the plan is a refused allocation the plan
    can react to instead of the silent paging Windows would do. The proof
    session in candidate preparation uses the same entries, so what it proves
    is what serves.
    """
    entries: list = []
    for provider in providers:
        if provider != 'CUDAExecutionProvider':
            entries.append(provider)
            continue
        options = {'use_tf32': '0'}
        if cuda_memory_limit_bytes is not None:
            if cuda_memory_limit_bytes <= 0:
                raise ValueError('CUDA memory limit must be positive')
            options['gpu_mem_limit'] = str(int(cuda_memory_limit_bytes))
            options['arena_extend_strategy'] = 'kSameAsRequested'
        entries.append((provider, options))
    return entries


def session_arguments(providers: list[str], *, options=None, cuda_memory_limit_bytes=None) -> dict:
    """Construct sessions with the provider API that actually binds their route.

    Plugin devices are configured on SessionOptions. Passing a providers list
    as well makes ORT discard that configuration and can silently build CPU.
    Both serving and placement proofs use this boundary.
    """
    from daecore.inference.vulkan import VULKAN_PROVIDER, configure_session

    if VULKAN_PROVIDER not in providers:
        return {'sess_options': options,
                'providers': provider_entries(providers, cuda_memory_limit_bytes=cuda_memory_limit_bytes)}
    if providers not in ([VULKAN_PROVIDER], [VULKAN_PROVIDER, 'CPUExecutionProvider']):
        raise ValueError('Vulkan must be the lead provider with only CPU shape/control allowance')
    if options is None:
        options = resident_session_options(providers=providers)
    if 'CPUExecutionProvider' not in providers:
        options.add_session_config_entry('session.disable_cpu_ep_fallback', '1')
    configure_session(options)
    return {'sess_options': options}


__all__ = [
    '_embedder_providers',
    'admission_intra_op_threads',
    'bulk_classifier_providers',
    'provider_entries',
    'query_path_providers',
    'rerank_providers',
    'resident_intra_op_threads',
    'resident_session_options',
    'session_arguments',
    'write_classifier_providers',
]
