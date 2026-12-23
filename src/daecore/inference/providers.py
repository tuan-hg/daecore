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

import contextlib
import io
import threading
from pathlib import Path

from daecore.inference.profile import ModelRole, placement
from daecore.relay_support.diagnostics import stderr_note
from daecore.runtime_contracts import unused_package_files

_cuda_dlls_preloaded = False
_cuda_preload_lock = threading.Lock()


@contextlib.contextmanager
def cuda_preload_output():
    """Pass on what ONNX Runtime prints while it loads the NVIDIA libraries, to stderr.

    Stdout may be an MCP stdio channel or a probe's result. ONNX Runtime asks for every cuDNN library by
    name, so it reports each one this release leaves out as a failed load and then advises installing
    CUDA. Those lines are dropped. Any other library it could not load still shows, with the advice.
    """
    output = io.StringIO()
    try:
        with contextlib.redirect_stdout(output):
            yield
    finally:
        left_out = tuple(f'Failed to load {name.rpartition("/")[2]}:' for names in unused_package_files().values()
                         for name in names if not name.endswith('/'))
        lines = output.getvalue().splitlines()
        shown = [line for line in lines if not line.startswith(left_out)]
        if len(shown) < len(lines) and not any(line.startswith('Failed to load') for line in shown):
            shown = [line for line in shown if not line.startswith('Please follow')]
        for line in shown:
            stderr_note(line)


def ensure_cuda_ready(providers: list[str]) -> None:
    """Load the NVIDIA pip wheels' libraries before this process builds a CUDA session.

    ``onnxruntime-gpu`` resolves cuBLAS/cuDNN from the ``nvidia-*`` pip
    packages only after ``onnxruntime.preload_dlls()`` adds their directories
    to the process DLL search path; without it, CUDA session creation fails
    on Windows with a missing ``cublasLt64_12.dll`` even though every wheel
    is installed. Only a process about to build a native CUDA session calls
    this: the GPU worker and the placement probe's own process.
    Choosing providers loads nothing, because a CUDA-led session always runs
    in the worker, and the libraries cost each process that loads them about
    half a gigabyte of committed memory. Runs once per process; CPU runtimes
    do not expose the hook and need no preload. Failures stay silent here —
    session creation surfaces the real error to its caller.
    """
    global _cuda_dlls_preloaded
    if 'CUDAExecutionProvider' not in providers or _cuda_dlls_preloaded:
        return
    with _cuda_preload_lock:
        if _cuda_dlls_preloaded:
            return
        try:
            import onnxruntime as ort

            preload = getattr(ort, 'preload_dlls', None)
            if callable(preload):
                with cuda_preload_output():
                    preload(directory='')
        except Exception:  # noqa: BLE001 - session creation reports the error
            return
        _cuda_dlls_preloaded = True


def _role_chain(role: ModelRole) -> list[str]:
    return list(placement(role).provider_chain)


def embedder_providers() -> list[str]:
    """Providers for bulk corpus/document embedding (indexer and deltas).

    The active profile's corpus placement: CUDA, Vulkan, or CPU. Graph exclusions also apply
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

    The active profile's reranking placement chain. A trailing CPU entry is
    an accelerated realization's shape/control allowance; the registered
    reranker never accepts a silent whole-graph CPU fallback.
    """
    return _role_chain(ModelRole.RERANKING)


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
    ``min(4, cpu_count)``. Resident sessions serve small batches (query
    embeds) where four workers cover the latency need; the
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


def provider_entries(
    providers: list[str],
    *,
    cuda_memory_limit_bytes: int | None = None,
) -> list:
    """The ``providers`` argument every product session is built with.

    CUDA always runs with TensorFloat-32 disabled: ONNX Runtime enables it by
    default on Ampere and later, which rounds fp32 matrix products to ten
    mantissa bits and moved a release graph's outputs by 7.5e-4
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
    from daecore.inference.hardware import WEBGPU_PROVIDER
    from daecore.inference.webgpu import configure_session

    if WEBGPU_PROVIDER not in providers:
        return {'sess_options': options,
                'providers': provider_entries(providers, cuda_memory_limit_bytes=cuda_memory_limit_bytes)}
    if providers not in ([WEBGPU_PROVIDER], [WEBGPU_PROVIDER, 'CPUExecutionProvider']):
        raise ValueError('WebGPU must be the lead provider with only CPU shape/control allowance')
    if options is None:
        options = resident_session_options()
    if 'CPUExecutionProvider' not in providers:
        options.add_session_config_entry('session.disable_cpu_ep_fallback', '1')
    configure_session(options)
    return {'sess_options': options}


def create_session(ort, path: Path, providers: list[str], make_options, memory_limit: int | None):
    """Choose a graph once at the common placement and execution boundary."""
    def arguments():
        # Registering a custom library mutates the options even if session
        # creation subsequently fails. Never retry with those options.
        options = make_options()
        if options is not None and providers == ['CPUExecutionProvider']:
            # The pool would keep the largest batch as long as the session lives. Without it a run takes its memory
            # from the system and gives it back, in the same time.
            options.enable_cpu_mem_arena = False
        return session_arguments(providers, options=options, cuda_memory_limit_bytes=memory_limit)

    from daecore.runtime_contracts import WEBGPU_PROVIDER

    selected = None
    if providers and providers[0] == 'CUDAExecutionProvider':
        from daecore.inference import cuda_scorer

        selected = cuda_scorer.open_scorer(ort, path, providers, arguments)
    elif providers and providers[0] == WEBGPU_PROVIDER:
        from daecore.inference import vulkan_scorer

        selected = vulkan_scorer.open_scorer(ort, path, providers, arguments)
    if selected is not None:
        return selected
    return ort.InferenceSession(str(path), **arguments()), None


__all__ = [
    'create_session',
    'embedder_providers',
    'ensure_cuda_ready',
    'provider_entries',
    'query_path_providers',
    'rerank_providers',
    'resident_intra_op_threads',
    'resident_session_options',
    'session_arguments',
]
