"""Choose ONNX Runtime's providers and open model sessions, for indexing and for search.

Each choice comes from the active execution profile that install or update recorded, never from what ONNX Runtime reports
as available. Without a healthy record the CPU serves, and status, health and Doctor say so.
"""
from __future__ import annotations

import contextlib
import io
import sys
import threading
from pathlib import Path

from daecore.inference import search_graph, word_table
from daecore.inference.profile import ModelRole, placement
from daecore.relay_support.diagnostics import stderr_note
from daecore.runtime_contracts import unused_package_files

_cuda_dlls_preloaded = False
_cuda_preload_lock = threading.Lock()

# Each NVIDIA library that the CUDA provider needs to load at all but no model calls, and Daecore's own small library
# that takes its place (scripts/build_cuda_stand_ins.py).
_STAND_INS = {
    'win32': {'nvidia/cufft/bin/cufft64_11.dll': 'cufft64_11.dll'},
    'linux': {'nvidia/cufft/lib/libcufft.so.11': 'libcufft.so', 'nvidia/curand/lib/libcurand.so.10': 'libcurand.so'},
}


@contextlib.contextmanager
def _cuda_preload_output():
    """Pass on to stderr what ONNX Runtime prints while it loads the NVIDIA libraries: stdout may carry MCP or a result.

    It reports each library that this release leaves out as a failed load and advises installing CUDA. Those lines are
    dropped. Any other library it could not load still shows, with the advice.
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


def _load_stand_ins(site: Path) -> None:
    """Load Daecore's own library for each one missing from the NVIDIA packages in ``site``.

    The provider then finds it by name among the loaded libraries, so the process must load it first.
    """
    import ctypes

    for library, own in _STAND_INS.get(sys.platform, {}).items():
        if not (site / library).is_file():
            ctypes.CDLL(str(Path(__file__).with_name('_cuda') / own))


def ensure_cuda_ready(providers: list[str]) -> None:
    """Load the libraries of the NVIDIA packages once, before this process builds a CUDA session.

    Without this the session fails on Windows although every package is installed. Only a process about to build one
    calls this, because the libraries cost it a quarter of a gigabyte or more of committed memory. A failure stays silent here:
    building the session reports it.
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
                with _cuda_preload_output():
                    preload(directory='')
                _load_stand_ins(Path(ort.__file__).parents[1])
        except Exception:  # noqa: BLE001 - session creation reports the error
            return
        _cuda_dlls_preloaded = True


def _role_chain(role: ModelRole) -> list[str]:
    return list(placement(role).provider_chain)


def embedder_providers() -> list[str]:
    """Providers for embedding passages while indexing."""
    return _role_chain(ModelRole.CORPUS_EMBEDDING)


def query_path_providers() -> list[str]:
    """Providers for embedding a question."""
    return _role_chain(ModelRole.QUERY_EMBEDDING)


def rerank_providers() -> list[str]:
    """Providers for reranking. A trailing CPU entry allows shape work there, never a silent fallback of the whole graph."""
    return _role_chain(ModelRole.RERANKING)


def _configured_intra_op_threads() -> int | None:
    """The user's own thread count, or ``None`` for auto."""
    from daecore import envconf

    try:
        override = int(envconf.get('DAECORE_ORT_INTRA_OP_THREADS') or 0)
    except (TypeError, ValueError):
        return None
    return override if override > 0 else None


def resident_intra_op_threads() -> int:
    """Threads of a long-lived session: ``DAECORE_ORT_INTRA_OP_THREADS``, else at most four, enough for small batches.

    On a GPU the CPU runs only control steps, so the limit does not slow indexing there.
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
    """Options for a long-lived session: few threads, and none that spin while they wait.

    ONNX Runtime's default is one spinning thread per core, which kept 12 of 20 cores busy in an idle service.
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
    """The ``providers`` argument of every product session and of the placement proof.

    CUDA runs without TensorFloat-32, which would round the matrix products of every graph, also of one that passed no
    ranking test in less precision. With a memory limit, a batch over its plan is refused, and the planner can react;
    without one, Windows would page silently.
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
    """Arguments for a session that really runs on ``providers``.

    WebGPU is configured on the options. With a providers list as well, ONNX Runtime drops that and can silently build a
    CPU session.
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
        # Fresh options for each attempt: registering a custom library changes them even when the session then fails.
        options = make_options()
        if options is not None and providers == ['CPUExecutionProvider']:
            # The pool would keep the largest batch as long as the session lives. Without it a run takes its memory
            # from the system and gives it back, in the same time.
            options.enable_cpu_mem_arena = False
        return session_arguments(providers, options=options, cuda_memory_limit_bytes=memory_limit)

    from daecore.runtime_contracts import WEBGPU_PROVIDER

    lead, selected = providers[0] if providers else '', None
    if lead == 'CUDAExecutionProvider':
        from daecore.inference import cuda_scorer

        selected = cuda_scorer.open_scorer(ort, path, providers, arguments)
    elif lead == WEBGPU_PROVIDER:
        from daecore.inference import vulkan_scorer

        selected = vulkan_scorer.open_scorer(ort, path, providers, arguments)
    if selected is not None:
        return selected
    if word_table.stays_in_file(path, lead):
        return _divided_session(ort, path, lead, arguments), None
    return ort.InferenceSession(str(path), **arguments()), None


def _divided_session(ort, path: Path, lead: str, arguments):
    """The search model with its word table left in the file: the lookup on the CPU, all other steps on the GPU.

    CUDA runs those combined into fewer.
    """
    weights = ('session.model_external_initializers_file_folder_path', str(path.parent))
    # On the CPU, ONNX Runtime maps the table and keeps no file open, so a damaged file can still be replaced.
    reader = resident_session_options(intra_op_threads=word_table.READERS)
    reader.enable_cpu_mem_arena = False
    reader.add_session_config_entry(*weights)
    model = path.read_bytes()
    first, rest = word_table.divided(model)
    lookup = ort.InferenceSession(first, reader, providers=['CPUExecutionProvider'])

    def open_session(steps: bytes):
        gpu = arguments()
        gpu['sess_options'].add_session_config_entry(*weights)
        return word_table.DividedSession(lookup, ort.InferenceSession(steps, **gpu))

    session = search_graph.open_packaged(ort, model, open_session) if lead == 'CUDAExecutionProvider' else None
    return open_session(rest) if session is None else session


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
