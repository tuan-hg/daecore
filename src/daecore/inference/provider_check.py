"""Prove that an installed runtime can run a small graph with one provider.

``accelerator`` sends this text to the Python of the runtime it checks. That runtime can hold an older release, so
import only what every release since 0.3.0 has.
"""
import importlib.metadata
import json
import sys
import traceback


def _refused(exc):
    """The rule of ``speed_check.provider_refused``, without the names an older release may lack.

    A typed accelerator failure other than the provider's own, memory, the model queue, a deadline or a file stays an
    ordinary failure, worth trying again.
    """
    from daecore.inference.failures import AcceleratorError

    cause, seen = exc, set()
    while cause is not None and id(cause) not in seen:
        if isinstance(cause, OSError):
            return False
        seen.add(id(cause))
        cause = cause.__cause__
    if isinstance(exc, AcceleratorError) or getattr(exc, 'fault_kind', None) in ('capacity', 'queue'):
        return getattr(exc, 'code', None) == 'gpu_provider_failed'
    return True


class _Refusal(Exception):
    """The device or its driver would not build or run the graph."""


def _native(provider, step):
    try:
        return step()
    except Exception as exc:
        if provider == 'CPUExecutionProvider' or not _refused(exc):
            raise
        traceback.print_exc()
        raise _Refusal from None


def _check_packages(runtime_version, distributions):
    import onnxruntime as ort

    assert ort.__version__ == runtime_version, (ort.__version__, runtime_version)
    for package, expected in distributions.items():
        actual = importlib.metadata.version(package)
        assert actual == expected, (package, actual, expected)


def _session_arguments(provider, mode):
    """What the runtime's own helpers build a session with, once they select ``provider``."""
    from daecore.inference import accelerator, providers
    from daecore.runtime_contracts import runtime_mode_for_provider

    discover = getattr(accelerator, 'available_provider_names', None)
    arguments = getattr(providers, 'session_arguments', None)
    assert callable(discover) and callable(arguments), 'Incomplete provider helpers'
    available = discover()
    assert 'DmlExecutionProvider' not in available, 'DirectML runtimes are not supported'
    ranked = ('CUDAExecutionProvider', 'WebGpuExecutionProvider', 'CPUExecutionProvider')
    selected = next((name for name in ranked if name in available), None)
    assert selected == provider, (available, provider)
    assert runtime_mode_for_provider(selected) == mode, 'Native backend mismatch'
    return arguments


def _load_cuda():
    import contextlib

    import onnxruntime as ort

    from daecore.inference import providers

    if callable(preload := getattr(ort, 'preload_dlls', None)):
        with getattr(providers, 'cuda_preload_output', lambda: contextlib.redirect_stdout(sys.stderr))():
            preload(directory='')


def _run_graph(provider, memory, new_session):
    """Build a session and run it once. It is gone when this returns."""
    import numpy as np

    def build():
        with memory.construction():
            return new_session()

    session = _native(provider, build)
    providers = session.get_providers()
    assert providers and providers[0] == provider, providers
    name = session.get_inputs()[0].name

    def execute():
        with memory.batch(None, {}):
            return session.run(None, {name: np.zeros((3, 4, 5), dtype=np.float32)})

    outputs = _native(provider, execute)
    assert outputs and np.isfinite(outputs[0]).all()


def main(provider, mode, runtime_version, distributions, refused_exit):
    import onnxruntime as ort
    from onnxruntime.datasets import get_example

    from daecore.inference.execution import MODEL_SCHEDULER
    from daecore.inference.memory_budget import ModelMemory

    _check_packages(runtime_version, distributions)
    arguments = _session_arguments(provider, mode)
    options = ort.SessionOptions()
    # `session_arguments` turns the CPU fallback off for a WebGPU route itself. ONNX Runtime warns when a key is set twice.
    if provider == 'CUDAExecutionProvider':
        _load_cuda()
        options.add_session_config_entry('session.disable_cpu_ep_fallback', '1')
    session_kwargs = arguments([provider], options=options)
    graph = get_example('sigmoid.onnx')
    with MODEL_SCHEDULER.hold(provider=provider, operation='runtime verification'):
        memory = ModelMemory(provider, graph)
        try:
            _run_graph(provider, memory, lambda: ort.InferenceSession(graph, **session_kwargs))
        except _Refusal:
            raise SystemExit(refused_exit) from None
        memory.released()


if __name__ == '__main__':
    sys.tracebacklimit = 0  # The operator reads the error, not the lines of this program.
    main(**json.loads(sys.argv[1]))
