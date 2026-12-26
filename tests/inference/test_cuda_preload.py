"""A process loads the NVIDIA libraries once, before it builds a CUDA session.

Without them the session fails on Windows with a missing ``cublasLt64_12.dll``, although every package is installed.
"""

from __future__ import annotations

import ctypes
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import pytest

from daecore.inference import providers
from daecore.runtime_contracts import unused_package_files
from tests._helpers.simulated_host import simulate_host

CUDA_CHAIN = ["CUDAExecutionProvider", "CPUExecutionProvider"]


@pytest.fixture
def runtime(monkeypatch, tmp_path):
    """Give the process a fake ``onnxruntime``, in an empty folder of packages, that loads the libraries with ``preload``."""
    def install(preload):
        module = SimpleNamespace(preload_dlls=preload, disable_telemetry_events=lambda: None,
                                 __file__=str(tmp_path / 'onnxruntime/__init__.py'))
        monkeypatch.setitem(sys.modules, 'onnxruntime', module)
        monkeypatch.setattr(providers, '_cuda_dlls_preloaded', False)

    return install


@pytest.fixture
def preload_recorder(runtime):
    calls: list[dict] = []
    runtime(lambda directory=None: calls.append({"directory": directory}))
    return calls


def test_the_cuda_preload_runs_once_per_process(preload_recorder):
    providers.ensure_cuda_ready(CUDA_CHAIN)
    providers.ensure_cuda_ready(CUDA_CHAIN)

    assert preload_recorder == [{"directory": ""}], "preload must run once per process"


def test_failed_cuda_preload_is_retried(runtime):
    attempts = 0

    def _preload(directory=None):
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise OSError("DLL search path unavailable")

    runtime(_preload)
    providers.ensure_cuda_ready(CUDA_CHAIN)
    providers.ensure_cuda_ready(CUDA_CHAIN)

    assert attempts == 2
    providers.ensure_cuda_ready(CUDA_CHAIN)
    assert attempts == 2  # Success suppresses a third library preload.


def test_concurrent_cuda_preloads_run_once(runtime):
    entered = threading.Event()
    release = threading.Event()
    calls = 0

    def _preload(directory=None):
        nonlocal calls
        calls += 1
        entered.set()
        assert release.wait(timeout=2)

    runtime(_preload)
    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = [pool.submit(providers.ensure_cuda_ready, CUDA_CHAIN) for _ in range(4)]
        assert entered.wait(timeout=2)
        release.set()
        for future in futures:
            future.result()

    assert calls == 1


def test_non_cuda_provider_lists_never_touch_the_preload_hook(preload_recorder):
    providers.ensure_cuda_ready(["CPUExecutionProvider"])
    providers.ensure_cuda_ready(["WebGpuExecutionProvider", "CPUExecutionProvider"])

    assert preload_recorder == []


def test_a_runtime_without_the_hook_degrades_silently(monkeypatch):
    # CPU and Vulkan wheels ship no preload_dlls; a CUDA chain must not crash.
    monkeypatch.setitem(sys.modules, "onnxruntime", SimpleNamespace(disable_telemetry_events=lambda: None))
    monkeypatch.setattr(providers, "_cuda_dlls_preloaded", False)

    providers.ensure_cuda_ready(CUDA_CHAIN)


@pytest.mark.parametrize('other', [False, True])
def test_a_library_this_release_leaves_out_is_not_reported_as_a_failed_load(monkeypatch, runtime, capsys, other):
    # ONNX Runtime asks for each cuDNN library by name, then advises installing CUDA if any is absent.
    monkeypatch.setattr(providers, 'unused_package_files', lambda: {
        'nvidia-cudnn-cu12': ('nvidia/cudnn/bin/cudnn_adv64_9.dll',), 'nvidia-curand-cu12': ('nvidia/curand/',)})
    absent = ['cudnn_adv64_9.dll', *(['cublas64_12.dll'] if other else [])]

    def _preload(directory=None):
        print('preload diagnostic')
        for name in absent:
            print(f"Failed to load {name}: Could not find module '{name}'")
        print('Please follow https://onnxruntime.ai/docs/install/#cuda-and-cudnn to install CUDA and CuDNN.')

    runtime(_preload)
    providers.ensure_cuda_ready(CUDA_CHAIN)

    captured = capsys.readouterr()
    assert captured.out == '' and 'preload diagnostic' in captured.err and 'cudnn_adv' not in captured.err
    # A library that should be there still shows, with the advice.
    assert ('cublas64_12.dll' in captured.err, 'Please follow' in captured.err) == (other, other)


def test_preload_discovery_lines_go_to_stderr_never_stdout(runtime, capsys):
    # Stdout can be an MCP stdio channel, or the probe's one-line JSON result.
    runtime(lambda directory=None: print("preload diagnostic"))

    providers.ensure_cuda_ready(CUDA_CHAIN)

    captured = capsys.readouterr()
    assert captured.out == ""
    assert "preload diagnostic" in captured.err


@pytest.mark.parametrize(('platform', 'own'), [
    ('win32', ['cufft64_11.dll']), ('linux', ['libcufft.so', 'libcurand.so']), ('darwin', []),
])
def test_daecores_own_library_is_loaded_only_where_the_real_one_was_left_out(
        monkeypatch, tmp_path, runtime, platform, own):
    simulate_host(monkeypatch, platform, modules=(providers,))
    loaded: list[Path] = []
    monkeypatch.setattr(ctypes, 'CDLL', lambda path: loaded.append(Path(path)))
    runtime(lambda directory=None: None)
    providers.ensure_cuda_ready(CUDA_CHAIN)
    assert [path.name for path in loaded] == own and all(path.is_file() for path in loaded)

    # A device that needed the left-out files has them back.
    for name in (name for names in unused_package_files().values() for name in names if not name.endswith('/')):
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).touch()
    loaded.clear()
    runtime(lambda directory=None: None)
    providers.ensure_cuda_ready(CUDA_CHAIN)
    assert loaded == []
