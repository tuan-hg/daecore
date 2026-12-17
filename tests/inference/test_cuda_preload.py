"""Building a CUDA session must load the NVIDIA wheel libraries first.

``onnxruntime-gpu`` resolves cuBLAS/cuDNN from the ``nvidia-*`` pip packages
only after ``onnxruntime.preload_dlls()`` adds their directories to the DLL
search path. A CUDA session built without that preload fails on Windows with a
missing ``cublasLt64_12.dll``, even though every wheel is installed. The
GPU worker and the placement probe call this preload just before they
build a session; choosing providers loads nothing.
"""

from __future__ import annotations

import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest

from daecore.inference import providers

CUDA_CHAIN = ["CUDAExecutionProvider", "CPUExecutionProvider"]


@pytest.fixture()
def preload_recorder(monkeypatch):
    """A fake ``onnxruntime`` whose ``preload_dlls`` records its calls."""
    calls: list[dict] = []

    def _preload(directory=None):
        calls.append({"directory": directory})

    monkeypatch.setitem(
        sys.modules,
        "onnxruntime",
        SimpleNamespace(preload_dlls=_preload),
    )
    monkeypatch.setattr(providers, "_cuda_dlls_preloaded", False)
    return calls


def test_the_cuda_preload_runs_once_per_process(preload_recorder):
    providers.ensure_cuda_ready(CUDA_CHAIN)
    providers.ensure_cuda_ready(CUDA_CHAIN)

    assert preload_recorder == [{"directory": ""}], "preload must run once per process"


def test_failed_cuda_preload_is_retried(monkeypatch):
    attempts = 0

    def _preload(directory=None):
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise OSError("DLL search path unavailable")

    monkeypatch.setitem(
        sys.modules,
        "onnxruntime",
        SimpleNamespace(preload_dlls=_preload),
    )
    monkeypatch.setattr(providers, "_cuda_dlls_preloaded", False)

    providers.ensure_cuda_ready(CUDA_CHAIN)
    providers.ensure_cuda_ready(CUDA_CHAIN)

    assert attempts == 2
    providers.ensure_cuda_ready(CUDA_CHAIN)
    assert attempts == 2  # Success suppresses a third library preload.


def test_concurrent_cuda_preloads_run_once(monkeypatch):
    entered = threading.Event()
    release = threading.Event()
    calls = 0

    def _preload(directory=None):
        nonlocal calls
        calls += 1
        entered.set()
        assert release.wait(timeout=2)

    monkeypatch.setitem(
        sys.modules,
        "onnxruntime",
        SimpleNamespace(preload_dlls=_preload),
    )
    monkeypatch.setattr(providers, "_cuda_dlls_preloaded", False)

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
    monkeypatch.setitem(sys.modules, "onnxruntime", SimpleNamespace())
    monkeypatch.setattr(providers, "_cuda_dlls_preloaded", False)

    providers.ensure_cuda_ready(CUDA_CHAIN)


@pytest.mark.parametrize('other', [False, True])
def test_a_library_this_release_leaves_out_is_not_reported_as_a_failed_load(monkeypatch, capsys, other):
    # ONNX Runtime asks for each cuDNN library by name, then advises installing CUDA if any is absent.
    monkeypatch.setattr(providers, 'unused_package_files', lambda: {
        'nvidia-cudnn-cu12': ('nvidia/cudnn/bin/cudnn_adv64_9.dll',), 'nvidia-curand-cu12': ('nvidia/curand/',)})
    absent = ['cudnn_adv64_9.dll', *(['cublas64_12.dll'] if other else [])]

    def _preload(directory=None):
        print('preload diagnostic')
        for name in absent:
            print(f"Failed to load {name}: Could not find module '{name}'")
        print('Please follow https://onnxruntime.ai/docs/install/#cuda-and-cudnn to install CUDA and CuDNN.')

    monkeypatch.setitem(sys.modules, 'onnxruntime', SimpleNamespace(preload_dlls=_preload))
    monkeypatch.setattr(providers, '_cuda_dlls_preloaded', False)
    providers.ensure_cuda_ready(CUDA_CHAIN)

    captured = capsys.readouterr()
    assert captured.out == '' and 'preload diagnostic' in captured.err and 'cudnn_adv' not in captured.err
    # A library that should be there still shows, with the advice.
    assert ('cublas64_12.dll' in captured.err, 'Please follow' in captured.err) == (other, other)


def test_preload_discovery_lines_go_to_stderr_never_stdout(monkeypatch, capsys):
    # Stdout can be an MCP stdio channel, or the probe's one-line JSON result.
    monkeypatch.setitem(
        sys.modules,
        "onnxruntime",
        SimpleNamespace(preload_dlls=lambda directory=None: print("preload diagnostic")),
    )
    monkeypatch.setattr(providers, "_cuda_dlls_preloaded", False)

    providers.ensure_cuda_ready(CUDA_CHAIN)

    captured = capsys.readouterr()
    assert captured.out == ""
    assert "preload diagnostic" in captured.err
