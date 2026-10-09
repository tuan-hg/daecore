"""CUDA provider selection must register the NVIDIA wheel DLLs first.

``onnxruntime-gpu`` resolves cuBLAS/cuDNN from the ``nvidia-*`` pip packages
only after ``onnxruntime.preload_dlls()`` adds their directories to the DLL
search path. A CUDA-first provider list handed to a session without that
preload fails on Windows with a missing ``cublasLt64_12.dll`` — the exact
state where every wheel is installed and doctor's own verifier (which does
preload) reports green while serving silently falls back to CPU.

Killing mutation: drop the ``ensure_cuda_ready`` call from any CUDA-returning
branch in ``providers.py`` — the corresponding selection test fails because
``preload_dlls`` was never invoked.
"""

from __future__ import annotations

import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest

from daecore.inference import providers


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


def test_cuda_selection_preloads_the_nvidia_dlls_once(preload_recorder):
    first = providers.ensure_cuda_ready(
        ["CUDAExecutionProvider", "CPUExecutionProvider"],
    )
    second = providers.ensure_cuda_ready(
        ["CUDAExecutionProvider", "CPUExecutionProvider"],
    )

    assert first == ["CUDAExecutionProvider", "CPUExecutionProvider"]
    assert second == first
    assert len(preload_recorder) == 1, "preload must run once per process"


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

    selection = ["CUDAExecutionProvider", "CPUExecutionProvider"]
    providers.ensure_cuda_ready(selection)
    providers.ensure_cuda_ready(selection)

    assert attempts == 2
    providers.ensure_cuda_ready(selection)
    assert attempts == 2  # Success suppresses a third library preload.


def test_concurrent_cuda_selection_preloads_once(monkeypatch):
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
    selection = ["CUDAExecutionProvider", "CPUExecutionProvider"]

    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = [pool.submit(providers.ensure_cuda_ready, selection) for _ in range(4)]
        assert entered.wait(timeout=2)
        release.set()
        assert [future.result() for future in futures] == [selection] * 4

    assert calls == 1


def test_non_cuda_selections_never_touch_the_preload_hook(preload_recorder):
    assert providers.ensure_cuda_ready(["CPUExecutionProvider"]) == [
        "CPUExecutionProvider",
    ]
    assert providers.ensure_cuda_ready(
        ["WebGpuExecutionProvider", "CPUExecutionProvider"],
    ) == ["WebGpuExecutionProvider", "CPUExecutionProvider"]
    assert preload_recorder == []


def test_a_runtime_without_the_hook_degrades_silently(monkeypatch):
    # CPU and Vulkan wheels ship no preload_dlls; selection must not crash.
    monkeypatch.setitem(sys.modules, "onnxruntime", SimpleNamespace())
    monkeypatch.setattr(providers, "_cuda_dlls_preloaded", False)

    assert providers.ensure_cuda_ready(
        ["CUDAExecutionProvider", "CPUExecutionProvider"],
    ) == ["CUDAExecutionProvider", "CPUExecutionProvider"]
