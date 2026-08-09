from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))


def test_gpu_check_warns_when_hardware_exists_but_runtime_is_cpu_only(monkeypatch):
    from daecore.doctor.checks import runtime
    from daecore.inference import accelerator
    from daecore.inference.accelerator import AcceleratorStatus

    monkeypatch.setattr(
        accelerator,
        "detect_accelerator_status",
        lambda: AcceleratorStatus(
            providers=("CPUExecutionProvider",),
            gpu_hardware_detected=True,
            gpu_hardware_detail="NVIDIA GeForce RTX 3060 Ti",
            platform="win32",
        ),
    )

    _finding_1 = runtime._check_gpu()
    name, status, message = _finding_1.name, _finding_1.status, _finding_1.message
    assert name == "gpu"
    assert status == "WARN"
    assert "GPU hardware detected" in message
    assert "daecore update --accelerator cuda" in message
    assert "DAECORE_USE_GPU" not in message


def test_gpu_check_names_managed_repair_when_runtime_cannot_import(monkeypatch):
    from daecore.doctor.checks import runtime
    from daecore.inference import accelerator
    from daecore.inference.accelerator import AcceleratorStatus

    monkeypatch.setattr(
        accelerator,
        "detect_accelerator_status",
        lambda: AcceleratorStatus(
            providers=(),
            gpu_hardware_detected=True,
            gpu_hardware_detail="NVIDIA GeForce RTX 3060 Ti",
            platform="win32",
            import_error="DLL load failed",
        ),
    )

    finding = runtime._check_gpu()

    assert finding.status == "WARN"
    assert "DLL load failed" in finding.message
    assert "daecore update --accelerator cuda" in finding.message


def test_gpu_check_reports_directml_as_ready_without_cuda_remediation(monkeypatch):
    from daecore.doctor.checks import runtime
    from daecore.inference import accelerator
    from daecore.inference.accelerator import AcceleratorStatus

    monkeypatch.setattr(
        accelerator,
        "detect_accelerator_status",
        lambda: AcceleratorStatus(
            providers=("DmlExecutionProvider", "CPUExecutionProvider"),
            gpu_hardware_detected=True,
            gpu_hardware_detail="NVIDIA GeForce RTX 3060 Ti",
            platform="win32",
        ),
    )

    _finding_2 = runtime._check_gpu()
    name, status, message = _finding_2.name, _finding_2.status, _finding_2.message
    assert name == "gpu"
    assert status == "OK"
    assert "DmlExecutionProvider" in message
    assert "CUDA" not in message


def test_gpu_check_is_ok_when_cuda_is_available(monkeypatch):
    from daecore.doctor.checks import runtime
    from daecore.inference import accelerator
    from daecore.inference.accelerator import AcceleratorStatus

    monkeypatch.setattr(
        accelerator,
        "detect_accelerator_status",
        lambda: AcceleratorStatus(
            providers=("CUDAExecutionProvider", "CPUExecutionProvider"),
            gpu_hardware_detected=True,
            gpu_hardware_detail="NVIDIA GeForce RTX 3060 Ti",
            platform="win32",
        ),
    )

    finding = runtime._check_gpu()
    assert finding.status == "OK"
    assert "CUDAExecutionProvider" in finding.message


def test_gpu_check_names_a_shadowed_provider_package_exactly(monkeypatch):
    # The namespace-shadowing trap: onnxruntime-directml installed, but a
    # later plain `onnxruntime` owns the shared import namespace and the
    # provider never loads. The generic "CPU-only" warning cannot be acted
    # on; the shadowing diagnosis names the state and the repair.
    from daecore.doctor.checks import runtime
    from daecore.inference import accelerator
    from daecore.inference.accelerator import AcceleratorStatus

    monkeypatch.setattr(
        accelerator,
        "detect_accelerator_status",
        lambda: AcceleratorStatus(
            providers=("CPUExecutionProvider",),
            gpu_hardware_detected=True,
            gpu_hardware_detail="NVIDIA GeForce RTX 3060 Ti",
            platform="win32",
            shadowed_provider_package="onnxruntime-directml",
        ),
    )

    finding = runtime._check_gpu()
    assert finding.status == "WARN"
    assert "onnxruntime-directml is installed but its provider did not load" in finding.message
    assert "daecore update --accelerator dml" in finding.message
