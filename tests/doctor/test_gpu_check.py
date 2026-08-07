from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))


def test_gpu_check_warns_when_hardware_exists_but_runtime_is_cpu_only(monkeypatch):
    from daecore.doctor import checks
    from daecore.inference.accelerator import AcceleratorStatus

    monkeypatch.setattr(
        checks,
        "detect_accelerator_status",
        lambda: AcceleratorStatus(
            providers=("CPUExecutionProvider",),
            gpu_hardware_detected=True,
            gpu_hardware_detail="NVIDIA GeForce RTX 3060 Ti",
            platform="win32",
        ),
    )

    _finding_1 = checks._check_gpu()
    name, status, message = _finding_1.name, _finding_1.status, _finding_1.message
    assert name == "gpu"
    assert status == "WARN"
    assert "GPU hardware detected" in message
    assert "onnxruntime-gpu[cuda,cudnn]==1.24.4" in message
    assert "DAECORE_USE_GPU=cuda" in message


def test_gpu_check_reports_directml_as_ready_without_cuda_remediation(monkeypatch):
    from daecore.doctor import checks
    from daecore.inference.accelerator import AcceleratorStatus

    monkeypatch.setattr(
        checks,
        "detect_accelerator_status",
        lambda: AcceleratorStatus(
            providers=("DmlExecutionProvider", "CPUExecutionProvider"),
            gpu_hardware_detected=True,
            gpu_hardware_detail="NVIDIA GeForce RTX 3060 Ti",
            platform="win32",
        ),
    )

    _finding_2 = checks._check_gpu()
    name, status, message = _finding_2.name, _finding_2.status, _finding_2.message
    assert name == "gpu"
    assert status == "INFO"
    assert "indexing uses DirectML" in message
    assert "CUDA is optional" in message
    assert "default reranker" in message
    assert "DmlExecutionProvider" not in message
    # The CUDA switch is a named opt-in (`doctor --fix`), never presented as a
    # required remediation: no raw pip surgery in an INFO finding.
    assert "`daecore doctor --fix` offers the switch" in message
    assert "pip uninstall" not in message


def test_gpu_check_is_ok_when_cuda_is_available(monkeypatch):
    from daecore.doctor import checks
    from daecore.inference.accelerator import AcceleratorStatus

    monkeypatch.setattr(
        checks,
        "detect_accelerator_status",
        lambda: AcceleratorStatus(
            providers=("CUDAExecutionProvider", "CPUExecutionProvider"),
            gpu_hardware_detected=True,
            gpu_hardware_detail="NVIDIA GeForce RTX 3060 Ti",
            platform="win32",
        ),
    )

    finding = checks._check_gpu()
    assert finding.status == "OK"
    assert "CUDAExecutionProvider" in finding.message


def test_gpu_check_names_a_shadowed_provider_package_exactly(monkeypatch):
    # The namespace-shadowing trap: onnxruntime-directml installed, but a
    # later plain `onnxruntime` owns the shared import namespace and the
    # provider never loads. The generic "CPU-only" warning cannot be acted
    # on; the shadowing diagnosis names the state and the repair.
    from daecore.doctor import checks
    from daecore.inference.accelerator import AcceleratorStatus

    monkeypatch.setattr(
        checks,
        "detect_accelerator_status",
        lambda: AcceleratorStatus(
            providers=("CPUExecutionProvider",),
            gpu_hardware_detected=True,
            gpu_hardware_detail="NVIDIA GeForce RTX 3060 Ti",
            platform="win32",
            shadowed_provider_package="onnxruntime-directml",
        ),
    )

    finding = checks._check_gpu()
    assert finding.status == "WARN"
    assert "onnxruntime-directml is installed but its provider did not load" in finding.message
    assert "daecore doctor --fix" in finding.message
