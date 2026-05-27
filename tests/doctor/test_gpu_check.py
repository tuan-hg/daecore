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
    assert "onnxruntime-directml" in message
    assert "DAECORE_USE_GPU=dml" in message


def test_gpu_check_is_ok_when_accelerated_provider_available(monkeypatch):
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
    assert status == "OK"
    assert "DmlExecutionProvider" in message
