from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))


def test_windows_gpu_hardware_with_cpu_runtime_recommends_directml():
    from daecore.inference.accelerator import (
        AcceleratorStatus,
        choose_runtime_install,
    )

    status = AcceleratorStatus(
        providers=("CPUExecutionProvider",),
        gpu_hardware_detected=True,
        gpu_hardware_detail="NVIDIA GeForce RTX 3060 Ti",
        platform="win32",
    )

    plan = choose_runtime_install(status)

    assert plan is not None
    assert plan.package == "onnxruntime-directml"
    assert plan.provider_mode == "dml"
    assert "DirectML" in plan.label


def test_linux_nvidia_cpu_runtime_recommends_cuda():
    from daecore.inference.accelerator import (
        AcceleratorStatus,
        choose_runtime_install,
    )

    status = AcceleratorStatus(
        providers=("CPUExecutionProvider",),
        gpu_hardware_detected=True,
        gpu_hardware_detail="NVIDIA A10",
        platform="linux",
    )

    plan = choose_runtime_install(status)

    assert plan is not None
    assert plan.package == "onnxruntime-gpu"
    assert plan.provider_mode == "cuda"


def test_existing_accelerated_provider_needs_no_install():
    from daecore.inference.accelerator import (
        AcceleratorStatus,
        choose_runtime_install,
    )

    status = AcceleratorStatus(
        providers=("DmlExecutionProvider", "CPUExecutionProvider"),
        gpu_hardware_detected=True,
        gpu_hardware_detail="NVIDIA GeForce RTX 3060 Ti",
        platform="win32",
    )

    assert choose_runtime_install(status) is None


def test_install_hint_uses_current_interpreter_and_runtime_package():
    from daecore.inference.accelerator import (
        AcceleratorStatus,
        choose_runtime_install,
        format_runtime_install_hint,
    )

    status = AcceleratorStatus(
        providers=("CPUExecutionProvider",),
        gpu_hardware_detected=True,
        gpu_hardware_detail="NVIDIA GeForce RTX 3060 Ti",
        platform="win32",
    )
    plan = choose_runtime_install(status)

    hint = format_runtime_install_hint(plan, python_executable="python")

    assert "python -m pip install onnxruntime" in hint
    assert "python -m pip install onnxruntime-directml" in hint
    assert "--no-deps" not in hint
    assert "--force-reinstall" not in hint
    assert "DAECORE_USE_GPU=dml" in hint


def test_install_hint_is_order_robust_and_points_at_auto_fix():
    # Hardening: recommend the maintained auto-remediation, and make the manual
    # fallback order-safe by uninstalling stale accelerated builds FIRST so a
    # newer plain onnxruntime can't shadow DirectML/CUDA and silently drop to CPU.
    from daecore.inference.accelerator import (
        AcceleratorStatus,
        choose_runtime_install,
        format_runtime_install_hint,
    )

    status = AcceleratorStatus(
        providers=("CPUExecutionProvider",),
        gpu_hardware_detected=True,
        gpu_hardware_detail="NVIDIA GeForce RTX 3060 Ti",
        platform="win32",
    )
    hint = format_runtime_install_hint(choose_runtime_install(status), python_executable="python")

    assert "daecore doctor --fix" in hint  # preferred, maintained path
    # uninstall precedes the install so a stale accelerated build can't shadow it
    assert "pip uninstall -y onnxruntime-directml onnxruntime-gpu" in hint
    assert hint.index("uninstall") < hint.index("pip install onnxruntime-directml")


def test_azure_stub_provider_is_not_counted_as_acceleration():
    # ONNX Runtime >=1.20 ships AzureExecutionProvider in the default list; it
    # is a cloud-endpoint stub, not local GPU compute. It must NOT register as
    # acceleration, else the real DirectML install is silently skipped.
    from daecore.inference.accelerator import AcceleratorStatus, choose_runtime_install

    status = AcceleratorStatus(
        providers=("AzureExecutionProvider", "CPUExecutionProvider"),
        gpu_hardware_detected=True,
        gpu_hardware_detail="NVIDIA GeForce RTX 3060 Ti",
        platform="win32",
    )

    assert status.accelerated_providers == ()
    assert status.cpu_only_runtime is True
    plan = choose_runtime_install(status)
    assert plan is not None and plan.package == "onnxruntime-directml"


def test_real_accelerator_still_counts():
    from daecore.inference.accelerator import AcceleratorStatus

    status = AcceleratorStatus(
        providers=("DmlExecutionProvider", "AzureExecutionProvider", "CPUExecutionProvider"),
        gpu_hardware_detected=True,
        gpu_hardware_detail="Radeon",
        platform="win32",
    )
    assert status.accelerated_providers == ("DmlExecutionProvider",)
    assert status.cpu_only_runtime is False
