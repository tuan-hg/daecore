from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))


def test_windows_nvidia_hardware_with_cpu_runtime_recommends_cuda():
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
    assert plan.package == "onnxruntime-gpu"
    assert plan.install_requirement == "onnxruntime-gpu[cuda,cudnn]==1.24.4"
    assert plan.provider_mode == "cuda"
    assert "CUDA" in plan.label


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


def test_directml_on_nvidia_is_offered_the_cuda_plan():
    # Reversal of the original "not replaced automatically" pin (operator
    # decision 2026-08-06): a legacy DirectML flavor on NVIDIA hardware
    # stranded the operator from the CUDA-only reranker with no offered path.
    # The chooser now recommends CUDA; doctor --fix and install still gate
    # the actual switch behind their approval flows.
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

    plan = choose_runtime_install(status)
    assert plan is not None
    assert plan.provider_mode == "cuda"


def test_directml_on_non_nvidia_accelerated_machine_plans_nothing():
    # A non-NVIDIA machine with an accelerated provider is already on its
    # best runtime — no switch is offered.
    from daecore.inference.accelerator import (
        AcceleratorStatus,
        choose_runtime_install,
    )

    status = AcceleratorStatus(
        providers=("DmlExecutionProvider", "CPUExecutionProvider"),
        gpu_hardware_detected=True,
        gpu_hardware_detail="AMD Radeon RX 7800 XT",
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

    assert '"python" -m pip install onnxruntime' in hint
    assert '"python" -m pip install "onnxruntime-gpu[cuda,cudnn]==1.24.4"' in hint
    assert "--no-deps" not in hint
    assert "--force-reinstall" not in hint
    assert "DAECORE_USE_GPU=cuda" in hint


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
    assert hint.index("uninstall") < hint.index('pip install "onnxruntime-gpu')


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
    assert plan is not None and plan.package == "onnxruntime-gpu"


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


def test_directml_plan_does_not_promise_to_enable_cuda_only_reranking():
    from daecore.inference.accelerator import AcceleratorStatus, accelerator_notice

    notice = accelerator_notice(AcceleratorStatus(
        providers=("CPUExecutionProvider",),
        gpu_hardware_detected=True,
        gpu_hardware_detail="AMD Radeon RX 6800",
        platform="win32",
    ))

    assert notice is not None
    assert "DirectML" in notice
    assert "default reranker requires CUDA and will remain skipped" in notice
    assert "reranker will be skipped until it is installed" not in notice


def test_directml_on_nvidia_does_not_imply_missing_cuda_slows_refresh():
    from daecore.inference.accelerator import AcceleratorStatus, accelerator_notice

    notice = accelerator_notice(AcceleratorStatus(
        providers=("DmlExecutionProvider", "CPUExecutionProvider"),
        gpu_hardware_detected=True,
        gpu_hardware_detail="NVIDIA GeForce RTX 3060 Ti",
        platform="win32",
    ))

    assert notice is not None
    assert "Indexing acceleration ready (DirectML)" in notice
    assert "does not slow refresh" in notice
    assert "default reranker" in notice
    assert "required CUDA runtime is unavailable" not in notice
    # CUDA is offered as a named opt-in, never as a missing requirement.
    assert "`daecore doctor --fix` to switch to CUDA" in notice
