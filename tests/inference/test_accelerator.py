from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))


def test_windows_nvidia_hardware_with_cpu_runtime_recommends_cuda():
    """Resolution is vendor-based: NVIDIA hardware selects the CUDA profile
    on Windows as on Linux; DirectML stays an explicit choice there."""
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
    assert plan.provider == "CUDAExecutionProvider"
    assert plan.install_requirements[-1] == "onnxruntime-gpu[cuda,cudnn]==1.24.4"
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
    assert plan.provider == "CUDAExecutionProvider"
    assert plan.provider_mode == "cuda"


def test_directml_on_nvidia_is_preserved():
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


def test_install_hint_names_only_the_managed_provider_switch():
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

    hint = format_runtime_install_hint(plan)

    assert hint == 'run `daecore update --accelerator cuda`'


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
    assert plan is not None and plan.provider == "CUDAExecutionProvider"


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


def test_directml_plan_names_the_managed_recovery_command():
    from daecore.inference.accelerator import AcceleratorStatus, accelerator_notice

    notice = accelerator_notice(AcceleratorStatus(
        providers=("CPUExecutionProvider",),
        gpu_hardware_detected=True,
        gpu_hardware_detail="AMD Radeon RX 6800",
        platform="win32",
    ))

    assert notice is not None
    assert "DirectML" in notice
    assert "daecore update --accelerator dml" in notice
    assert "pip install" not in notice
    assert "Indexing will use CPU" in notice
    assert "reranker will preserve fusion order" in notice


def test_directml_on_nvidia_is_reported_ready_without_cuda_advice():
    from daecore.inference.accelerator import AcceleratorStatus, accelerator_notice

    notice = accelerator_notice(AcceleratorStatus(
        providers=("DmlExecutionProvider", "CPUExecutionProvider"),
        gpu_hardware_detected=True,
        gpu_hardware_detail="NVIDIA GeForce RTX 3060 Ti",
        platform="win32",
    ))

    assert notice is not None
    assert notice == "GPU acceleration ready (DirectML)"
    assert "CUDA" not in notice


def test_missing_cpu_runtime_notice_names_the_managed_repair():
    from daecore.inference.accelerator import AcceleratorStatus, accelerator_notice

    notice = accelerator_notice(AcceleratorStatus(
        providers=(),
        gpu_hardware_detected=False,
        gpu_hardware_detail=None,
        platform="linux",
        import_error="module missing",
    ))

    assert notice is not None
    assert "daecore update --accelerator cpu" in notice


def test_windows_hardware_probe_does_not_allocate_a_console(monkeypatch):
    from daecore import subprocesses
    from daecore.inference import accelerator

    calls = []
    monkeypatch.setattr(accelerator.sys, "platform", "win32")
    monkeypatch.setattr(subprocesses.sys, "platform", "win32")
    monkeypatch.setattr(subprocess, "CREATE_NO_WINDOW", 0x08000000, raising=False)
    monkeypatch.setattr(accelerator.shutil, "which", lambda _name: "powershell.exe")

    def _run(*args, **kwargs):
        calls.append((args, kwargs))
        return SimpleNamespace(returncode=0, stdout="Example GPU\n", stderr="")

    monkeypatch.setattr(accelerator.subprocess, "run", _run)

    assert accelerator._windows_video_controller() == "Example GPU"
    assert calls[0][1]["creationflags"] == subprocess.CREATE_NO_WINDOW


def test_gpu_ready_notice_names_embedder_demotion_on_cuda():
    # CUDA can be loaded and healthy while the registered int8 embedder
    # graph has no CUDA realization: "GPU ready" alone would promise GPU
    # embedding that the registry demotes at build time. The notice must
    # carry the demotion and, on Windows, the supported switch.
    from daecore.inference.accelerator import AcceleratorStatus, accelerator_notice

    notice = accelerator_notice(AcceleratorStatus(
        providers=("CUDAExecutionProvider", "CPUExecutionProvider"),
        gpu_hardware_detected=True,
        gpu_hardware_detail="NVIDIA GeForce RTX 3060 Ti",
        platform="win32",
    ))

    assert notice is not None
    assert notice.startswith("GPU acceleration ready (CUDA)")
    assert "the registered embedder has no CUDA realization" in notice
    assert "daecore update --accelerator dml" in notice


def test_gpu_ready_notice_stays_plain_on_directml():
    # DirectML is a supported realization of the registered graph; the
    # ready notice must not carry a demotion clause there.
    from daecore.inference.accelerator import AcceleratorStatus, accelerator_notice

    notice = accelerator_notice(AcceleratorStatus(
        providers=("DmlExecutionProvider", "CPUExecutionProvider"),
        gpu_hardware_detected=True,
        gpu_hardware_detail="NVIDIA GeForce RTX 3060 Ti",
        platform="win32",
    ))

    assert notice == "GPU acceleration ready (DirectML)"
