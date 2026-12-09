from __future__ import annotations

import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

from daecore.inference.hardware import ONNX_RUNTIME_VERSION
from tests._helpers.simulated_host import simulate_host


def test_windows_nvidia_hardware_with_cpu_runtime_recommends_cuda(monkeypatch):
    """Resolution is vendor-based: NVIDIA hardware selects the CUDA profile
    on Windows as on Linux; Vulkan stays an explicit choice there."""
    simulate_host(monkeypatch, 'win32')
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
    assert plan.install_requirements[-1] == f"onnxruntime-gpu[cuda,cudnn]=={ONNX_RUNTIME_VERSION}"
    assert plan.provider_mode == "cuda"
    assert "CUDA" in plan.label


def test_linux_nvidia_cpu_runtime_recommends_cuda(monkeypatch):
    simulate_host(monkeypatch, 'linux')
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


def test_vulkan_on_nvidia_is_preserved(monkeypatch):
    simulate_host(monkeypatch, 'win32')
    from daecore.inference.accelerator import (
        AcceleratorStatus,
        choose_runtime_install,
    )

    status = AcceleratorStatus(
        providers=("WebGpuExecutionProvider", "CPUExecutionProvider"),
        gpu_hardware_detected=True,
        gpu_hardware_detail="NVIDIA GeForce RTX 3060 Ti",
        platform="win32",
    )

    assert choose_runtime_install(status) is None


def test_vulkan_on_non_nvidia_accelerated_machine_plans_nothing(monkeypatch):
    simulate_host(monkeypatch, 'win32')
    # A non-NVIDIA machine with an accelerated provider is already on its
    # best runtime — no switch is offered.
    from daecore.inference.accelerator import (
        AcceleratorStatus,
        choose_runtime_install,
    )

    status = AcceleratorStatus(
        providers=("WebGpuExecutionProvider", "CPUExecutionProvider"),
        gpu_hardware_detected=True,
        gpu_hardware_detail="AMD Radeon RX 7800 XT",
        platform="win32",
    )

    assert choose_runtime_install(status) is None


def test_install_hint_names_only_the_managed_provider_switch(monkeypatch):
    simulate_host(monkeypatch, 'win32')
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

    assert hint == 'run `daecore setup --accelerator cuda`'


def test_azure_stub_provider_is_not_counted_as_acceleration(monkeypatch):
    simulate_host(monkeypatch, 'win32')
    # ONNX Runtime >=1.20 ships AzureExecutionProvider in the default list; it
    # is a cloud-endpoint stub, not local GPU compute. It must NOT register as
    # acceleration, else the real Vulkan install is silently skipped.
    from daecore.inference.accelerator import AcceleratorStatus, choose_runtime_install

    status = AcceleratorStatus(
        providers=("AzureExecutionProvider", "CPUExecutionProvider"),
        gpu_hardware_detected=True,
        gpu_hardware_detail="NVIDIA GeForce RTX 3060 Ti",
        platform="win32",
    )

    assert status.accelerated_providers == ()
    plan = choose_runtime_install(status)
    assert plan is not None and plan.provider == "CUDAExecutionProvider"


def test_real_accelerator_still_counts():
    from daecore.inference.accelerator import AcceleratorStatus

    status = AcceleratorStatus(
        providers=("WebGpuExecutionProvider", "AzureExecutionProvider", "CPUExecutionProvider"),
        gpu_hardware_detected=True,
        gpu_hardware_detail="Radeon",
        platform="win32",
    )
    assert status.accelerated_providers == ("WebGpuExecutionProvider",)


def test_vulkan_plan_names_the_managed_recovery_command(monkeypatch):
    simulate_host(monkeypatch, 'win32')
    from daecore.inference.accelerator import AcceleratorStatus, accelerator_notice

    notice = accelerator_notice(AcceleratorStatus(
        providers=("CPUExecutionProvider",),
        gpu_hardware_detected=True,
        gpu_hardware_detail="AMD Radeon RX 6800",
        platform="win32",
    ))

    assert notice is not None
    assert "Vulkan" in notice
    assert "daecore setup --accelerator vulkan" in notice
    assert "pip install" not in notice
    # Reranking still runs, on the CPU; the notice must not say it is off.
    assert "Indexing and reranking will use the CPU" in notice
    assert "is off" not in notice


def test_vulkan_on_nvidia_reports_placements_and_recommends_cuda(monkeypatch):
    simulate_host(monkeypatch, 'win32')
    from daecore.inference.accelerator import AcceleratorStatus, accelerator_notice

    notice = accelerator_notice(AcceleratorStatus(
        providers=("WebGpuExecutionProvider", "CPUExecutionProvider"),
        gpu_hardware_detected=True,
        gpu_hardware_detail="NVIDIA GeForce RTX 3060 Ti",
        platform="win32",
    ))

    assert notice is not None
    assert "GPU acceleration ready (Vulkan)" in notice
    assert "Embedding: Vulkan" in notice
    assert "Reranking: Vulkan" in notice
    assert "CUDA is recommended on this NVIDIA GPU" in notice
    assert "it also accelerates query embedding." in notice
    assert "daecore setup --accelerator cuda" in notice


@pytest.mark.parametrize('providers, gpu_detail, mode', [
    (('DmlExecutionProvider', 'CPUExecutionProvider'), None, 'cpu'),
    (('CUDAExecutionProvider', 'DmlExecutionProvider', 'CPUExecutionProvider'), 'NVIDIA GeForce RTX 3060 Ti', 'cuda'),
    (('DmlExecutionProvider', 'CPUExecutionProvider', 'WebGpuExecutionProvider'), 'AMD Radeon RX 6800', 'vulkan'),
])
def test_a_directml_runtime_gets_the_repair_on_any_hardware(monkeypatch, providers, gpu_detail, mode):
    simulate_host(monkeypatch, 'win32')
    from daecore.inference.accelerator import (
        AcceleratorStatus,
        accelerator_notice,
        choose_runtime_install,
    )

    status = AcceleratorStatus(
        providers=providers,
        gpu_hardware_detected=gpu_detail is not None,
        gpu_hardware_detail=gpu_detail,
        platform="win32",
    )

    assert choose_runtime_install(status).provider_mode == mode
    assert accelerator_notice(status) == (
        "The installed ONNX Runtime offers DirectML, which is not supported; "
        f"run `daecore setup --accelerator {mode}`."
    )


@pytest.mark.parametrize('gpu_detail, mode', [(None, 'cpu'), ('NVIDIA GeForce RTX 3060 Ti', 'cuda')])
def test_a_runtime_that_cannot_import_says_refresh_will_fail(monkeypatch, gpu_detail, mode):
    simulate_host(monkeypatch, 'linux')
    from daecore.inference.accelerator import AcceleratorStatus, accelerator_notice

    notice = accelerator_notice(AcceleratorStatus(
        providers=(),
        gpu_hardware_detected=gpu_detail is not None,
        gpu_hardware_detail=gpu_detail,
        platform="linux",
        import_error="module missing",
    ))

    assert notice == (
        "ONNX Runtime is not importable (module missing), so refresh will fail; "
        f"run `daecore setup --accelerator {mode}`."
    )


def test_a_host_without_a_gpu_is_not_told_it_has_one():
    from daecore.inference.accelerator import AcceleratorStatus, accelerator_notice

    notice = accelerator_notice(AcceleratorStatus(
        providers=("CPUExecutionProvider",),
        gpu_hardware_detected=False,
        gpu_hardware_detail=None,
        platform="linux",
        shadowed_provider_package="onnxruntime-gpu",
    ))

    assert notice == (
        "The installed ONNX Runtime does not match the CPU runtime this machine needs "
        "(onnxruntime-gpu is installed but its provider did not load); "
        "run `daecore setup --accelerator cpu`."
    )


def test_windows_hardware_probe_does_not_allocate_a_console(monkeypatch):
    from daecore import subprocesses
    from daecore.inference import hardware

    calls = []
    monkeypatch.setattr(hardware.sys, "platform", "win32")
    monkeypatch.setattr(subprocesses.sys, "platform", "win32")
    monkeypatch.setattr(subprocess, "CREATE_NO_WINDOW", 0x08000000, raising=False)
    monkeypatch.setattr('daecore.relay_support.spawn_broker.find_executable', lambda name: "powershell.exe" if name in {"powershell", "pwsh"} else None)

    def _run(*args, **kwargs):
        calls.append((args, kwargs))
        return SimpleNamespace(returncode=0, stdout="Example GPU\n", stderr="")

    monkeypatch.setattr(hardware.subprocess, "run", _run)

    assert hardware.detect_gpu_hardware() == (True, "Example GPU")
    assert calls[0][1]["creationflags"] == subprocess.CREATE_NO_WINDOW


def test_gpu_ready_notice_reports_cuda_embedding(monkeypatch):
    simulate_host(monkeypatch, 'win32')
    # The registered Gemma graph is qualified on CUDA.
    from daecore.inference.accelerator import AcceleratorStatus, accelerator_notice

    notice = accelerator_notice(AcceleratorStatus(
        providers=("CUDAExecutionProvider", "CPUExecutionProvider"),
        gpu_hardware_detected=True,
        gpu_hardware_detail="NVIDIA GeForce RTX 3060 Ti",
        platform="win32",
    ))

    assert notice is not None
    assert "GPU acceleration ready (CUDA)" in notice
    assert "Embedding: CUDA. Reranking: CUDA." in notice
    assert "Admission" not in notice
    assert "recommended" not in notice


def test_model_notice_does_not_recommend_cuda_on_amd_or_unknown_hardware():
    from daecore.inference.accelerator import model_runtime_notice

    for hardware in ("AMD Radeon RX 7800 XT", None):
        notice = model_runtime_notice("vulkan", gpu_detail=hardware)
        assert "Embedding: Vulkan" in notice
        assert "Reranking: Vulkan" in notice
        assert "CUDA" not in notice


def test_cpu_notice_explains_the_nvidia_recommendation_without_changing_selection():
    from daecore.inference.accelerator import model_runtime_notice
    from daecore.inference.profile import profile_for_mode

    notice = model_runtime_notice("cpu", gpu_detail="NVIDIA GeForce RTX 3060 Ti")
    assert "Embedding: CPU. Reranking: CPU." in notice
    assert "CUDA is recommended" in notice
    assert profile_for_mode("cpu").mode == "cpu"


def test_the_notice_names_classification_only_when_the_classifier_is_installed(configuration_authority):
    from daecore.classifier.installation import publish_installation
    from daecore.inference.accelerator import model_runtime_notice

    assert "Classification" not in model_runtime_notice("cpu")
    publish_installation(True)
    assert "Embedding: CPU. Classification: CPU. Reranking: CPU." in model_runtime_notice("cpu")


def _linux_drm(tmp_path, monkeypatch, *adapters):
    """Detect a GPU from render nodes given as (vendor, device) PCI ids in node
    order; None leaves that file out."""
    from daecore.inference import hardware

    nodes = []
    for index, ids in enumerate(adapters):
        folder = tmp_path / f'renderD{128 + index}' / 'device'
        folder.mkdir(parents=True)
        for name, value in zip(('vendor', 'device'), ids, strict=True):
            if value is not None:
                (folder / name).write_text(value + '\n', encoding='ascii')
        nodes.append(folder)
    monkeypatch.setattr(hardware.sys, 'platform', 'linux')
    monkeypatch.setattr('daecore.relay_support.spawn_broker.find_executable', lambda _name: None)
    original = Path.glob
    def glob(path, pattern):
        if str(path).replace('\\', '/') == '/sys/class/drm':
            assert pattern == 'renderD*/device'
            return iter(reversed(nodes))
        return original(path, pattern)
    monkeypatch.setattr(Path, 'glob', glob)
    return hardware.detect_gpu_hardware()


@pytest.mark.parametrize('vendor,mode', [('0x1002', 'vulkan'), ('0x8086', 'vulkan'), ('0x10de', 'cuda'), ('0xffff', 'cpu')])
def test_linux_drm_vendor_detection_feeds_profile_resolution(tmp_path, monkeypatch, vendor, mode):
    from daecore.inference import profile

    detected, detail = _linux_drm(tmp_path, monkeypatch, (vendor, '0x1234'))
    snapshot = profile.HardwareSnapshot('linux', 'X86_64', detected, detail,
        profile.classify_gpu_vendor(detail))
    assert profile.resolve_auto(snapshot).profile.mode == mode


def test_linux_drm_names_the_adapter_model_so_a_replacement_reads_differently(tmp_path, monkeypatch):
    # The update's model check is reused only for the same GPU description.
    installed = _linux_drm(tmp_path / 'before', monkeypatch,
                           ('0x8086', '0x56a0'), ('0x1002', '0x744c'), ('0x1002', '0x73bf'))
    replaced = _linux_drm(tmp_path / 'after', monkeypatch, ('0x1002', '0x73bf'))
    assert installed == (True, 'AMD GPU 1002:744c (Linux DRM)')
    assert replaced == (True, 'AMD GPU 1002:73bf (Linux DRM)')


def test_linux_drm_finds_an_adapter_whose_model_id_cannot_be_read(tmp_path, monkeypatch):
    assert _linux_drm(tmp_path, monkeypatch, ('0x10de', None), ('0x8086', '0x56a0')) == (
        True, 'NVIDIA GPU 10de (Linux DRM)')
