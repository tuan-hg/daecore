from __future__ import annotations

import json
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

from tests._helpers.simulated_host import simulate_host


def test_azure_stub_provider_is_not_counted_as_acceleration():
    # ONNX Runtime lists AzureExecutionProvider by default: a client for a cloud, not a device of this computer.
    from daecore.inference.accelerator import accelerated_provider_names

    assert accelerated_provider_names(("AzureExecutionProvider", "CPUExecutionProvider")) == ()


def test_real_accelerator_still_counts():
    from daecore.inference.accelerator import AcceleratorStatus

    status = AcceleratorStatus(
        providers=("WebGpuExecutionProvider", "AzureExecutionProvider", "CPUExecutionProvider"),
        gpu_hardware_detected=True,
        gpu_hardware_detail="Radeon",
        platform="win32",
    )
    assert status.accelerated_providers == ("WebGpuExecutionProvider",)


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

    assert hardware.detect_gpu_hardware()[:2] == (True, "Example GPU")
    assert calls[0][1]["creationflags"] == subprocess.CREATE_NO_WINDOW


def test_windows_reads_the_adapters_driver_version_in_the_same_query(monkeypatch):
    # The automatic choice keeps its timing only while the adapter and its driver stay the same.
    from daecore.inference import hardware

    simulate_host(monkeypatch, 'win32')
    monkeypatch.setattr('daecore.relay_support.spawn_broker.find_executable',
                        lambda name: 'powershell.exe' if name in {'powershell', 'pwsh'} else None)
    queries = []

    def run(command, **_kwargs):
        queries.append(command[-1])
        return SimpleNamespace(returncode=0, stdout='Intel(R) Iris(R) Xe Graphics\n32.0.101.7095\n', stderr='')

    monkeypatch.setattr(hardware.subprocess, 'run', run)
    assert hardware.detect_gpu_hardware() == (True, 'Intel(R) Iris(R) Xe Graphics', '32.0.101.7095')
    assert len(queries) == 1 and 'DriverVersion' in queries[0]


def test_nvidia_keeps_its_adapter_line_and_adds_the_driver_version(monkeypatch):
    from daecore.inference import hardware

    simulate_host(monkeypatch, 'linux')
    monkeypatch.setattr('daecore.relay_support.spawn_broker.find_executable',
                        lambda name: '/usr/bin/nvidia-smi' if name == 'nvidia-smi' else None)
    replies = {'-L': 'GPU 0: NVIDIA GeForce RTX 4090 (UUID: GPU-1)\n', '--query-gpu=driver_version': '565.90\n'}
    monkeypatch.setattr(hardware.subprocess, 'run', lambda command, **_kwargs: SimpleNamespace(
        returncode=0, stdout=replies[command[1]], stderr=''))
    assert hardware.detect_gpu_hardware() == (True, 'GPU 0: NVIDIA GeForce RTX 4090 (UUID: GPU-1)', '565.90')


def test_a_driver_the_probe_cannot_read_is_unknown_not_absent_hardware(monkeypatch):
    from daecore.inference import hardware

    simulate_host(monkeypatch, 'linux')
    monkeypatch.setattr('daecore.relay_support.spawn_broker.find_executable',
                        lambda name: '/usr/bin/nvidia-smi' if name == 'nvidia-smi' else None)
    monkeypatch.setattr(hardware.subprocess, 'run', lambda command, **_kwargs: SimpleNamespace(
        returncode=0 if command[1] == '-L' else 9, stdout='GPU 0: NVIDIA T4\n', stderr=''))
    assert hardware.detect_gpu_hardware() == (True, 'GPU 0: NVIDIA T4', None)


def test_linux_names_the_kernel_driver_and_release(tmp_path, monkeypatch):
    from daecore.inference import hardware

    monkeypatch.setattr(hardware.platform, 'release', lambda: '6.8.0-45-generic')
    gpu = _linux_drm(tmp_path, monkeypatch, ('0x8086', '0x9a49'), driver='i915')
    assert gpu == (True, 'Intel GPU 8086:9a49 (Linux DRM)', 'i915 on Linux 6.8.0-45-generic')


def test_macos_names_the_system_version_metal_ships_with(monkeypatch):
    from daecore.inference import hardware

    monkeypatch.setattr(hardware, 'sys', SimpleNamespace(platform='darwin'))
    monkeypatch.setattr(hardware.subprocess, 'run', lambda *_a, **_k: SimpleNamespace(
        returncode=0, stdout=json.dumps({'name': 'Apple M3'})))
    monkeypatch.setattr(hardware.platform, 'mac_ver', lambda: ('15.1', ('', '', ''), 'arm64'))
    assert hardware.detect_gpu_hardware() == (True, 'Apple M3', 'macOS 15.1')


def _linux_drm(tmp_path, monkeypatch, *adapters, driver=None):
    """Detect a GPU from render nodes given as (vendor, device) PCI ids in node
    order; None leaves that file out. ``driver`` links each node to that kernel driver."""
    from daecore.inference import hardware

    nodes = []
    for index, ids in enumerate(adapters):
        folder = tmp_path / f'renderD{128 + index}' / 'device'
        folder.mkdir(parents=True)
        for name, value in zip(('vendor', 'device'), ids, strict=True):
            if value is not None:
                (folder / name).write_text(value + '\n', encoding='ascii')
        if driver is not None:
            (tmp_path / 'drivers' / driver).mkdir(parents=True, exist_ok=True)
            try:
                (folder / 'driver').symlink_to(tmp_path / 'drivers' / driver, target_is_directory=True)
            except OSError:
                pytest.skip('this host cannot create the symbolic link a kernel driver is')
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

    gpu = _linux_drm(tmp_path, monkeypatch, (vendor, '0x1234'))
    snapshot = profile.HardwareSnapshot('linux', 'X86_64', gpu.detected, gpu.detail,
        profile.classify_gpu_vendor(gpu.detail))
    assert profile.resolve_auto(snapshot).profile.mode == mode


def test_linux_drm_names_the_adapter_model_so_a_replacement_reads_differently(tmp_path, monkeypatch):
    # The update's model check is reused only for the same GPU description.
    installed = _linux_drm(tmp_path / 'before', monkeypatch,
                           ('0x8086', '0x56a0'), ('0x1002', '0x744c'), ('0x1002', '0x73bf'))
    replaced = _linux_drm(tmp_path / 'after', monkeypatch, ('0x1002', '0x73bf'))
    assert installed[:2] == (True, 'AMD GPU 1002:744c (Linux DRM)')
    assert replaced[:2] == (True, 'AMD GPU 1002:73bf (Linux DRM)')


def test_linux_drm_finds_an_adapter_whose_model_id_cannot_be_read(tmp_path, monkeypatch):
    assert _linux_drm(tmp_path, monkeypatch, ('0x10de', None), ('0x8086', '0x56a0'))[:2] == (
        True, 'NVIDIA GPU 10de (Linux DRM)')
