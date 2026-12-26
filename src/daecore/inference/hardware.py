"""Hardware and runtime facts: the execution-provider names, the pinned ONNX Runtime and plugin releases, GPU
discovery, and the provider mode a Python interpreter realizes.

Everything here sits below the accelerator and the execution profiles, so either can read it without a loop.
Runtime identity runs its probe in the interpreter it inspects; that probe imports
``daecore.inference.accelerator`` there, a path the installed runtime's update reads and so keeps.
"""
from __future__ import annotations

import json
import platform
import subprocess
import sys
from pathlib import Path
from typing import NamedTuple

from daecore.relay_support.environment import child_environment
from daecore.runtime_contracts import (
    CPU_PROVIDER,
    CUDA_PROVIDER,
    CUDA_RUNTIME_REQUIREMENT,
    ONNX_RUNTIME_BASE_REQUIREMENT,
    ONNX_RUNTIME_VERSION,
    WEBGPU_PLUGIN_VERSION,
    WEBGPU_PROVIDER,
    WEBGPU_RUNTIME_REQUIREMENT,
    runtime_mode_for_provider,
)
from daecore.subprocesses import no_window_kwargs, python_command, runtime_check_command

_MAC_METAL_DEVICE_PROBE = '''
import ctypes, json
# Command-line Metal discovery needs CoreGraphics loaded too. Keep all
# native objects in this bounded child, outside the importing process.
graphics = ctypes.CDLL('/System/Library/Frameworks/CoreGraphics.framework/CoreGraphics', mode=ctypes.RTLD_GLOBAL)
metal = ctypes.CDLL('/System/Library/Frameworks/Metal.framework/Metal')
metal.MTLCreateSystemDefaultDevice.argtypes = []
metal.MTLCreateSystemDefaultDevice.restype = ctypes.c_void_p
device = metal.MTLCreateSystemDefaultDevice()
name = None
if device:
    objc = ctypes.CDLL('/usr/lib/libobjc.A.dylib')
    objc.sel_registerName.argtypes = [ctypes.c_char_p]
    objc.sel_registerName.restype = ctypes.c_void_p
    # Fixed signatures are required by the ARM64 Objective-C calling convention.
    object_call = ctypes.CFUNCTYPE(ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p)(('objc_msgSend', objc))
    string_call = ctypes.CFUNCTYPE(ctypes.c_char_p, ctypes.c_void_p, ctypes.c_void_p)(('objc_msgSend', objc))
    label = object_call(device, objc.sel_registerName(b'name'))
    raw = string_call(label, objc.sel_registerName(b'UTF8String')) if label else None
    name = raw.decode('utf-8') if raw else None
print(json.dumps({'name': name}))
'''


class GpuHardware(NamedTuple):
    """The GPU this machine offers: whether one was found, the adapter's name, and its driver version.

    ``driver`` is ``None`` when the platform's probe could not read it; that is unknown, not a change.
    """

    detected: bool
    detail: str | None
    driver: str | None = None


def _nvidia_smi(exe: str, *arguments: str) -> str | None:
    """The first line ``nvidia-smi`` prints for ``arguments``, or ``None``."""
    try:
        out = subprocess.run(
            [exe, *arguments],
            env=child_environment(), capture_output=True,
            text=True,
            timeout=3.0,
            check=False,
            **no_window_kwargs(),
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if out.returncode != 0:
        return None
    return next((line.strip() for line in out.stdout.splitlines() if line.strip()), "") or None


def _nvidia_smi_gpu() -> GpuHardware | None:
    from daecore.relay_support.spawn_broker import find_executable

    exe = find_executable("nvidia-smi")
    if not exe:
        return None
    first = _nvidia_smi(exe, "-L")
    if first is None:
        return None
    return GpuHardware(True, first, _nvidia_smi(exe, "--query-gpu=driver_version", "--format=csv,noheader"))


def _windows_video_controller() -> GpuHardware | None:
    from daecore.relay_support.spawn_broker import find_executable

    if sys.platform != "win32":
        return None
    powershell = find_executable("powershell") or find_executable("pwsh")
    if not powershell:
        return None
    try:
        out = subprocess.run(
            [
                powershell,
                "-NoProfile",
                "-Command",
                (
                    "Get-CimInstance Win32_VideoController | "
                    "Where-Object {$_.Name -notmatch 'Microsoft Basic'} | "
                    "Select-Object -First 1 | ForEach-Object { $_.Name; $_.DriverVersion }"
                ),
            ],
            env=child_environment(), capture_output=True,
            text=True,
            timeout=5.0,
            check=False,
            **no_window_kwargs(),
        )
    except (OSError, subprocess.SubprocessError):
        return None
    lines = [line.strip() for line in out.stdout.splitlines() if line.strip()]
    if not lines:
        return None
    return GpuHardware(True, lines[0], lines[1] if len(lines) > 1 else None)


def _macos_version() -> str | None:
    # Metal ships with the operating system, so its version names the driver.
    version = platform.mac_ver()[0]
    return f'macOS {version}' if version else None


def _linux_driver(node: Path) -> str | None:
    # The kernel driver and kernel release; the user-space Vulkan driver's version is not readable here.
    try:
        name = Path(node / 'driver').resolve(strict=True).name
    except OSError:
        return None
    return f'{name} on Linux {platform.release()}' if name else None


def detect_gpu_hardware() -> GpuHardware:
    """Best-effort local GPU detection without importing heavy ML stacks."""

    if sys.platform == 'darwin':
        # A headless virtual Metal device is absent from system_profiler's
        # display inventory. Ask Metal itself, without a compiler or ML import;
        # real graph execution must still pass before profile activation.
        try:
            completed = subprocess.run(
                python_command(_MAC_METAL_DEVICE_PROBE),
                env=child_environment(), capture_output=True, text=True,
                timeout=5.0, check=False, **no_window_kwargs(),
            )
            if completed.returncode == 0:
                name = json.loads(completed.stdout).get('name')
                if isinstance(name, str) and name.strip():
                    return GpuHardware(True, name.strip(), _macos_version())
        except (OSError, subprocess.SubprocessError, ValueError, TypeError, AttributeError):
            pass
        return GpuHardware(False, None)
    nvidia = _nvidia_smi_gpu()
    if nvidia:
        return nvidia
    windows_gpu = _windows_video_controller()
    if windows_gpu:
        return windows_gpu
    if sys.platform == 'linux':
        # DRM identifies render-capable adapters without an optional utility
        # or importing an inference runtime. Device creation still qualifies
        # the driver before any accelerated profile can be activated. The PCI
        # device id names the adapter model, so an update's model check runs
        # again when a different model replaces the adapter.
        try:
            adapters = [(_sysfs_id(node / 'vendor'), _sysfs_id(node / 'device'), node)
                        for node in sorted(Path('/sys/class/drm').glob('renderD*/device'))]
        except OSError:
            adapters = []
        for pci_id, vendor in (('0x10de', 'NVIDIA'), ('0x1002', 'AMD'), ('0x8086', 'Intel')):
            for vendor_id, device_id, node in adapters:
                if vendor_id == pci_id:
                    model = f':{device_id.removeprefix("0x")}' if device_id else ''
                    return GpuHardware(True, f'{vendor} GPU {pci_id[2:]}{model} (Linux DRM)', _linux_driver(node))
    return GpuHardware(False, None)


def _sysfs_id(path: Path) -> str:
    """One PCI id from sysfs, or '' when that file cannot be read."""
    try:
        return path.read_text(encoding='ascii').strip().lower()
    except OSError:
        return ''


def inspect_runtime_identity(python_executable: str) -> tuple[str, str]:
    """Return the provider mode and ONNX version a fresh process realizes.

    Distribution metadata is deliberately ignored. The ONNX packages share an
    import namespace, so installed metadata can describe a wheel that a later
    install has already shadowed. A runtime offering DirectML is refused,
    whatever else it offers; otherwise CUDA wins over Vulkan, matching serving.
    """

    # That interpreter can hold an older release, without `onnx_runtime.load`.
    probe = (
        "import json, sys\n"
        "import onnxruntime as ort\n"
        "ort.disable_telemetry_events()\n"
        "from daecore.inference.accelerator import available_provider_names\n"
        "print(json.dumps({\n"
        "    'providers': list(available_provider_names()),\n"
        "    'version': ort.__version__,\n"
        "    'platform': sys.platform,\n"
        "}))\n"
    )
    try:
        from daecore.runtime_use import runtime_run

        command, env = runtime_check_command(probe, python=python_executable)
        completed = runtime_run(
            command, env=env, capture_output=True,
            text=True,
            timeout=30.0,
            check=False,
            **no_window_kwargs(),
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise RuntimeError(f"could not inspect the active ONNX runtime: {exc}") from exc
    if completed.returncode != 0:
        detail = (completed.stderr or completed.stdout).strip()[:500]
        raise RuntimeError(
            "could not inspect the active ONNX runtime"
            + (f": {detail}" if detail else f" (exit {completed.returncode})")
        )
    try:
        payload = json.loads(completed.stdout)
        providers = payload["providers"]
        version = payload["version"]
        observed_platform = payload['platform']
        if not isinstance(providers, list) or not all(
            isinstance(provider, str) for provider in providers
        ):
            raise TypeError("providers must be a list of strings")
        if not isinstance(version, str) or not version:
            raise TypeError("version must be a non-empty string")
        if not isinstance(observed_platform, str) or not observed_platform:
            raise TypeError("platform must be a non-empty string")
    except (KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
        raise RuntimeError("active ONNX runtime returned an invalid provider list") from exc
    if "DmlExecutionProvider" in providers:
        raise RuntimeError("the active ONNX runtime is a DirectML build, which is not supported")
    for provider in (CUDA_PROVIDER, WEBGPU_PROVIDER, CPU_PROVIDER):
        if provider in providers:
            return runtime_mode_for_provider(provider, platform=observed_platform), version
    raise RuntimeError(f"active ONNX runtime exposes no supported provider: {providers}")


def detect_runtime_mode(python_executable: str) -> str:
    """Return only the provider mode from :func:`inspect_runtime_identity`."""
    return inspect_runtime_identity(python_executable)[0]


__all__ = [
    'CPU_PROVIDER',
    'CUDA_PROVIDER',
    'CUDA_RUNTIME_REQUIREMENT',
    'ONNX_RUNTIME_BASE_REQUIREMENT',
    'ONNX_RUNTIME_VERSION',
    'WEBGPU_PLUGIN_VERSION',
    'WEBGPU_PROVIDER',
    'WEBGPU_RUNTIME_REQUIREMENT',
    'GpuHardware',
    'detect_gpu_hardware',
    'detect_runtime_mode',
    'inspect_runtime_identity',
]
