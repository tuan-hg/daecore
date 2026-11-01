"""Hardware and runtime facts: the execution-provider names, the pinned ONNX Runtime and plugin releases, GPU and
memory probes, and the provider mode a Python interpreter realizes.

Everything here sits below the accelerator and the execution profiles, so either can read it without a loop.
Runtime identity runs its probe in the interpreter it inspects; that probe imports
``daecore.inference.accelerator`` there, a path the installed runtime's update reads and so keeps.
"""
from __future__ import annotations

import json
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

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
from daecore.subprocesses import no_window_kwargs, python_command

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


@dataclass(frozen=True)
class MemorySnapshot:
    """Point-in-time VRAM/RAM readings for a residency decision.

    Every numeric field is best-effort: ``None`` means 'unknown', which a
    residency decision treats as a valid conservative signal, never an error.
    The ``*_source`` fields record which probe rung produced the numbers
    (``'pynvml'`` | ``'nvidia-smi'`` | ``'registry-total-only'`` | ``'disabled'``
    | ``'none'`` for VRAM; ``'psutil'`` | ``'none'`` for RAM).
    """

    vram_total_mb: float | None
    vram_free_mb: float | None
    vram_source: str
    ram_total_mb: float | None
    ram_available_mb: float | None
    ram_source: str


def _nvidia_smi_gpu() -> str | None:
    from daecore.relay_support.spawn_broker import find_executable

    exe = find_executable("nvidia-smi")
    if not exe:
        return None
    try:
        out = subprocess.run(
            [exe, "-L"],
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
    first = next((line.strip() for line in out.stdout.splitlines() if line.strip()), "")
    if not first:
        return None
    return first


def _windows_video_controller() -> str | None:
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
                    "Select-Object -First 1 -ExpandProperty Name"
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
    first = next((line.strip() for line in out.stdout.splitlines() if line.strip()), "")
    return first or None


def detect_gpu_hardware() -> tuple[bool, str | None]:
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
                    return True, name.strip()
        except (OSError, subprocess.SubprocessError, ValueError, TypeError, AttributeError):
            pass
        return False, None
    nvidia = _nvidia_smi_gpu()
    if nvidia:
        return True, nvidia
    windows_gpu = _windows_video_controller()
    if windows_gpu:
        return True, windows_gpu
    if sys.platform == 'linux':
        # DRM identifies render-capable adapters without an optional utility
        # or importing an inference runtime. Device creation still qualifies
        # the driver before any accelerated profile can be activated. The PCI
        # device id names the adapter model, so an update's model check runs
        # again when a different model replaces the adapter.
        try:
            adapters = [(_sysfs_id(node / 'vendor'), _sysfs_id(node / 'device'))
                        for node in sorted(Path('/sys/class/drm').glob('renderD*/device'))]
        except OSError:
            adapters = []
        for pci_id, vendor in (('0x10de', 'NVIDIA'), ('0x1002', 'AMD'), ('0x8086', 'Intel')):
            for vendor_id, device_id in adapters:
                if vendor_id == pci_id:
                    model = f':{device_id.removeprefix("0x")}' if device_id else ''
                    return True, f'{vendor} GPU {pci_id[2:]}{model} (Linux DRM)'
    return False, None


def _sysfs_id(path: Path) -> str:
    """One PCI id from sysfs, or '' when that file cannot be read."""
    try:
        return path.read_text(encoding='ascii').strip().lower()
    except OSError:
        return ''


def _windows_registry_vram_gb() -> float | None:
    """Largest adapter's dedicated VRAM (GiB) from the Windows display-class
    registry, or None. Cross-vendor (AMD, Intel and NVIDIA) where
    ``nvidia-smi`` is absent; reads ``HardwareInformation.qwMemorySize`` — a
    qword that is accurate above 4 GB, unlike ``Win32_VideoController.AdapterRAM``
    (a uint32 that wraps). Takes the max across adapters so a discrete GPU wins
    over an iGPU. Any failure (no key, no PowerShell) returns None.
    """
    from daecore.relay_support.spawn_broker import find_executable

    if sys.platform != "win32":
        return None
    powershell = find_executable("powershell") or find_executable("pwsh")
    if not powershell:
        return None
    prop = "HardwareInformation.qwMemorySize"
    script = (
        "$k='HKLM:\\SYSTEM\\CurrentControlSet\\Control\\Class\\"
        "{4d36e968-e325-11ce-bfc1-08002be10318}';$m=0;"
        "Get-ChildItem $k -ErrorAction SilentlyContinue | ForEach-Object {"
        f"$v=(Get-ItemProperty $_.PSPath -Name '{prop}' -ErrorAction SilentlyContinue).'{prop}';"
        "if ($v -and $v -gt $m) {$m=$v}};$m"
    )
    try:
        out = subprocess.run(
            [powershell, "-NoProfile", "-Command", script],
            env=child_environment(), capture_output=True,
            text=True,
            timeout=5.0,
            check=False,
            **no_window_kwargs(),
        )
    except (OSError, subprocess.SubprocessError):
        return None
    first = next((line.strip() for line in out.stdout.splitlines() if line.strip()), "")
    try:
        nbytes = float(first)
    except ValueError:
        return None
    return round(nbytes / (1024.0 ** 3), 1) if nbytes > 0 else None


def _pynvml_vram_mb() -> tuple[float, float] | None:
    """(total_mb, free_mb) for GPU 0 via NVML, or None on any failure.

    Follows the reranker's NVML pattern (import, init, handle 0). Shutdown-safe:
    NVML init/shutdown are reference-counted, so pairing them here cannot tear
    down another component's live NVML handle. NEVER raises.
    """
    try:
        import pynvml
    except Exception:  # noqa: BLE001 - probe never raises
        return None
    try:
        pynvml.nvmlInit()
    except Exception:  # noqa: BLE001 - the probe never raises; None reads unknown
        return None
    try:
        handle = pynvml.nvmlDeviceGetHandleByIndex(0)
        info = pynvml.nvmlDeviceGetMemoryInfo(handle)
        total = float(info.total) / (1024.0 ** 2)
        free = float(info.free) / (1024.0 ** 2)
        return (total, free) if total > 0 else None
    except Exception:  # noqa: BLE001 - the probe never raises; None reads unknown
        return None
    finally:
        try:
            pynvml.nvmlShutdown()
        except Exception:  # noqa: BLE001 - shutdown is reference-counted; nothing is left to undo
            pass


def _nvidia_smi_vram_mb() -> tuple[float, float] | None:
    """(total_mb, free_mb) of GPU 0 via ``nvidia-smi``, or None. NEVER raises.

    Queries both fields in one shot; nvidia-smi emits ``"<total>, <free>"`` per
    line under ``--format=csv,noheader,nounits`` (values in MiB).
    """
    from daecore.relay_support.spawn_broker import find_executable

    exe = find_executable("nvidia-smi")
    if not exe:
        return None
    try:
        out = subprocess.run(
            [exe, "--query-gpu=memory.total,memory.free", "--format=csv,noheader,nounits"],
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
    first = next((line.strip() for line in out.stdout.splitlines() if line.strip()), "")
    parts = [p.strip() for p in first.split(",")]
    if len(parts) < 2:
        return None
    try:
        total = float(parts[0].split()[0])
        free = float(parts[1].split()[0])
    except (ValueError, IndexError):
        return None
    return (total, free) if total > 0 else None


def _psutil_ram_mb() -> tuple[float, float] | None:
    """(total_mb, available_mb) via ``psutil.virtual_memory()``, or None when
    psutil is unavailable. NEVER raises."""
    try:
        import psutil

        vm = psutil.virtual_memory()
        return (float(vm.total) / (1024.0 ** 2), float(vm.available) / (1024.0 ** 2))
    except Exception:  # noqa: BLE001 - probe never raises
        return None


def _residency_probe_disabled() -> bool:
    """True when ``DAECORE_RESIDENCY_PROBE=off`` — an operator kill switch and
    test hook that forces an all-unknown snapshot without touching the GPU."""
    try:
        from daecore import envconf

        return str(envconf.get("DAECORE_RESIDENCY_PROBE") or "").strip().lower() == "off"
    except Exception:  # noqa: BLE001 - an env read must not break the probe
        return False


def _compute_memory_snapshot() -> MemorySnapshot:
    """Run the VRAM ladder (pynvml -> nvidia-smi -> registry-total) and the RAM
    leg once. Each rung returns None on failure so the next runs; the OUTER
    catch in :func:`probe_memory_snapshot` covers a rung that raises outright."""
    if _residency_probe_disabled():
        return MemorySnapshot(
            vram_total_mb=None,
            vram_free_mb=None,
            vram_source="disabled",
            ram_total_mb=None,
            ram_available_mb=None,
            ram_source="none",
        )

    vram_total: float | None = None
    vram_free: float | None = None
    vram_source = "none"
    nvml = _pynvml_vram_mb()
    if nvml is not None:
        vram_total, vram_free = nvml
        vram_source = "pynvml"
    else:
        smi = _nvidia_smi_vram_mb()
        if smi is not None:
            vram_total, vram_free = smi
            vram_source = "nvidia-smi"
        else:
            registry_gb = _windows_registry_vram_gb()
            if registry_gb is not None:
                # Registry knows only total capacity; free stays unknown.
                vram_total = registry_gb * 1024.0
                vram_source = "registry-total-only"

    ram = _psutil_ram_mb()
    if ram is not None:
        ram_total, ram_available = ram
        ram_source = "psutil"
    else:
        ram_total = ram_available = None
        ram_source = "none"

    return MemorySnapshot(
        vram_total_mb=vram_total,
        vram_free_mb=vram_free,
        vram_source=vram_source,
        ram_total_mb=ram_total,
        ram_available_mb=ram_available,
        ram_source=ram_source,
    )


# Monotonic-clock TTL memo (module state). A CPython attribute swap is atomic
# under the GIL, so a race can at worst recompute the snapshot twice — never
# corrupt it — which is the stated tolerance; no lock is taken.
_SNAPSHOT_TTL_SEC = 1.0


_snapshot_memo: tuple[float, MemorySnapshot] | None = None


def probe_memory_snapshot(*, refresh: bool = False) -> MemorySnapshot:
    """Best-effort VRAM/RAM snapshot for a residency decision.

    Probes are memoized for ~1 second (monotonic clock); ``refresh=True``
    bypasses the memo. This NEVER raises — an all-unknown snapshot is a valid
    'use the conservative default' signal — and it must NEVER be called from
    the ``/health`` hot path (see the accelerator hot-path trap where shelling
    probes blocked the event loop). VRAM ladder:
    pynvml (total+free) -> nvidia-smi (total+free) -> Windows registry
    (total only) -> unknown; RAM via psutil. ``DAECORE_RESIDENCY_PROBE=off``
    short-circuits to an all-unknown snapshot (``vram_source='disabled'``).
    """
    global _snapshot_memo
    if not refresh:
        memo = _snapshot_memo
        if memo is not None and (time.monotonic() - memo[0]) < _SNAPSHOT_TTL_SEC:
            return memo[1]
    try:
        snapshot = _compute_memory_snapshot()
    except Exception:  # noqa: BLE001 - a probe must never raise; unknown is valid
        snapshot = MemorySnapshot(None, None, "none", None, None, "none")
    _snapshot_memo = (time.monotonic(), snapshot)
    return snapshot


def inspect_runtime_identity(python_executable: str) -> tuple[str, str]:
    """Return the provider mode and ONNX version a fresh process realizes.

    Distribution metadata is deliberately ignored. The ONNX packages share an
    import namespace, so installed metadata can describe a wheel that a later
    install has already shadowed. A runtime offering DirectML is refused,
    whatever else it offers; otherwise CUDA wins over Vulkan, matching serving.
    """

    probe = (
        "import json, sys\n"
        "import onnxruntime as ort\n"
        "from daecore.inference.accelerator import available_provider_names\n"
        "print(json.dumps({\n"
        "    'providers': list(available_provider_names()),\n"
        "    'version': ort.__version__,\n"
        "    'platform': sys.platform,\n"
        "}))\n"
    )
    try:
        from daecore.runtime_use import runtime_run

        completed = runtime_run(
            python_command(probe, python=python_executable),
            env=child_environment(), capture_output=True,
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
    'MemorySnapshot',
    'ONNX_RUNTIME_BASE_REQUIREMENT',
    'ONNX_RUNTIME_VERSION',
    'WEBGPU_PLUGIN_VERSION',
    'WEBGPU_PROVIDER',
    'WEBGPU_RUNTIME_REQUIREMENT',
    'detect_gpu_hardware',
    'detect_runtime_mode',
    'inspect_runtime_identity',
    'probe_memory_snapshot',
]
