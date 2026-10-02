"""Hardware and runtime facts: the execution-provider names, the pinned ONNX Runtime and plugin releases, GPU and
memory probes, and the provider mode a Python interpreter realizes.

Everything here sits below the accelerator and the execution profiles, so either can read it without a loop.
Runtime identity runs its probe in the interpreter it inspects; that probe imports
``daecore.inference.accelerator`` there, a path the installed runtime's update reads and so keeps.
"""
from __future__ import annotations

import functools
import json
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

from daecore.subprocesses import no_window_kwargs

CPU_PROVIDER = "CPUExecutionProvider"
CUDA_PROVIDER = "CUDAExecutionProvider"
VULKAN_PROVIDER = 'WebGpuExecutionProvider'
ONNX_RUNTIME_VERSION = "1.24.4"
ONNX_RUNTIME_BASE_REQUIREMENT = f"onnxruntime=={ONNX_RUNTIME_VERSION}"
CUDA_RUNTIME_REQUIREMENT = f"onnxruntime-gpu[cuda,cudnn]=={ONNX_RUNTIME_VERSION}"
VULKAN_PLUGIN_VERSION = '0.4.0'
VULKAN_RUNTIME_REQUIREMENT = f'onnxruntime-ep-webgpu=={VULKAN_PLUGIN_VERSION}'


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
    exe = shutil.which("nvidia-smi")
    if not exe:
        return None
    try:
        out = subprocess.run(
            [exe, "-L"],
            capture_output=True,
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
    if sys.platform != "win32":
        return None
    powershell = shutil.which("powershell") or shutil.which("pwsh")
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
            capture_output=True,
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

    nvidia = _nvidia_smi_gpu()
    if nvidia:
        return True, nvidia
    windows_gpu = _windows_video_controller()
    if windows_gpu:
        return True, windows_gpu
    if sys.platform == 'linux':
        # DRM identifies render-capable adapters without an optional utility
        # or importing an inference runtime. Device creation still qualifies
        # the driver before any accelerated profile can be activated.
        try:
            vendors = {
                path.read_text(encoding='ascii').strip().lower()
                for path in Path('/sys/class/drm').glob('renderD*/device/vendor')
            }
        except OSError:
            vendors = set()
        for pci_id, vendor in (('0x10de', 'NVIDIA'), ('0x1002', 'AMD'), ('0x8086', 'Intel')):
            if pci_id in vendors:
                return True, f'{vendor} GPU (Linux DRM)'
    return False, None


def _nvidia_smi_vram_gb() -> float | None:
    """Total VRAM of the first NVIDIA GPU in GiB via ``nvidia-smi``, or None.

    Exact and the common case for discrete cards (incl. NVIDIA-on-DirectML).
    Non-NVIDIA machines have no ``nvidia-smi`` and fall through to the registry.
    """
    exe = shutil.which("nvidia-smi")
    if not exe:
        return None
    try:
        out = subprocess.run(
            [exe, "--query-gpu=memory.total", "--format=csv,noheader,nounits"],
            capture_output=True,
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
    try:
        mib = float(first.split()[0])  # MiB (nounits)
    except (ValueError, IndexError):
        return None
    return round(mib / 1024.0, 1) if mib > 0 else None


def _windows_registry_vram_gb() -> float | None:
    """Largest adapter's dedicated VRAM (GiB) from the Windows display-class
    registry, or None. Cross-vendor (AMD/Intel/NVIDIA on DirectML) where
    ``nvidia-smi`` is absent; reads ``HardwareInformation.qwMemorySize`` — a
    qword that is accurate above 4 GB, unlike ``Win32_VideoController.AdapterRAM``
    (a uint32 that wraps). Takes the max across adapters so a discrete GPU wins
    over an iGPU. Any failure (no key, no PowerShell) returns None.
    """
    if sys.platform != "win32":
        return None
    powershell = shutil.which("powershell") or shutil.which("pwsh")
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
            capture_output=True,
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


@functools.lru_cache(maxsize=1)
def detect_gpu_vram_gb() -> float | None:
    """Best-effort total VRAM of the primary GPU in GiB, or None when unknown.

    Cached for the process: the probes shell out (``nvidia-smi``, then the
    Windows registry qword), so this must never be called per item — see the
    ``/health`` hot-path trap where the accelerator probes blocked the event
    loop. NEVER raises; an unknown result is a valid 'use the conservative
    default' signal for the caller, not an error.
    """
    return _nvidia_smi_vram_gb() or _windows_registry_vram_gb()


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
    except Exception:  # noqa: BLE001 untriaged
        return None
    try:
        handle = pynvml.nvmlDeviceGetHandleByIndex(0)
        info = pynvml.nvmlDeviceGetMemoryInfo(handle)
        total = float(info.total) / (1024.0 ** 2)
        free = float(info.free) / (1024.0 ** 2)
        return (total, free) if total > 0 else None
    except Exception:  # noqa: BLE001 untriaged
        return None
    finally:
        try:
            pynvml.nvmlShutdown()
        except Exception:  # noqa: BLE001 untriaged
            pass


def _nvidia_smi_vram_mb() -> tuple[float, float] | None:
    """(total_mb, free_mb) of GPU 0 via ``nvidia-smi``, or None. NEVER raises.

    Queries both fields in one shot; nvidia-smi emits ``"<total>, <free>"`` per
    line under ``--format=csv,noheader,nounits`` (values in MiB).
    """
    exe = shutil.which("nvidia-smi")
    if not exe:
        return None
    try:
        out = subprocess.run(
            [exe, "--query-gpu=memory.total,memory.free", "--format=csv,noheader,nounits"],
            capture_output=True,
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
    bypasses the memo. Like :func:`detect_gpu_vram_gb`, this NEVER raises — an
    all-unknown snapshot is a valid 'use the conservative default' signal — and
    it must NEVER be called from the ``/health`` hot path (see the accelerator
    hot-path trap where shelling probes blocked the event loop). VRAM ladder:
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
    install has already shadowed. CUDA wins over DirectML, matching serving.
    """

    probe = (
        "import json\n"
        "import onnxruntime as ort\n"
        # Supported DirectML predecessors do not contain the plugin loader.
        # This read-only capability fallback ends when those upgrade baselines retire.
        "try:\n"
        "    from daecore.inference.accelerator import available_provider_names\n"
        "except ImportError:\n"
        "    available_provider_names = ort.get_available_providers\n"
        "print(json.dumps({\n"
        "    'providers': list(available_provider_names()),\n"
        "    'version': ort.__version__,\n"
        "}))\n"
    )
    try:
        completed = subprocess.run(
            [python_executable, "-c", probe],
            capture_output=True,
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
        if not isinstance(providers, list) or not all(
            isinstance(provider, str) for provider in providers
        ):
            raise TypeError("providers must be a list of strings")
        if not isinstance(version, str) or not version:
            raise TypeError("version must be a non-empty string")
    except (KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
        raise RuntimeError("active ONNX runtime returned an invalid provider list") from exc
    if "CUDAExecutionProvider" in providers:
        return "cuda", version
    if VULKAN_PROVIDER in providers:
        return "vulkan", version
    if "DmlExecutionProvider" in providers:
        return "dml", version
    if CPU_PROVIDER in providers:
        return "cpu", version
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
    'VULKAN_PLUGIN_VERSION',
    'VULKAN_PROVIDER',
    'VULKAN_RUNTIME_REQUIREMENT',
    'detect_gpu_hardware',
    'detect_gpu_vram_gb',
    'detect_runtime_mode',
    'inspect_runtime_identity',
    'probe_memory_snapshot',
]
