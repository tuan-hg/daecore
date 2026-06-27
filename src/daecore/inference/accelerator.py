"""Accelerator runtime detection and operator guidance.

ONNX Runtime CPU, CUDA, and DirectML wheels all expose the same
``onnxruntime`` import package. That makes GPU acceleration a runtime
environment concern, not a normal Python dependency toggle: installing
``fastembed`` pulls the CPU wheel, while accelerated wheels must be
installed deliberately and last. This module centralises the detection and
human-facing remediation text so doctor, install, and refresh do not drift.
"""
from __future__ import annotations

import functools
import shutil
import subprocess
import sys
from dataclasses import dataclass

_CPU_PROVIDER = "CPUExecutionProvider"
_ACCEL_PROVIDER_LABELS = {
    "DmlExecutionProvider": "DirectML",
    "CUDAExecutionProvider": "CUDA",
    "ROCMExecutionProvider": "ROCm",
    "CoreMLExecutionProvider": "CoreML",
}


@dataclass(frozen=True)
class AcceleratorStatus:
    """Snapshot of ONNX Runtime provider state plus hardware hints."""

    providers: tuple[str, ...]
    gpu_hardware_detected: bool
    gpu_hardware_detail: str | None
    platform: str
    import_error: str | None = None

    @property
    def accelerated_providers(self) -> tuple[str, ...]:
        # Whitelist the providers that actually run local GPU/NPU compute.
        # ONNX Runtime >=1.20 ships non-compute stubs (e.g.
        # AzureExecutionProvider, a cloud endpoint client) in the default
        # provider list; counting "anything != CPU" mislabels those as GPU
        # acceleration, which both prints a false "GPU ready" notice AND makes
        # `choose_runtime_install` skip the real DirectML/CUDA install.
        return tuple(p for p in self.providers if p in _ACCEL_PROVIDER_LABELS)

    @property
    def cpu_only_runtime(self) -> bool:
        return not self.import_error and not self.accelerated_providers


@dataclass(frozen=True)
class RuntimeInstallPlan:
    """The package/operator knobs needed to install a GPU ONNX runtime."""

    package: str
    provider_mode: str
    label: str


def _onnx_providers() -> tuple[tuple[str, ...], str | None]:
    """Provider list of the INSTALLED onnxruntime, probed in a subprocess.

    Importing onnxruntime here would load its DLLs into this process, and on
    Windows loaded DLLs cannot be replaced — the GPU remediation would then
    be defeated by its own detection. The subprocess also reports the
    on-disk state (what the next cold process gets), which is the question
    detection actually answers. Falls back to an in-process read only when
    the module is already loaded anyway or the probe itself fails.
    """
    if "onnxruntime" not in sys.modules:
        try:
            probe = subprocess.run(
                [
                    sys.executable,
                    "-c",
                    "import json, onnxruntime;"
                    "print(json.dumps(onnxruntime.get_available_providers()))",
                ],
                capture_output=True,
                text=True,
                timeout=30.0,
                check=False,
            )
            if probe.returncode == 0:
                import json

                return tuple(json.loads(probe.stdout.strip())), None
            err = (probe.stderr or probe.stdout).strip().splitlines()
            if err:
                return (), err[-1][:300]
            return (), f"provider probe exited {probe.returncode}"
        except (OSError, subprocess.SubprocessError, ValueError):
            pass  # fall through to the in-process read
    try:
        import onnxruntime as ort
    except Exception as exc:  # noqa: BLE001 - surfaced as diagnostic text
        return (), f"{type(exc).__name__}: {exc}"
    try:
        return tuple(ort.get_available_providers()), None
    except Exception as exc:  # noqa: BLE001
        return (), f"{type(exc).__name__}: {exc}"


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


def detect_accelerator_status() -> AcceleratorStatus:
    """Return the current ONNX provider + hardware state."""

    providers, import_error = _onnx_providers()
    gpu_detected, detail = detect_gpu_hardware()
    return AcceleratorStatus(
        providers=providers,
        gpu_hardware_detected=gpu_detected,
        gpu_hardware_detail=detail,
        platform=sys.platform,
        import_error=import_error,
    )


def choose_runtime_install(status: AcceleratorStatus) -> RuntimeInstallPlan | None:
    """Return the recommended runtime install, or None if already accelerated."""

    if status.accelerated_providers:
        return None
    if not status.gpu_hardware_detected:
        return None
    if status.platform == "win32":
        return RuntimeInstallPlan(
            package="onnxruntime-directml",
            provider_mode="dml",
            label="DirectML",
        )
    detail = (status.gpu_hardware_detail or "").lower()
    if "nvidia" in detail or "geforce" in detail or "tesla" in detail or "quadro" in detail:
        return RuntimeInstallPlan(
            package="onnxruntime-gpu",
            provider_mode="cuda",
            label="CUDA",
        )
    # Non-Windows AMD/Intel detection is not portable enough to automate.
    return None


def format_runtime_install_hint(
    plan: RuntimeInstallPlan | None,
    *,
    python_executable: str | None = None,
) -> str:
    """Render the exact commands for switching ONNX Runtime providers."""

    if plan is None:
        return "No accelerated ONNX Runtime install plan is available for this machine."
    py = python_executable or sys.executable
    # Preferred path is the maintained auto-remediation; the manual fallback
    # mirrors it exactly. Order matters: `onnxruntime` and `{plan.package}` share
    # the `onnxruntime` import namespace, so whichever is installed LAST wins.
    # Uninstall any stale accelerated build first (a newer plain `onnxruntime`
    # pulled in by a later dep bump is what shadows DirectML/CUDA and silently
    # drops back to CPU), install `onnxruntime` for the dist metadata `fastembed`
    # pins, then overlay the accelerated wheel last so its provider binaries load.
    return (
        f"run `daecore doctor --fix --yes` (recommended), or manually: "
        f"{py} -m pip uninstall -y onnxruntime-directml onnxruntime-gpu; "
        f"{py} -m pip install onnxruntime; "
        f"{py} -m pip install --force-reinstall --no-deps {plan.package}; "
        f"set DAECORE_USE_GPU={plan.provider_mode} before cold refresh"
    )


def accelerator_notice(status: AcceleratorStatus | None = None) -> str | None:
    """Short warning shown before long indexing work."""

    status = status or detect_accelerator_status()
    if status.accelerated_providers:
        labels = [
            _ACCEL_PROVIDER_LABELS.get(provider, provider)
            for provider in status.accelerated_providers
        ]
        return f"GPU acceleration ready ({', '.join(labels)})"
    plan = choose_runtime_install(status)
    if plan is None:
        if status.import_error:
            return f"ONNX Runtime not importable ({status.import_error}); refresh will fail."
        return None
    detail = f" ({status.gpu_hardware_detail})" if status.gpu_hardware_detail else ""
    return (
        f"GPU hardware detected{detail}, but ONNX Runtime is CPU-only. "
        f"Cold refresh will be slow. {format_runtime_install_hint(plan)}"
    )


__all__ = [
    "AcceleratorStatus",
    "RuntimeInstallPlan",
    "accelerator_notice",
    "choose_runtime_install",
    "detect_accelerator_status",
    "detect_gpu_hardware",
    "detect_gpu_vram_gb",
    "format_runtime_install_hint",
]
