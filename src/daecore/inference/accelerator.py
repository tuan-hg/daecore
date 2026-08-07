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
import time
from dataclasses import dataclass

_CPU_PROVIDER = "CPUExecutionProvider"
CUDA_RUNTIME_PACKAGE = "onnxruntime-gpu"
CUDA_RUNTIME_REQUIREMENT = "onnxruntime-gpu[cuda,cudnn]==1.24.4"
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
    # An installed accelerated distribution whose provider did not load —
    # populated by `detect_accelerator_status` (see
    # `_detect_shadowed_provider_package`); None when nothing is shadowed.
    # A plain field, not a live probe, so synthetic statuses in tests stay
    # independent of the host environment's installed packages.
    shadowed_provider_package: str | None = None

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
    requirement: str | None = None

    @property
    def install_requirement(self) -> str:
        return self.requirement or self.package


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


# Subprocess-probe memo: a doctor pass asks for the provider list from
# several checks, and each cold probe spawns an interpreter that imports
# onnxruntime (seconds on Windows). Providers reflect on-disk install state,
# which only a pip runtime switch changes — and that takes far longer than
# this TTL, so a within-pass memo cannot mask a completed switch.
_PROVIDERS_MEMO_TTL_SEC = 30.0
_providers_memo: tuple[float, tuple[tuple[str, ...], str | None]] | None = None


def _onnx_providers() -> tuple[tuple[str, ...], str | None]:
    """Provider list of the INSTALLED onnxruntime, probed in a subprocess.

    Importing onnxruntime here would load its DLLs into this process, and on
    Windows loaded DLLs cannot be replaced — the GPU remediation would then
    be defeated by its own detection. The subprocess also reports the
    on-disk state (what the next cold process gets), which is the question
    detection actually answers. Falls back to an in-process read only when
    the module is already loaded anyway or the probe itself fails.
    """
    global _providers_memo
    memo = _providers_memo
    if memo is not None and (time.monotonic() - memo[0]) < _PROVIDERS_MEMO_TTL_SEC:
        return memo[1]
    result = _onnx_providers_uncached()
    _providers_memo = (time.monotonic(), result)
    return result


def _onnx_providers_uncached() -> tuple[tuple[str, ...], str | None]:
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
    except Exception:  # noqa: BLE001
        return None
    try:
        handle = pynvml.nvmlDeviceGetHandleByIndex(0)
        info = pynvml.nvmlDeviceGetMemoryInfo(handle)
        total = float(info.total) / (1024.0 ** 2)
        free = float(info.free) / (1024.0 ** 2)
        return (total, free) if total > 0 else None
    except Exception:  # noqa: BLE001
        return None
    finally:
        try:
            pynvml.nvmlShutdown()
        except Exception:  # noqa: BLE001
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


def _detect_shadowed_provider_package(
    providers: tuple[str, ...],
    import_error: str | None,
) -> str | None:
    """An installed accelerated distribution whose provider did not load.

    `onnxruntime`, `onnxruntime-directml`, and `onnxruntime-gpu` all own the
    same `onnxruntime` import namespace — whichever distribution was
    installed LAST wins, so a plain `onnxruntime` pulled in by a later
    dependency bump silently shadows an installed DirectML/CUDA build and
    drops the runtime to CPU. Naming the shadowed package turns doctor's
    generic "CPU-only" warning into the exact broken state and repair.
    """
    if import_error:
        return None
    if any(p in _ACCEL_PROVIDER_LABELS for p in providers):
        return None
    from importlib import metadata

    for package, provider in (
        ('onnxruntime-directml', 'DmlExecutionProvider'),
        ('onnxruntime-gpu', 'CUDAExecutionProvider'),
    ):
        try:
            metadata.distribution(package)
        except metadata.PackageNotFoundError:
            continue
        except Exception:  # noqa: BLE001 - metadata probe is advisory
            continue
        if provider not in providers:
            return package
    return None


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
        shadowed_provider_package=_detect_shadowed_provider_package(
            providers, import_error,
        ),
    )


def choose_runtime_install(status: AcceleratorStatus) -> RuntimeInstallPlan | None:
    """Return the recommended runtime install for this hardware/provider state.

    NVIDIA hardware is offered the CUDA plan even when another accelerated
    provider (DirectML) is already installed: the registered reranker serves
    only on CUDA, so a legacy DML flavor on an NVIDIA box would otherwise
    strand the operator with no offered path — doctor and install still gate
    the actual switch behind their approval flows. A non-NVIDIA machine with
    an accelerated provider is already on its best runtime and plans nothing.
    """

    if "CUDAExecutionProvider" in status.accelerated_providers:
        return None
    if not status.gpu_hardware_detected:
        return None
    detail = (status.gpu_hardware_detail or "").lower()
    if "nvidia" in detail or "geforce" in detail or "tesla" in detail or "quadro" in detail:
        return RuntimeInstallPlan(
            package=CUDA_RUNTIME_PACKAGE,
            provider_mode="cuda",
            label="CUDA",
            requirement=CUDA_RUNTIME_REQUIREMENT,
        )
    if status.accelerated_providers:
        return None
    if status.platform == "win32":
        return RuntimeInstallPlan(
            package="onnxruntime-directml",
            provider_mode="dml",
            label="DirectML",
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
    quoted_py = f'"{py}"'
    # Preferred path is the maintained auto-remediation; the manual fallback
    # mirrors it exactly. Order matters: `onnxruntime` and the provider package share
    # the `onnxruntime` import namespace, so whichever is installed LAST wins.
    # Uninstall any stale accelerated build first (a newer plain `onnxruntime`
    # pulled in by a later dep bump is what shadows DirectML/CUDA and silently
    # drops back to CPU), install `onnxruntime` for the dist metadata `fastembed`
    # pins, then overlay the accelerated wheel last so its provider binaries load.
    return (
        f"run `daecore doctor --fix --yes` (recommended), or manually: "
        f"{quoted_py} -m pip uninstall -y onnxruntime-directml onnxruntime-gpu; "
        f"{quoted_py} -m pip install onnxruntime; "
        f"{quoted_py} -m pip install \"{plan.install_requirement}\"; "
        f"set DAECORE_USE_GPU={plan.provider_mode} before cold refresh"
    )


def accelerator_notice(status: AcceleratorStatus | None = None) -> str | None:
    """Short warning shown before long indexing work."""

    status = status or detect_accelerator_status()
    plan = choose_runtime_install(status)
    if plan is not None:
        if (
            plan.provider_mode == "cuda"
            and "DmlExecutionProvider" in status.accelerated_providers
        ):
            # On Windows/NVIDIA, DirectML is already the preferred bulk-index
            # provider. A CUDA plan here exists only for the CUDA-only default
            # reranker; presenting it as a missing indexing runtime falsely
            # blames slow refreshes on CUDA.
            return (
                "Indexing acceleration ready (DirectML); CUDA is not installed, "
                "but that only keeps the default reranker disabled and does not "
                "slow refresh. Run `daecore doctor --fix` to switch to CUDA "
                "only if you want the optional default reranker."
            )
        detail = f" ({status.gpu_hardware_detail})" if status.gpu_hardware_detail else ""
        current = (
            f" Current providers: {list(status.accelerated_providers)}."
            if status.accelerated_providers
            else ""
        )
        if plan.provider_mode == "cuda":
            effect = (
                "The default reranker will be skipped until it is installed."
            )
        else:
            effect = (
                "Indexing will use CPU until it is installed. The default "
                "reranker requires CUDA and will remain skipped on this hardware."
            )
        return (
            f"GPU hardware detected{detail}, but the required {plan.label} "
            f"runtime is unavailable.{current} {effect} "
            f"{format_runtime_install_hint(plan)}"
        )
    if status.accelerated_providers:
        labels = [
            _ACCEL_PROVIDER_LABELS.get(provider, provider)
            for provider in status.accelerated_providers
        ]
        notice = f"GPU acceleration ready ({', '.join(labels)})"
        if "CUDAExecutionProvider" not in status.accelerated_providers:
            notice += "; the default reranker requires CUDA and will be skipped"
        return notice
    if status.import_error:
        return f"ONNX Runtime not importable ({status.import_error}); refresh will fail."
    return None


__all__ = [
    "AcceleratorStatus",
    "CUDA_RUNTIME_PACKAGE",
    "CUDA_RUNTIME_REQUIREMENT",
    "MemorySnapshot",
    "RuntimeInstallPlan",
    "accelerator_notice",
    "choose_runtime_install",
    "detect_accelerator_status",
    "detect_gpu_hardware",
    "detect_gpu_vram_gb",
    "format_runtime_install_hint",
    "probe_memory_snapshot",
]
