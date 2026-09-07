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
import json
import shutil
import subprocess
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass

from daecore.subprocesses import no_window_kwargs

_CPU_PROVIDER = "CPUExecutionProvider"
ONNX_RUNTIME_VERSION = "1.24.4"
ONNX_RUNTIME_BASE_REQUIREMENT = f"onnxruntime=={ONNX_RUNTIME_VERSION}"
CUDA_RUNTIME_REQUIREMENT = f"onnxruntime-gpu[cuda,cudnn]=={ONNX_RUNTIME_VERSION}"
# The base wheel must match every accelerated overlay. These distributions
# share the ``onnxruntime`` import namespace, so mixed versions leave the
# realized native package dependent on install order alone.
# Canonical DirectML runtime for the registered reranker serving realization
DML_RUNTIME_REQUIREMENT = f"onnxruntime-directml=={ONNX_RUNTIME_VERSION}"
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
    """One fixed ONNX runtime provider contract."""

    provider_mode: str
    label: str
    provider: str
    runtime_version: str
    install_requirements: tuple[str, ...]


_RUNTIME_INSTALL_PLANS = {
    "cpu": RuntimeInstallPlan(
        provider_mode="cpu",
        label="CPU",
        provider=_CPU_PROVIDER,
        runtime_version=ONNX_RUNTIME_VERSION,
        install_requirements=(ONNX_RUNTIME_BASE_REQUIREMENT,),
    ),
    "cuda": RuntimeInstallPlan(
        provider_mode="cuda",
        label="CUDA",
        provider="CUDAExecutionProvider",
        runtime_version=ONNX_RUNTIME_VERSION,
        install_requirements=(
            ONNX_RUNTIME_BASE_REQUIREMENT,
            CUDA_RUNTIME_REQUIREMENT,
        ),
    ),
    "dml": RuntimeInstallPlan(
        provider_mode="dml",
        label="DirectML",
        provider="DmlExecutionProvider",
        runtime_version=ONNX_RUNTIME_VERSION,
        install_requirements=(
            ONNX_RUNTIME_BASE_REQUIREMENT,
            DML_RUNTIME_REQUIREMENT,
        ),
    ),
}


def runtime_install_plan(mode: str) -> RuntimeInstallPlan:
    """Return the sole fixed contract for an update accelerator mode."""

    try:
        return _RUNTIME_INSTALL_PLANS[mode]
    except KeyError as exc:
        raise ValueError(f"unsupported accelerator mode: {mode}") from exc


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
                **no_window_kwargs(),
            )
            if probe.returncode == 0:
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


def accelerated_provider_names(providers) -> tuple[str, ...]:
    """Whitelist filter: the providers that run local GPU/NPU compute.

    The one shared classification of "accelerated" — ONNX Runtime >= 1.20
    ships non-compute stubs (AzureExecutionProvider is a cloud endpoint
    client) in the default provider list, so anything counting
    "provider != CPU" mislabels those as GPU acceleration.
    """
    return tuple(p for p in providers if str(p) in _ACCEL_PROVIDER_LABELS)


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


def inspect_runtime_identity(python_executable: str) -> tuple[str, str]:
    """Return the provider mode and ONNX version a fresh process realizes.

    Distribution metadata is deliberately ignored. The ONNX packages share an
    import namespace, so installed metadata can describe a wheel that a later
    install has already shadowed. CUDA wins over DirectML, matching serving.
    """

    probe = (
        "import json\n"
        "import onnxruntime as ort\n"
        "print(json.dumps({\n"
        "    'providers': ort.get_available_providers(),\n"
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
    if "DmlExecutionProvider" in providers:
        return "dml", version
    if _CPU_PROVIDER in providers:
        return "cpu", version
    raise RuntimeError(f"active ONNX runtime exposes no supported provider: {providers}")


def detect_runtime_mode(python_executable: str) -> str:
    """Return only the provider mode from :func:`inspect_runtime_identity`."""
    return inspect_runtime_identity(python_executable)[0]


def choose_runtime_install(status: AcceleratorStatus) -> RuntimeInstallPlan | None:
    """Return the runtime plan selected by the execution-profile authority."""
    import platform

    from daecore.inference import profile as execution_profile

    active = execution_profile.active_profile()
    snapshot = execution_profile.HardwareSnapshot(
        platform=str(status.platform),
        machine=platform.machine().upper(),
        gpu_detected=bool(status.gpu_hardware_detected),
        gpu_detail=status.gpu_hardware_detail,
        gpu_vendor=execution_profile.classify_gpu_vendor(
            status.gpu_hardware_detail
        ) if status.gpu_hardware_detected else None,
    )
    providers = tuple(status.providers)
    realized = (
        "CUDAExecutionProvider" if "CUDAExecutionProvider" in providers
        else "DmlExecutionProvider" if "DmlExecutionProvider" in providers
        else "CPUExecutionProvider" if "CPUExecutionProvider" in providers
        else None
    )
    if active.provenance == "record" and active.record is not None:
        requested = active.record.requested_mode
    else:
        # Without a record the mode a healthy accelerated runtime already
        # realizes is adopted — the same rule the updater applies — so an
        # installed DirectML runtime on NVIDIA hardware is preserved, not
        # nagged towards the automatic choice.
        realized_mode = {
            "CUDAExecutionProvider": "cuda",
            "DmlExecutionProvider": "dml",
        }.get(realized or "")
        requested = (
            realized_mode
            if realized_mode in execution_profile.supported_modes(snapshot)
            else "auto"
        )
    try:
        selected = execution_profile.resolve_requested(requested, snapshot).profile
    except execution_profile.ProfileError:
        return None
    plan = runtime_install_plan(selected.mode)
    if (
        status.import_error is None
        and status.shadowed_provider_package is None
        and realized == plan.provider
    ):
        return None
    return plan


def format_runtime_install_hint(plan: RuntimeInstallPlan | None) -> str:
    """Render the one supported ONNX Runtime provider switch."""

    if plan is None:
        return "No accelerated ONNX Runtime install plan is available for this machine."
    return f"run `daecore update --accelerator {plan.provider_mode}`"


def verify_runtime_provider(
    plan: RuntimeInstallPlan,
    *,
    python_executable: str | None = None,
) -> tuple[bool, str]:
    """Prove the fixed runtime can create a provider-only session and execute.

    Runs in a fresh subprocess of ``python_executable`` (default: this
    interpreter) so the probe sees the on-disk install state, not this
    process's already-loaded DLLs. CUDA preloads the NVIDIA wheel DLL
    directories first — the same step serving performs — so a green verdict
    here matches what a daemon in that environment will actually realize.
    """
    expected_distributions = {}
    for requirement in plan.install_requirements:
        package_spec, version = requirement.rsplit("==", 1)
        expected_distributions[package_spec.split("[", 1)[0]] = version
    script = "\n".join((
        "import contextlib",
        "import importlib.metadata as metadata",
        "import sys",
        "import numpy as np",
        "import onnxruntime as ort",
        "from onnxruntime.datasets import get_example",
        f"target_provider = {plan.provider!r}",
        f"expected_runtime_version = {plan.runtime_version!r}",
        f"expected_distributions = {expected_distributions!r}",
        "assert ort.__version__ == expected_runtime_version, (",
        "    ort.__version__, expected_runtime_version)",
        "for package, expected in expected_distributions.items():",
        "    actual = metadata.version(package)",
        "    assert actual == expected, (package, actual, expected)",
        "available = ort.get_available_providers()",
        "selected = (",
        "    'CUDAExecutionProvider' if 'CUDAExecutionProvider' in available",
        "    else 'DmlExecutionProvider' if 'DmlExecutionProvider' in available",
        "    else 'CPUExecutionProvider' if 'CPUExecutionProvider' in available",
        "    else None",
        ")",
        "assert selected == target_provider, (available, target_provider)",
        "preload = getattr(ort, 'preload_dlls', None)",
        "if target_provider == 'CUDAExecutionProvider' and callable(preload):",
        "    with contextlib.redirect_stdout(sys.stderr):",
        "        preload(directory='')",
        "options = ort.SessionOptions()",
        "if target_provider != 'CPUExecutionProvider':",
        "    options.add_session_config_entry('session.disable_cpu_ep_fallback', '1')",
        "session = ort.InferenceSession(",
        "    get_example('sigmoid.onnx'),",
        "    sess_options=options,",
        "    providers=[target_provider],",
        ")",
        "providers = session.get_providers()",
        "assert providers and providers[0] == target_provider, providers",
        "input_name = session.get_inputs()[0].name",
        "outputs = session.run(",
        "    None,",
        "    {input_name: np.zeros((3, 4, 5), dtype=np.float32)},",
        ")",
        "assert outputs and np.isfinite(outputs[0]).all()",
    ))
    try:
        verified = subprocess.run(
            [python_executable or sys.executable, "-c", script],
            capture_output=True,
            text=True,
            timeout=120.0,
            check=False,
            **no_window_kwargs(),
        )
    except (OSError, subprocess.SubprocessError) as exc:
        return False, str(exc)
    if verified.returncode == 0:
        return True, ""
    return False, (verified.stderr or verified.stdout).strip()[:500]


def probe_graph_native_placement(
    onnx_path,
    provider: str,
    *,
    python_executable: str | None = None,
) -> tuple[bool | None, str]:
    """Can every node of ``onnx_path`` place natively on ``provider``?

    ONNX Runtime never refuses a graph its provider cannot fully execute —
    it silently partitions execution across CPU with a boundary copy per
    split. Strict placement (target provider only, CPU fallback disabled)
    turns that silence into a checkable verdict: session creation is refused
    when any node cannot place. Runs in a fresh subprocess so the probe sees
    the on-disk runtime, mirroring :func:`verify_runtime_provider`.

    Returns ``(True, '')`` for native placement, ``(False, detail)`` when
    strict creation was refused, and ``(None, detail)`` when the probe could
    not answer (missing file, import failure, timeout) — an unknown, never a
    verdict. Interpretation note: native placement is unambiguous proof of
    support, but a refusal is NOT proof of a bad serving pairing — a graph
    can run well with a few boundary ops on CPU (the DirectML profile does),
    so callers must not warn on ``False`` alone.
    """
    if provider == _CPU_PROVIDER:
        return True, ""
    script = "\n".join((
        "import contextlib",
        "import sys",
        "import onnxruntime as ort",
        f"provider = {provider!r}",
        f"model_path = {str(onnx_path)!r}",
        "preload = getattr(ort, 'preload_dlls', None)",
        "if provider == 'CUDAExecutionProvider' and callable(preload):",
        "    with contextlib.redirect_stdout(sys.stderr):",
        "        preload(directory='')",
        "options = ort.SessionOptions()",
        "options.add_session_config_entry('session.disable_cpu_ep_fallback', '1')",
        "ort.InferenceSession(",
        "    model_path, sess_options=options, providers=[provider],",
        ")",
        "print('NATIVE-PLACEMENT-OK')",
    ))
    try:
        probe = subprocess.run(
            [python_executable or sys.executable, "-c", script],
            capture_output=True,
            text=True,
            timeout=180.0,
            check=False,
            **no_window_kwargs(),
        )
    except (OSError, subprocess.SubprocessError) as exc:
        return None, str(exc)
    if probe.returncode == 0 and "NATIVE-PLACEMENT-OK" in probe.stdout:
        return True, ""
    detail = (probe.stderr or probe.stdout).strip()[-500:]
    lowered = detail.lower()
    refused = (
        "could not find an implementation" in lowered
        or ("cpu" in lowered and ("fallback" in lowered or "assigned" in lowered))
    )
    if refused:
        return False, detail
    return None, detail


def ensure_runtime_provider(
    plan: RuntimeInstallPlan,
    *,
    python_executable: str,
    install: Callable[[str], int | None] | None = None,
) -> None:
    """Install and prove ``plan`` in a candidate before it may be promoted."""

    verified, _ = verify_runtime_provider(
        plan,
        python_executable=python_executable,
    )
    if verified:
        return

    def _install(requirement: str) -> int | None:
        if install is not None:
            return install(requirement)
        completed = subprocess.run(
            [python_executable, "-m", "pip", "install", requirement],
            capture_output=True,
            text=True,
            timeout=900.0,
            check=False,
            **no_window_kwargs(),
        )
        if completed.returncode != 0:
            detail = (completed.stderr or completed.stdout).strip()[-1000:]
            raise RuntimeError(
                f"{requirement} install failed"
                + (f": {detail}" if detail else f" (exit {completed.returncode})")
            )
        return None

    try:
        for requirement in plan.install_requirements:
            result = _install(requirement)
            if result not in (None, 0):
                raise RuntimeError(f"{requirement} install exited {result}")
    except Exception as exc:
        raise RuntimeError(
            f"could not install the fixed {plan.label} runtime: {exc}; "
            f"the active runtime is unchanged. Re-run "
            f"`daecore update --accelerator {plan.provider_mode}`"
        ) from exc

    verified, error = verify_runtime_provider(
        plan,
        python_executable=python_executable,
    )
    if not verified:
        raise RuntimeError(
            f"{plan.provider} did not pass the candidate execution check: "
            f"{error or 'unknown verification failure'}; the active runtime "
            f"is unchanged. Re-run `daecore update --accelerator "
            f"{plan.provider_mode}`"
        )


def accelerator_notice(status: AcceleratorStatus | None = None) -> str | None:
    """Short warning shown before long indexing work."""

    status = status or detect_accelerator_status()
    plan = choose_runtime_install(status)
    if plan is not None:
        detail = f" ({status.gpu_hardware_detail})" if status.gpu_hardware_detail else ""
        current = (
            f" Current providers: {list(status.accelerated_providers)}."
            if status.accelerated_providers
            else ""
        )
        effect = (
            "Indexing will use CPU, and the default reranker will preserve "
            "fusion order until it is installed."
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
        ready = f"GPU acceleration ready ({', '.join(labels)})"
        # The lead provider can be loaded and healthy while the registered
        # embedder graph has no realization on it (the registry excludes the
        # pairing and bulk embedding demotes to the next provider). Say so
        # here — this notice is exactly where "GPU ready" would otherwise
        # promise GPU embedding that will not happen.
        try:
            from daecore import storage
            from daecore.inference.model.registry import get_embed_spec

            lead = status.accelerated_providers[0]
            spec = get_embed_spec(storage.EMBED_MODEL)
            if spec is not None and lead in spec.unsupported_providers:
                label = _ACCEL_PROVIDER_LABELS.get(lead, lead)
                hint = (
                    " — `daecore update --accelerator dml` serves it on GPU"
                    if status.platform == "win32" and lead != "DmlExecutionProvider"
                    else ""
                )
                return (
                    f"{ready}; the registered embedder has no {label} "
                    f"realization, so bulk embedding runs on CPU{hint}"
                )
        except Exception:  # noqa: BLE001 - the base notice must always render
            pass
        return ready
    if status.import_error:
        return (
            f"ONNX Runtime not importable ({status.import_error}); refresh will fail. "
            f"{format_runtime_install_hint(runtime_install_plan('cpu'))}."
        )
    return None


__all__ = [
    "AcceleratorStatus",
    "CUDA_RUNTIME_REQUIREMENT",
    "DML_RUNTIME_REQUIREMENT",
    "ONNX_RUNTIME_BASE_REQUIREMENT",
    "ONNX_RUNTIME_VERSION",
    "MemorySnapshot",
    "RuntimeInstallPlan",
    "accelerated_provider_names",
    "accelerator_notice",
    "choose_runtime_install",
    "detect_accelerator_status",
    "detect_gpu_hardware",
    "detect_gpu_vram_gb",
    "detect_runtime_mode",
    "inspect_runtime_identity",
    "ensure_runtime_provider",
    "format_runtime_install_hint",
    "probe_graph_native_placement",
    "probe_memory_snapshot",
    "runtime_install_plan",
    "verify_runtime_provider",
]
