"""Execution-profile resolution.

Resolution maps one hardware snapshot to one release-registered profile. It
never times the machine itself, downloads competing runtimes, or consults
``onnxruntime.get_available_providers()``. For ``auto``, the vendor rules name
the GPU route worth timing, and that route is kept only when Daecore timed it on
this adapter, driver and runtime release and found it clearly faster
(``daecore.inference.profile.speed_record``). The quick real-model execution
check that follows a selection belongs to candidate verification (the
transition engine), not to resolution.
"""
from __future__ import annotations

import platform as _platform
import sys
from dataclasses import replace

from daecore.inference.profile.contracts import (
    HardwareSnapshot,
    ProfileNotSupported,
    Resolution,
)
from daecore.inference.profile.registry import (
    ExecutionProfile,
    profile_for_mode,
)

_NVIDIA_MARKERS = ("nvidia", "geforce", "rtx", "gtx", "quadro", "tesla")
_AMD_MARKERS = ("amd", "radeon", "firepro")
_INTEL_MARKERS = ("intel", "arc", "iris", "uhd graphics", "hd graphics")


def _machine_family(value: str) -> str:
    normalized = value.upper()
    if normalized in {"AMD64", "X86_64"}:
        return "x86_64"
    if normalized in {"ARM64", "AARCH64"}:
        return "arm64"
    return normalized.casefold()


def classify_gpu_vendor(detail: str | None) -> str | None:
    """Vendor of a detected controller from its probe detail string.

    ``None`` for no detail; ``"unknown"`` for a controller whose name matches
    no supported vendor (virtual adapters, remote-display devices) — an
    unknown vendor never qualifies a GPU profile.
    """
    if not detail:
        return None
    lowered = detail.lower()
    if any(marker in lowered for marker in _NVIDIA_MARKERS):
        return "nvidia"
    if any(marker in lowered for marker in _AMD_MARKERS):
        return "amd"
    if any(marker in lowered for marker in _INTEL_MARKERS):
        return "intel"
    if lowered.startswith('apple '):
        return "apple"
    return "unknown"


def probe_hardware() -> HardwareSnapshot:
    """One deterministic snapshot from the existing hardware probes."""
    from daecore.inference.hardware import detect_gpu_hardware

    gpu = detect_gpu_hardware()
    return HardwareSnapshot(
        platform=sys.platform,
        machine=(_platform.machine() or "").upper(),
        gpu_detected=gpu.detected,
        gpu_detail=gpu.detail,
        gpu_vendor=classify_gpu_vendor(gpu.detail) if gpu.detected else None,
        gpu_driver=gpu.driver,
    )


def _applicability(
    profile: ExecutionProfile,
    hardware: HardwareSnapshot,
) -> str | None:
    """``None`` when ``profile`` can serve this machine, else the refusal reason."""
    if profile.supported_platforms and hardware.platform not in profile.supported_platforms:
        return f"requires platform {'/'.join(profile.supported_platforms)}"
    supported_families = {
        _machine_family(machine) for machine in profile.supported_machines
    }
    if (
        supported_families
        and _machine_family(hardware.machine) not in supported_families
    ):
        return f"requires a {'/'.join(m.lower() for m in profile.supported_machines)} machine"
    if profile.gpu_requirement == "vulkan":
        if not hardware.gpu_detected:
            return "no GPU detected"
        if hardware.gpu_vendor not in ("nvidia", "amd", "intel"):
            return f"GPU vendor is not supported ({hardware.gpu_detail or 'unknown'})"
    elif profile.gpu_requirement == "nvidia":
        if not hardware.gpu_detected or hardware.gpu_vendor != "nvidia":
            return "no supported NVIDIA GPU detected"
    elif profile.gpu_requirement == "apple":
        if not hardware.gpu_detected or hardware.gpu_vendor != "apple":
            return "no Apple GPU detected"
    return None


def supported_modes(hardware: HardwareSnapshot | None = None) -> tuple[str, ...]:
    """Explicit modes this machine can serve, always including ``auto``/``cpu``."""
    snapshot = hardware or probe_hardware()
    modes = ["auto", "cpu"]
    for mode in ("vulkan", "cuda", "metal"):
        if _applicability(profile_for_mode(mode), snapshot) is None:
            modes.append(mode)
    return tuple(modes)


def resolve_auto(hardware: HardwareSnapshot | None = None) -> Resolution:
    """The release's vendor rules: the GPU route automatic acceleration may time, or the CPU.

    Windows and Linux x64 with supported NVIDIA hardware resolve to the CUDA
    profile; Windows or Linux x64 with a supported AMD or Intel GPU resolves to
    Vulkan; Apple Silicon with an Apple GPU resolves to Metal. Everything
    else resolves to CPU. Each mode maps to its currently selectable
    profile, so a newly qualified profile re-points the mode without changing
    what existing installations recorded.
    """
    snapshot = hardware or probe_hardware()
    cuda = profile_for_mode("cuda")
    vulkan = profile_for_mode("vulkan")
    if _applicability(cuda, snapshot) is None:
        return Resolution(
            profile=cuda,
            reason=f"{snapshot.platform} x64 with NVIDIA GPU ({snapshot.gpu_detail})",
        )
    if _applicability(vulkan, snapshot) is None:
        return Resolution(
            profile=vulkan,
            reason=f"{snapshot.platform} x64 with supported GPU ({snapshot.gpu_detail})",
        )
    metal = profile_for_mode("metal")
    if _applicability(metal, snapshot) is None:
        return Resolution(profile=metal, reason=f"Apple Silicon with Metal ({snapshot.gpu_detail})")
    if snapshot.platform == "win32":
        detail = _applicability(vulkan, snapshot)
    elif snapshot.platform == "linux":
        detail = _applicability(cuda, snapshot)
    elif snapshot.platform == "darwin":
        detail = _applicability(metal, snapshot)
    else:
        detail = f"no accelerated profile is registered for {snapshot.platform}"
    return Resolution(profile=profile_for_mode("cpu"), reason=f"cpu floor: {detail}")


def resolve_requested(
    requested_mode: str,
    hardware: HardwareSnapshot | None = None,
) -> Resolution:
    """Resolve an operator request (``auto`` or an explicit mode).

    An explicit mode may select only a release-registered profile this
    machine supports; anything else raises :class:`ProfileNotSupported` with
    the machine's actual supported modes.
    """
    snapshot = hardware or probe_hardware()
    if requested_mode == "auto":
        return _measured_auto(resolve_auto(snapshot), snapshot)
    profile = profile_for_mode(requested_mode)
    refusal = _applicability(profile, snapshot)
    if refusal is not None:
        raise ProfileNotSupported(
            requested_mode, refusal, supported_modes(snapshot),
        )
    return Resolution(profile=profile, reason=f"explicit --accelerator {requested_mode}")


def _measured_auto(vendor: Resolution, hardware: HardwareSnapshot) -> Resolution:
    """``auto`` keeps the vendor rules' GPU route only when a timing on this device chose it."""
    from daecore.inference.profile.speed_record import load_speed_check

    if vendor.profile.mode == "cpu":
        return vendor
    check = load_speed_check()
    if check is None or check.stale or not check.describes(vendor.profile, hardware):
        return replace(vendor, needs_timing=True)
    if check.outcome == 'unstable' and check.kept == 'gpu':
        # The timed backend may differ from the GPU backend that survived the inconclusive trial.
        from daecore.inference.profile.state import load_state

        serving = load_state().record
        if serving is not None and serving.mode in supported_modes(hardware):
            return Resolution(profile=profile_for_mode(serving.mode), reason=check.reason)
    if check.kept == "gpu":
        return Resolution(profile=vendor.profile, reason=check.reason)
    return Resolution(profile=profile_for_mode("cpu"), reason=check.reason)


__all__ = [
    "classify_gpu_vendor",
    "probe_hardware",
    "resolve_auto",
    "resolve_requested",
    "supported_modes",
]
