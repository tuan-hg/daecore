"""Deterministic execution-profile resolution.

Resolution maps one hardware snapshot to one release-registered profile via
fixed rules — it never benchmarks the machine, downloads competing runtimes,
or consults ``onnxruntime.get_available_providers()``. The quick real-model
execution check that follows a selection belongs to candidate verification
(the transition engine), not to resolution.
"""
from __future__ import annotations

import platform as _platform
import sys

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
    return "unknown"


def probe_hardware() -> HardwareSnapshot:
    """One deterministic snapshot from the existing hardware probes."""
    from daecore.inference.accelerator import detect_gpu_hardware

    detected, detail = detect_gpu_hardware()
    return HardwareSnapshot(
        platform=sys.platform,
        machine=(_platform.machine() or "").upper(),
        gpu_detected=detected,
        gpu_detail=detail,
        gpu_vendor=classify_gpu_vendor(detail) if detected else None,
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
    return None


def supported_modes(hardware: HardwareSnapshot | None = None) -> tuple[str, ...]:
    """Explicit modes this machine can serve, always including ``auto``/``cpu``."""
    snapshot = hardware or probe_hardware()
    modes = ["auto", "cpu"]
    for mode in ("vulkan", "cuda"):
        if _applicability(profile_for_mode(mode), snapshot) is None:
            modes.append(mode)
    return tuple(modes)


def resolve_auto(hardware: HardwareSnapshot | None = None) -> Resolution:
    """The release's automatic selection order, vendor-based and never a benchmark.

    Windows and Linux x64 with supported NVIDIA hardware resolve to the CUDA
    profile; Windows or Linux x64 with a supported AMD or Intel GPU resolves to
    Vulkan; everything else — no GPU, unsupported vendors, Windows ARM,
    macOS — resolves to CPU. Each mode maps to its currently selectable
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
    if snapshot.platform == "win32":
        detail = _applicability(vulkan, snapshot)
    elif snapshot.platform == "linux":
        detail = _applicability(cuda, snapshot)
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
        return resolve_auto(snapshot)
    profile = profile_for_mode(requested_mode)
    refusal = _applicability(profile, snapshot)
    if refusal is not None:
        raise ProfileNotSupported(
            requested_mode, refusal, supported_modes(snapshot),
        )
    return Resolution(profile=profile, reason=f"explicit --accelerator {requested_mode}")


__all__ = [
    "classify_gpu_vendor",
    "probe_hardware",
    "resolve_auto",
    "resolve_requested",
    "select_update_target",
    "supported_modes",
]


def select_update_target(accelerator, profile_record, pre_python):
    """The profile an update activates, with the mode, source, and reason it records.

    An explicit override may select only a release-registered profile this
    machine supports (``auto`` re-resolves from hardware). An ordinary update
    preserves the recorded accelerator and selects this release's models.
    The persisted record is the authority, never a fresh hardware probe.
    DirectML intent from a supported predecessor maps to Vulkan here; it is
    not an option accepted by the current CLI or ordinary profile resolver.
    Without a record the
    mode the active runtime realizes is adopted once, as an explicit
    migration, after which the record is authoritative.
    """
    from daecore.inference import profile as execution_profile
    from daecore.inference.accelerator import detect_runtime_mode

    if accelerator:
        if accelerator == 'dml':
            accelerator = 'vulkan'
        resolution = execution_profile.resolve_requested(accelerator)
        return resolution.profile, accelerator, 'explicit', resolution.reason
    if profile_record is not None:
        requested_mode = (
            'vulkan' if profile_record.requested_mode == 'dml'
            else profile_record.requested_mode
        )
        requested_source = profile_record.requested_source
        if profile_record.mode == 'dml':
            target = execution_profile.profile_for_mode('vulkan')
            return (
                target, requested_mode,
                requested_source,
                f'{profile_record.active_profile} replaced by {target.profile_id}; DirectML retired',
            )
        target_profile = execution_profile.get_profile(
            profile_record.active_profile,
        )
        if target_profile is None:
            target_profile = execution_profile.profile_for_mode(profile_record.mode)
            return (
                target_profile, requested_mode, requested_source,
                f'{profile_record.active_profile} replaced by '
                f'{target_profile.profile_id}; kept {profile_record.mode}',
            )
        return (
            target_profile, requested_mode, requested_source,
            profile_record.selection_reason,
        )
    adopted_mode = detect_runtime_mode(pre_python)
    if adopted_mode == 'dml':
        return (
            execution_profile.profile_for_mode('vulkan'), 'auto', 'auto',
            'adopted the DirectML predecessor as Vulkan; DirectML retired',
        )
    return (
        execution_profile.profile_for_mode(adopted_mode), 'auto', 'auto',
        f'adopted from the active runtime ({adopted_mode})',
    )
