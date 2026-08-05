"""Hardware discovery and backend proposals for portable reranking.

Detection is intentionally non-authoritative: it identifies runtimes worth
testing, but it never installs or activates one. The bundled CUDA realization
retains its existing offline qualification. Any additional portable serving
realization requires model-specific conformance and host evidence before a
future activation path may select it.
"""

from __future__ import annotations

import hashlib
import json
import platform as _platform
from dataclasses import asdict, dataclass
from pathlib import Path

from daecore.inference.accelerator import (
    AcceleratorStatus,
    detect_accelerator_status,
)

INVENTORY_SCHEMA = "daecore.rerank-portability-inventory.v1"

_LINUX_PCI_VENDORS = {
    "0x1002": "amd",
    "0x10de": "nvidia",
    "0x8086": "intel",
}

_BACKENDS: dict[str, dict[str, str]] = {
    "cpu": {
        "provider": "CPUExecutionProvider",
        "maturity": "baseline",
    },
    "cuda": {
        "provider": "CUDAExecutionProvider",
        "maturity": "production-candidate",
    },
    "directml": {
        "provider": "DmlExecutionProvider",
        "maturity": "candidate",
    },
    "openvino": {
        "provider": "OpenVINOExecutionProvider",
        "maturity": "candidate",
    },
    "coreml": {
        "provider": "CoreMLExecutionProvider",
        "maturity": "candidate",
    },
    "rocm": {
        "provider": "ROCMExecutionProvider",
        "maturity": "experimental",
    },
}


@dataclass(frozen=True)
class RerankHardwareDevice:
    """One accelerator hint usable for backend proposal routing."""

    vendor: str
    detail: str
    source: str


def _vendor_from_detail(detail: str) -> str:
    normalized = detail.casefold()
    if any(name in normalized for name in ("nvidia", "geforce", "quadro", "tesla")):
        return "nvidia"
    if any(name in normalized for name in ("amd", "radeon", "advanced micro devices")):
        return "amd"
    if any(name in normalized for name in ("intel", "arc", "iris", "uhd graphics")):
        return "intel"
    if "apple" in normalized:
        return "apple"
    return "unknown"


def _linux_drm_devices(root: Path) -> list[RerankHardwareDevice]:
    devices: list[RerankHardwareDevice] = []
    try:
        cards = sorted(root.glob("card[0-9]*"), key=lambda path: path.name)
    except OSError:
        return devices
    for card in cards:
        vendor_file = card / "device" / "vendor"
        try:
            vendor_id = vendor_file.read_text(encoding="ascii").strip().casefold()
        except OSError:
            continue
        vendor = _LINUX_PCI_VENDORS.get(vendor_id)
        if vendor is None:
            continue
        devices.append(RerankHardwareDevice(
            vendor=vendor,
            detail=f"PCI vendor {vendor_id}",
            source="linux-drm",
        ))
    return devices


def detect_rerank_hardware(
    status: AcceleratorStatus | None = None,
    *,
    machine: str | None = None,
    linux_drm_root: Path = Path("/sys/class/drm"),
) -> tuple[RerankHardwareDevice, ...]:
    """Return conservative cross-platform accelerator hints.

    The existing ONNX probe supplies NVIDIA and Windows adapter details. Linux
    AMD/Intel discovery reads only PCI vendor ids from DRM sysfs. Apple Silicon
    is identified from the host platform because it has no discrete adapter
    record equivalent to the Windows and Linux probes.
    """

    status = status or detect_accelerator_status()
    machine = (machine or _platform.machine()).casefold()
    devices: list[RerankHardwareDevice] = []
    if status.gpu_hardware_detected and status.gpu_hardware_detail:
        devices.append(RerankHardwareDevice(
            vendor=_vendor_from_detail(status.gpu_hardware_detail),
            detail=status.gpu_hardware_detail,
            source="accelerator-probe",
        ))
    if status.platform == "linux":
        devices.extend(_linux_drm_devices(linux_drm_root))
    if status.platform == "darwin" and machine in {"arm64", "aarch64"}:
        devices.append(RerankHardwareDevice(
            vendor="apple",
            detail="Apple Silicon",
            source="platform",
        ))

    unique: list[RerankHardwareDevice] = []
    seen: set[tuple[str, str]] = set()
    for device in devices:
        key = (device.vendor, device.detail.casefold())
        if key not in seen:
            seen.add(key)
            unique.append(device)
    return tuple(unique)


def _candidate_names(
    devices: tuple[RerankHardwareDevice, ...],
    *,
    platform_name: str,
) -> list[str]:
    vendors = {device.vendor for device in devices}
    names = ["cpu"]
    if "nvidia" in vendors:
        names.append("cuda")
    if platform_name == "win32" and vendors.intersection({"amd", "intel", "nvidia"}):
        names.append("directml")
    if "intel" in vendors and platform_name in {"win32", "linux"}:
        names.append("openvino")
    if "apple" in vendors and platform_name == "darwin":
        names.append("coreml")
    if "amd" in vendors and platform_name == "linux":
        names.append("rocm")
    return names


def _canonical_sha256(payload: dict[str, object]) -> str:
    encoded = json.dumps(
        payload,
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def build_rerank_portability_inventory(
    status: AcceleratorStatus | None = None,
    *,
    machine: str | None = None,
    linux_drm_root: Path = Path("/sys/class/drm"),
) -> dict[str, object]:
    """Build a local diagnostics inventory without choosing a backend."""

    status = status or detect_accelerator_status()
    machine = machine or _platform.machine()
    devices = detect_rerank_hardware(
        status,
        machine=machine,
        linux_drm_root=linux_drm_root,
    )
    candidates: list[dict[str, object]] = []
    for name in _candidate_names(devices, platform_name=status.platform):
        definition = _BACKENDS[name]
        provider = definition["provider"]
        candidates.append({
            "activation": "qualification-required",
            "backend": name,
            "maturity": definition["maturity"],
            "model_bound": True,
            "provider": provider,
            "provider_installed": provider in status.providers,
            "runtime_install": (
                "not-required" if name == "cpu" else "explicit-approval-required"
            ),
        })
    material: dict[str, object] = {
        "schema": INVENTORY_SCHEMA,
        "platform": status.platform,
        "machine": machine,
        "devices": [asdict(device) for device in devices],
        "installed_providers": sorted(status.providers),
        "provider_import_error": status.import_error,
        "candidates": candidates,
        "selected_backend": None,
        "policy": {
            "activation": "fastest-qualified-profile",
            "downloads": "explicit-approval-required",
            "receipt_export": "local-opt-in",
            "telemetry": "disabled",
        },
    }
    return {**material, "sha256": _canonical_sha256(material)}


__all__ = [
    "INVENTORY_SCHEMA",
    "RerankHardwareDevice",
    "build_rerank_portability_inventory",
    "detect_rerank_hardware",
]
