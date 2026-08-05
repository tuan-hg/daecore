"""Model-independent reranker hardware discovery and backend proposals."""

from pathlib import Path

from daecore.inference.accelerator import AcceleratorStatus
from daecore.inference.rerank_portability import (
    build_rerank_portability_inventory,
    detect_rerank_hardware,
)


def _status(
    detail: str | None,
    *,
    platform: str,
    providers: tuple[str, ...] = ("CPUExecutionProvider",),
) -> AcceleratorStatus:
    return AcceleratorStatus(
        providers=providers,
        gpu_hardware_detected=detail is not None,
        gpu_hardware_detail=detail,
        platform=platform,
    )


def _backends(payload: dict[str, object]) -> set[str]:
    return {str(item["backend"]) for item in payload["candidates"]}


def test_windows_nvidia_proposes_cuda_and_directml_without_activating() -> None:
    payload = build_rerank_portability_inventory(
        _status(
            "NVIDIA GeForce RTX 3060 Ti",
            platform="win32",
            providers=("CUDAExecutionProvider", "CPUExecutionProvider"),
        ),
        machine="AMD64",
    )

    assert _backends(payload) == {"cpu", "cuda", "directml"}
    cuda = next(item for item in payload["candidates"] if item["backend"] == "cuda")
    assert cuda["provider_installed"] is True
    assert cuda["activation"] == "qualification-required"
    assert payload["selected_backend"] is None


def test_windows_amd_and_intel_receive_vendor_appropriate_candidates() -> None:
    amd = build_rerank_portability_inventory(
        _status("AMD Radeon RX 7900 XTX", platform="win32"),
        machine="AMD64",
    )
    intel = build_rerank_portability_inventory(
        _status("Intel Arc A770", platform="win32"),
        machine="AMD64",
    )

    assert _backends(amd) == {"cpu", "directml"}
    assert _backends(intel) == {"cpu", "directml", "openvino"}


def test_apple_silicon_proposes_coreml_without_a_gpu_probe() -> None:
    payload = build_rerank_portability_inventory(
        _status(None, platform="darwin"),
        machine="arm64",
    )

    assert payload["devices"] == [
        {"detail": "Apple Silicon", "source": "platform", "vendor": "apple"}
    ]
    assert _backends(payload) == {"cpu", "coreml"}


def test_linux_drm_vendor_ids_cover_amd_and_intel(tmp_path: Path) -> None:
    for card, vendor in (("card0", "0x1002"), ("card1", "0x8086")):
        path = tmp_path / card / "device"
        path.mkdir(parents=True)
        (path / "vendor").write_text(vendor, encoding="ascii")

    devices = detect_rerank_hardware(
        _status(None, platform="linux"),
        machine="x86_64",
        linux_drm_root=tmp_path,
    )

    assert [(device.vendor, device.source) for device in devices] == [
        ("amd", "linux-drm"),
        ("intel", "linux-drm"),
    ]


def test_linux_amd_is_experimental_and_intel_uses_openvino(tmp_path: Path) -> None:
    for card, vendor in (("card0", "0x1002"), ("card1", "0x8086")):
        path = tmp_path / card / "device"
        path.mkdir(parents=True)
        (path / "vendor").write_text(vendor, encoding="ascii")
    payload = build_rerank_portability_inventory(
        _status(None, platform="linux"),
        machine="x86_64",
        linux_drm_root=tmp_path,
    )

    assert _backends(payload) == {"cpu", "openvino", "rocm"}
    rocm = next(item for item in payload["candidates"] if item["backend"] == "rocm")
    assert rocm["maturity"] == "experimental"


def test_unknown_gpu_does_not_trigger_a_guessed_vendor_runtime() -> None:
    payload = build_rerank_portability_inventory(
        _status("Example Virtual Display Adapter", platform="win32"),
        machine="AMD64",
    )

    assert payload["devices"][0]["vendor"] == "unknown"
    assert _backends(payload) == {"cpu"}


def test_inventory_keeps_downloads_local_and_approval_based() -> None:
    payload = build_rerank_portability_inventory(
        _status("Intel Arc A770", platform="win32"),
        machine="AMD64",
    )

    assert payload["policy"] == {
        "activation": "fastest-qualified-profile",
        "downloads": "explicit-approval-required",
        "receipt_export": "local-opt-in",
        "telemetry": "disabled",
    }
    assert all(candidate["model_bound"] is True for candidate in payload["candidates"])
