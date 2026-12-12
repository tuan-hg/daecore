"""Simulated devices and the GPU timings that setup and update record."""
from dataclasses import replace

from daecore.inference import profile
from daecore.inference.hardware import GpuHardware


def simulate_timing_device(monkeypatch, current):
    """Read the device again at each probe so a test can change it mid-update."""
    resolve_requested = profile.resolve_requested

    def resolve_on_device(requested_mode, hardware=None):
        # Planning supplies a snapshot. The candidate asks for a fresh one.
        return resolve_requested(requested_mode, current() if hardware is None else hardware)

    def detect_gpu():
        device = current()
        return GpuHardware(device.gpu_detected, device.gpu_detail, device.gpu_driver)

    monkeypatch.setattr(profile, 'probe_hardware', current)
    monkeypatch.setattr(profile, 'resolve_requested', resolve_on_device)
    monkeypatch.setattr('daecore.inference.hardware.detect_gpu_hardware', detect_gpu)


def gpu_timing(outcome='cpu', kept='cpu', *, gpu='vulkan.r1', adapter=None, driver=None, **fields):
    """Setup's timing of the ``gpu`` profile against the CPU; ``fields`` replace any other part of it."""
    timed = profile.get_profile(gpu)
    check = profile.SpeedCheck(
        mode=timed.mode, profile=gpu, runtime=profile.gpu_runtime_identity(timed.mode), adapter=adapter,
        driver=driver, outcome=outcome, kept=kept, reason=f'measured {outcome}',
        measured_at='2026-12-10T09:00:00+00:00')
    return replace(check, **fields)
