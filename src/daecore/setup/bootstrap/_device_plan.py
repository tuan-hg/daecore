"""The device that one setup runs the models on, and whether its memory holds them."""
from __future__ import annotations

import sys

from daecore import term
from daecore.setup.bootstrap._acceleration import current_runtime
from daecore.setup.bootstrap.types import AcceleratorInstallPlan, SetupRefused


def resolve_device() -> AcceleratorInstallPlan:
    """Resolve the execution profile this installation will establish.

    Release rules over one hardware snapshot, and for ``auto`` the GPU timing
    setup stored; no timing and no competing-runtime downloads at plan time. A
    GPU route still untimed on this device is an activation that may keep the
    CPU instead. A resolution failure degrades to the CPU floor with a visible
    note, because acceleration must never turn an otherwise valid installation
    into no installation, while an EXPLICIT unsupported override is refused.
    """
    from daecore.inference import profile

    hardware, request = None, ('auto', 'auto')
    try:
        hardware = profile.probe_hardware()
        recorded = profile.load_state_strict()
        if _was_chosen(recorded):
            selected, *request, reason = profile.select_update_target(None, recorded, sys.executable)
            resolution = profile.Resolution(selected, reason)
        else:
            resolution = profile.resolve_requested('auto', hardware)
    except profile.ProfileNotSupported as exc:
        return AcceleratorInstallPlan('refused', notice=str(exc), hardware=hardware)
    except Exception as exc:  # noqa: BLE001 - degrade to the visible floor
        floor, reason = profile.FLOOR_PROFILE, term.reason(exc)
        return AcceleratorInstallPlan(
            'unfinished', profile_id=floor.profile_id, mode=floor.mode, label=floor.label, hardware=hardware,
            selection_reason=f'resolution failed ({reason})',
            notice=f'execution-profile resolution failed ({reason}); installing on CPU',
        )
    return _planned(resolution, request, hardware)


def _was_chosen(recorded) -> bool:
    """Whether a person chose the recorded mode and it finished. ``auto`` chosen with ``--accelerator auto`` keeps
    following its timing."""
    if recorded is None or recorded.requested_mode == 'auto':
        return False
    return (recorded.requested_source, recorded.pending, recorded.acceleration_unfinished,
            recorded.verification.get('result')) == ('explicit', None, None, 'pass')


def _planned(resolution, request, hardware) -> AcceleratorInstallPlan:
    from daecore.inference.profile import FLOOR_PROFILE

    selected, timed = resolution.profile, resolution.needs_timing
    installed = _is_installed(selected.mode)
    if timed:
        outlook = 'setup times it against the CPU and keeps it only if searches run clearly faster'
    elif installed:
        outlook = 'the current runtime already serves it'
    else:
        kind = 'a matching' if selected.mode == 'cpu' else 'an accelerated'
        outlook = f'{kind} runtime will be installed and verified'
    requested_mode, requested_source = request
    return AcceleratorInstallPlan(
        'record' if installed and not timed else 'activate', requested_mode, requested_source,
        profile_id=selected.profile_id, mode=selected.mode, label=selected.label, hardware=hardware,
        selection_reason=resolution.reason, notice=f'{selected.label} profile ({resolution.reason}); {outlook}',
        alternate_profile_id=FLOOR_PROFILE.profile_id if timed else None, installed=installed,
    )


def _is_installed(mode: str) -> bool:
    """Whether the runtime that serves now holds what ``mode`` runs on."""
    from daecore.inference.accelerator import runtime_install_plan, verify_runtime_provider
    from daecore.package_install import runtime_executable

    target = current_runtime()
    return target is not None and verify_runtime_provider(
        runtime_install_plan(mode), python_executable=str(runtime_executable(target, 'python')))[0]


def measure_memory(config, device: AcceleratorInstallPlan):
    """What the planned profile's models need in memory beside this device, or ``None`` when unknown."""
    from daecore.inference import profile
    from daecore.inference.model_preparation import processor_memory_need

    planned = None
    if device.action != 'unfinished' and device.profile_id:
        planned = profile.get_profile(device.profile_id)
    try:
        return processor_memory_need(config, planned or profile.FLOOR_PROFILE)
    except Exception:  # noqa: BLE001 - a reading that fails is no reason to refuse a device
        return None


def check_memory(need) -> None:
    """Compare what the models need in memory with this device, before any
    download. A device whose installed memory is below the models' own need
    is refused: no wait can help it. Free memory that is low right now is a
    warning only, because the model check waits for memory. ``need`` is
    ``None`` when the planned profile keeps both models off the processor or
    the device could not be read."""
    if need is None:
        return
    needed = term.format_bytes(need.needed_bytes)
    if need.device_too_small:
        raise SetupRefused(
            "This device does not have enough memory for Daecore's models",
            f'the models need about {needed} and this device has {term.format_bytes(need.installed_bytes)}')
    if need.low_now:
        term.step(
            'warn', 'Free memory is low for the model check', stream=sys.stdout,
            detail=f'the models need about {needed} and {term.format_bytes(need.free_bytes)} is free now; '
                   'setup waits for memory at the check',
            fix='close other programs that use memory',
        )


__all__ = ['check_memory', 'measure_memory', 'resolve_device']
