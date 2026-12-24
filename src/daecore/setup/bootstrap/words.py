"""What Setup calls each of its steps, the device that searches run on, and what it downloads."""
from __future__ import annotations

from dataclasses import dataclass

from daecore.term import format_bytes


@dataclass(frozen=True)
class Step:
    """One step's words: its name in a list, what it does while it runs, and what it has done."""

    name: str
    running: str
    done: str


STEPS = {
    'filesystem': Step('Storage', 'Preparing local storage', 'Storage ready'),
    'models': Step('Models', 'Checking the models', 'Models ready'),
    'setup': Step('Agent connections', 'Connecting your agents', 'Agents connected'),
    'refresh': Step('Workspace indexes', 'Indexing your workspaces', 'Workspaces indexed'),
    'native-memory': Step('Agent memory', 'Copying agent memory', 'Agent memory copied'),
    'acceleration': Step('Search device', 'Choosing how searches run', 'Search device chosen'),
    'daemon+mcp': Step('Daecore service', 'Starting Daecore', 'Daecore running'),
    'doctor': Step('Final check', 'Checking everything', 'Everything checked'),
}


def step_name(name: str) -> str:
    return STEPS[name].name if name in STEPS else name


def finished(name: str) -> str:
    """A step that succeeded, in the past tense. The device that searches use is named, because a timing chose it."""
    if name == 'acceleration':
        return f'Search uses the {serving_device()}'
    return STEPS[name].done if name in STEPS else name


_GPUS = {'nvidia': 'NVIDIA GPU', 'amd': 'AMD GPU', 'intel': 'Intel GPU', 'apple': 'Apple GPU'}


def _gpu(hardware) -> str:
    return _GPUS.get(getattr(hardware, 'gpu_vendor', None), 'GPU')


def serving_device() -> str:
    """The device that searches run on now, which can be the CPU whatever the plan named."""
    from daecore.inference.profile import active_profile, probe_hardware

    try:
        mode = active_profile().profile.mode
        return 'CPU' if mode == 'cpu' else _gpu(probe_hardware())
    except (OSError, ValueError):
        return 'CPU'


def planned_device(plan) -> tuple[str, str | None]:
    """The device that ``plan`` names for searches, and why or through what."""
    if plan.mode is None:
        return 'Skipped', None
    if plan.alternate_profile_id is not None:
        return f'{_gpu(plan.hardware)} or CPU, whichever proves faster', plan.label
    device = 'CPU' if plan.mode == 'cpu' else _gpu(plan.hardware)
    if plan.requested_source == 'explicit' and plan.requested_mode != 'auto':
        return device, 'your choice'
    if plan.action == 'unfinished':
        return device, 'the graphics card could not be checked'
    return device, _measured() or _missing(plan.hardware)


def _missing(hardware) -> str:
    return 'no supported graphics card' if getattr(hardware, 'gpu_detected', False) else 'no graphics card found'


def _measured() -> str | None:
    """What the last timing on this device found."""
    from daecore.inference.profile import load_speed_check

    check = load_speed_check()
    if check is None:
        return None
    if check.outcome == 'gpu' and check.reranker and check.reranker.get('gpu_ms'):
        return f'{check.reranker["cpu_ms"] / check.reranker["gpu_ms"]:.1f} times faster than the CPU'
    return {'cpu': 'the graphics card was not clearly faster',
            'refused': "the graphics card's driver cannot run the models"}.get(check.outcome, 'the graphics card could not be timed')


@dataclass(frozen=True)
class Downloads:
    """What a setup still has to download, in bytes."""

    models: int = 0
    gpu: int = 0
    # The GPU files are a trial: a timing can keep the CPU.
    trial: bool = False

    def row(self) -> tuple[str, str] | None:
        """The total and what it is for, or ``None`` when everything is here."""
        parts = ['the models'] if self.models else []
        if self.gpu:
            parts.append('files to try your GPU' if self.trial else 'files for your GPU')
        return (f'About {format_bytes(self.models + self.gpu)}', ', and '.join(parts)) if parts else None


def planned_downloads(config, accelerator) -> Downloads:
    """What this setup will download, read from what is already on this device."""
    from daecore.inference.model_preparation import preparation_plan
    from daecore.package_install import overlay_download_bytes

    try:
        models = preparation_plan(config).known_download_bytes
    except (OSError, RuntimeError, ValueError):
        models = 0
    installs = accelerator.action == 'activate' and not accelerator.installed and accelerator.mode not in {None, 'cpu'}
    return Downloads(models, overlay_download_bytes(accelerator.mode) if installs else 0,
                     trial=accelerator.alternate_profile_id is not None)


__all__ = ['STEPS', 'Downloads', 'Step', 'finished', 'planned_device', 'planned_downloads', 'serving_device', 'step_name']
