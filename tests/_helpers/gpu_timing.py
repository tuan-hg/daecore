"""A stored GPU timing as `daecore setup` writes it, for tests of what reads it."""
from dataclasses import replace

from daecore.inference import profile


def gpu_timing(outcome='cpu', kept='cpu', *, gpu='vulkan.r1', adapter=None, driver=None, **fields):
    """Setup's timing of the ``gpu`` profile against the CPU; ``fields`` replace any other part of it."""
    timed = profile.get_profile(gpu)
    check = profile.SpeedCheck(
        mode=timed.mode, profile=gpu, runtime=profile.gpu_runtime_identity(timed.mode), adapter=adapter,
        driver=driver, outcome=outcome, kept=kept, reason=f'measured {outcome}',
        measured_at='2026-12-10T09:00:00+00:00')
    return replace(check, **fields)
