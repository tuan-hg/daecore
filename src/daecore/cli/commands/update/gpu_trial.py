"""Time the GPU against the CPU when automatic choice needs it, before the rest of the update."""
from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

from daecore import term
from daecore.cli.commands.update import activate, hardware
from daecore.cli.commands.update.screen import stop
from daecore.package_install import runtime_executable

if TYPE_CHECKING:
    from daecore.cli.commands.update.needs import UpdateNeeds


def settle_timing(needs: UpdateNeeds, update_lock, flow) -> int | None:
    """Settle which device automatic choice uses.

    The answer is the update's exit code when the GPU's runtime now serves, or ``None`` when the installed
    runtime stays and the rest of the update is still to do.
    """
    installed, execution = needs.installed, needs.execution
    if not needs.packages_current or needs.repairs or execution.accelerator_pending or installed.runtime is None:
        return activate.try_gpu(needs, update_lock, flow)
    # Only a verified runtime of this release can time in place. Never change its packages.
    try:
        execution.timing.measure(str(runtime_executable(installed.runtime, 'python')), flow)
    except (OSError, ValueError, RuntimeError) as exc:
        stop('The GPU could not be timed', term.reason(exc))
    return None


def with_timed_device(needs: UpdateNeeds) -> UpdateNeeds:
    """``needs`` with the device the settled timing selected, read again so nothing acts on an older answer."""
    runtime_dir = needs.installed.runtime
    python = runtime_executable(runtime_dir or needs.plan.venv_root, 'python')
    execution = hardware.inspect_execution(str(python), runtime_dir)
    selected = needs.execution.timing.selected_mode
    if not execution.measured_auto or execution.timing or execution.accelerator_mode != selected:
        stop('GPU timing changed during the update', fix='daecore update')
    return replace(needs, execution=execution)


__all__ = ['settle_timing', 'with_timed_device']
