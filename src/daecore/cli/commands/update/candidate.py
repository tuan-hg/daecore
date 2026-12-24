"""The request that asks the activation for the runtime an update needs."""
from __future__ import annotations

import sys
from contextlib import ExitStack
from dataclasses import dataclass
from typing import TYPE_CHECKING

from daecore import term
from daecore.cli.commands.update import installed_runtime
from daecore.cli.commands.update.screen import stop
from daecore.daemon import runtime_change
from daecore.package_install import runtime_executable

if TYPE_CHECKING:
    from daecore.cli.commands.update.needs import UpdateNeeds
    from daecore.daemon.activation import UpdateActivationRequest


@dataclass(frozen=True)
class Candidate:
    """The runtime to change to, and whether the service stays stopped afterwards."""

    request: UpdateActivationRequest
    kept_stopped: bool


def prepare_candidate(needs: UpdateNeeds, flow, resources: ExitStack) -> Candidate:
    """Name the runtime and describe the move to it. ``resources`` holds what the move reads until it ends."""
    stopped = installed_runtime.kept_stopped()
    build = _same_packages if needs.keeps_packages else _planned_packages
    return Candidate(build(needs, flow, resources, restart=not stopped), stopped)


def _same_packages(needs: UpdateNeeds, flow, resources: ExitStack, *, restart: bool) -> UpdateActivationRequest:
    """Only the device changes: copy the installed packages and their receipt beside the new provider."""
    from daecore.daemon.profile_setup import DeviceChoice, same_release_request

    execution = needs.execution
    device = DeviceChoice(execution.accelerator_mode, execution.requested_mode, execution.requested_source)
    try:
        return resources.enter_context(same_release_request(
            needs.installed.runtime, device, restart_daemon=restart,
            before_journal=execution.timing.candidate_check(flow) if execution.timing else None,
        ))
    except (OSError, ValueError, RuntimeError) as exc:
        stop('Verifying the installed package', term.reason(exc))


def _planned_packages(needs: UpdateNeeds, flow, _resources: ExitStack, *, restart: bool) -> UpdateActivationRequest:
    from daecore.daemon import activation, runtime_install
    from daecore.daemon.update import state as update_state

    packages, execution = needs.packages, needs.execution
    name = _runtime_name(needs)
    term.step('info', 'Checking the installation', stream=sys.stdout)
    root = runtime_install.default_runtime_root()
    receipt = packages.receipt(root / f'daecore-{name}', replaces=needs.installed.runtime)
    return activation.UpdateActivationRequest(
        target_version=name,
        candidate_version=packages.version,
        requirement_version=packages.requirement,
        runtime_root=root,
        requested_mode=execution.requested_mode,
        requested_source=execution.requested_source,
        restart_daemon=restart,
        predecessor_exe=needs.installed.executable,
        new_update_state=update_state.update_state_payload(receipt),
        pip_install=packages.install,
        wheels=packages.wheels,
        # Ask the candidate to resolve the measured choice again on its own hardware.
        # The request remains auto, including when the user asked for auto explicitly.
        explicit_accelerator=execution.measured_auto,
        before_journal=execution.timing.candidate_check(flow) if execution.timing else None,
    )


def _runtime_name(needs: UpdateNeeds) -> str:
    """The new runtime's directory: the one the handover built, or a sibling for a trial, a repair or a device.

    A provider switch or same-version repair must land beside the active directory. The suffix names that
    directory only, never a published distribution, so the installer still receives the real version.
    """
    name, execution = needs.plan.runtime_name, needs.execution
    if not (execution.timing or needs.repairs or _device_needs_sibling(needs)):
        return name
    try:
        name, notes = runtime_change.flavored_candidate(
            name, execution.accelerator_mode, current_runtime=needs.installed.runtime)
    except (OSError, RuntimeError) as exc:
        stop('Could not prepare the installation', str(exc))
    for level, label, detail in notes:
        term.step(level, label, detail=detail, stream=sys.stdout)
    return name


def _device_needs_sibling(needs: UpdateNeeds) -> bool:
    execution, built = needs.execution, needs.plan.venv_root
    if not execution.accelerator_pending:
        return False
    if (not execution.measured_auto or execution.accelerator_mode != 'cpu' or needs.packages_current
            or built == needs.installed.runtime):
        return True
    # A GPU predecessor may fail the CPU check while the handover's base is already correct.
    from daecore.inference.accelerator import runtime_install_plan, verify_runtime_provider

    return not verify_runtime_provider(
        runtime_install_plan('cpu'), python_executable=str(runtime_executable(built, 'python')),
    )[0]


__all__ = ['Candidate', 'prepare_candidate']
