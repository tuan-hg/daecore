"""What this update has to change, read once under the update lock before anything is installed."""
from __future__ import annotations

from dataclasses import dataclass

from daecore.cli.commands.update import hardware, installed_runtime
from daecore.cli.commands.update.packages import LocalTree, PublishedRelease, planned_packages
from daecore.cli.commands.update.plan import UpdatePlan
from daecore.cli.commands.update.surfaces import InstalledSurfaces, inspect_surfaces
from daecore.package_install import runtime_executable


@dataclass(frozen=True)
class UpdateNeeds:
    """The packages this update installs, and each reason the installation is not finished with them.

    ``damage`` says why the installed runtime cannot be trusted although its packages are the right ones.
    """

    plan: UpdatePlan
    packages: PublishedRelease | LocalTree
    installed: InstalledSurfaces
    execution: hardware.ExecutionUpdate
    packages_current: bool
    damage: str | None

    @property
    def new_runtime(self) -> bool:
        """Whether the update has to go through another runtime, or the same one under a new record."""
        return not self.packages_current or self.repairs or not self.execution.settled

    @property
    def repairs(self) -> bool:
        return self.damage is not None

    @property
    def keeps_packages(self) -> bool:
        """Whether only the device changes, so the installed packages and their receipt must stay exactly as they are.

        A plain update can be current on a local build with the same version as a published release. Changing
        its provider must not silently replace those bytes or their source receipt.
        """
        execution = self.execution
        return bool(self.installed.runtime and self.packages_current and not self.repairs and not self.packages.is_local
                    and execution.measured_auto and (execution.timing or execution.accelerator_pending))

    @property
    def change(self) -> str:
        """The first change that applies, in the words the progress shows."""
        if not self.packages_current:
            return 'code update required'
        if self.repairs:
            return f'installed files need repair · {self.damage}'
        execution = self.execution
        if execution.timing and not execution.timing.cached:
            return 'checking whether searches run faster on the GPU'
        if execution.accelerator_pending:
            return 'hardware support needs updating'
        if execution.embedding_execution_change:
            return 'the search index needs rebuilding'
        if execution.profile_state_pending:
            return 'the recorded hardware setup needs updating'
        return 'agent connections or stored data need updating'


def inspect_needs(plan: UpdatePlan) -> UpdateNeeds:
    """Compare the planned packages, the device and every surface with the installation that serves requests."""
    from daecore.config import load_authority, resolve_setting
    from daecore.daemon import runtime
    from daecore.inference.memory_budget import pin_gpu_reserve_mb

    pin_gpu_reserve_mb(resolve_setting(load_authority('ordinary').raw, 'resources.gpu_reserve_mb'))
    current = runtime.current_target()
    serving = current if current is not None else plan.venv_root
    version = installed_runtime.installed_version(serving)
    packages = planned_packages(plan, version)
    packages_current = not plan.repair_relay and packages.installed_in(current)
    damage = _damage(serving) if packages_current else None
    execution = hardware.inspect_execution(
        str(runtime_executable(serving, 'python')), current, replacing=not packages_current or damage is not None)
    if packages_current and damage is None and execution.activation_unproven:
        damage = 'execution profile has no completed provider-and-model proof'
    return UpdateNeeds(
        plan=plan, packages=packages, execution=execution, packages_current=packages_current, damage=damage,
        installed=inspect_surfaces(current, str(runtime_executable(serving, 'daecore')), version,
                                   keeps_runtime=packages_current),
    )


def _damage(runtime_dir) -> str | None:
    from daecore.daemon import candidate_checks

    try:
        candidate_checks.validate_runtime_candidate(runtime_dir)
    except RuntimeError as exc:
        return str(exc)
    return None


__all__ = ['UpdateNeeds', 'inspect_needs']
