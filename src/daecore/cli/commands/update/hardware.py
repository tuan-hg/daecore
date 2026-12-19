"""Which device the updated runtime will use, and whether the installed one still has to change for it."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from daecore.cli.commands.update.screen import refuse, stop

if TYPE_CHECKING:
    from daecore.daemon.profile_setup import GpuTiming


@dataclass(frozen=True)
class ExecutionUpdate:
    """Profile selection and the reasons its installed proof needs renewal."""

    accelerator_mode: str
    requested_mode: str
    requested_source: str
    accelerator_pending: bool
    profile_state_pending: bool
    embedding_execution_change: bool
    activation_unproven: bool
    measured_auto: bool
    timing: GpuTiming | None

    @property
    def settled(self) -> bool:
        """Whether the installed runtime, its record and the index all match the selected device."""
        return not (self.accelerator_pending or self.profile_state_pending or self.embedding_execution_change)


def inspect_execution(python: str, current: Path | None, *, replacing: bool = False) -> ExecutionUpdate:
    """Resolve and prove the requested execution profile before choosing a candidate.

    ``replacing`` says the runtime changes anyway, so a device chosen by an earlier timing is proved again in it.
    """
    from daecore.daemon import embedding_transition
    from daecore.inference import profile
    from daecore.inference.accelerator import runtime_install_plan, verify_runtime_provider

    record = profile.load_state().record
    suspect = profile.effective_suspect(profile.active_profile()) is not None
    unproven = not profile.activation_proven()
    target, requested_mode, requested_source = _recorded_choice(record, python)
    timing, hardware = None, None
    # A missing record still adopts the active runtime once. An explicit request for
    # auto follows the same timing as the default, without forcing setup's re-check.
    if record is not None and requested_mode == 'auto':
        hardware = _gpu_to_measure()
    if hardware is not None:
        target, timing = _measured_choice(hardware)
    runtime_plan = runtime_install_plan(target.mode)
    supported, _detail = verify_runtime_provider(runtime_plan, python_executable=python)
    if hardware is not None and timing is None and (not supported or replacing or unproven):
        timing = _earlier_gpu_win(target, hardware)
    # The record must exist and name the target profile; anything else is
    # state drift the candidate transaction converges under its own fence.
    stale_record = embedding_transition.profile_record_needs_rewrite(
        record,
        target_profile=target,
        requested_mode=requested_mode,
        requested_source=requested_source,
        current_runtime=current,
        runtime_version=runtime_plan.runtime_version,
        runtime_distribution=profile.distribution_for_mode(target.mode),
        profile_suspect=suspect,
    )
    return ExecutionUpdate(
        accelerator_mode=target.mode, requested_mode=requested_mode, requested_source=requested_source,
        accelerator_pending=not supported, profile_state_pending=stale_record,
        embedding_execution_change=embedding_transition.embedding_transition_required(_served_embedding(), target),
        activation_unproven=unproven, measured_auto=hardware is not None, timing=timing,
    )


def _recorded_choice(record, python: str):
    """The profile the recorded choice selects today, with the mode asked for and who asked."""
    from daecore.inference import profile

    try:
        target, requested_mode, requested_source, _reason = profile.select_update_target(None, record, python)
    except profile.ProfileNotSupported as exc:
        refuse('Accelerator override is not supported on this machine', f'{exc}; the active runtime is unchanged',
               hint=f"daecore setup --accelerator <{'|'.join(exc.supported_modes)}>")
    except RuntimeError as exc:
        stop('Current accelerator could not be verified', f'{exc}; the active runtime is unchanged',
             fix='daecore setup --accelerator <auto|cpu>')
    return target, requested_mode, requested_source


def _gpu_to_measure():
    """This device, when automatic choice could pick its GPU, else ``None``."""
    from daecore.inference import profile

    hardware = profile.probe_hardware()
    return None if profile.resolve_auto(hardware).profile.mode == 'cpu' else hardware


def _measured_choice(hardware):
    """The profile a stored timing selects, and the timing still to make when none applies."""
    from daecore.daemon.profile_setup import GpuTiming
    from daecore.inference import profile

    resolution = profile.resolve_requested('auto', hardware)
    timing = GpuTiming(resolution.profile, hardware, optional=True) if resolution.needs_timing else None
    return resolution.profile, timing


def _earlier_gpu_win(target, hardware) -> GpuTiming | None:
    """An earlier timing the GPU won, for a runtime that has to prove that GPU again.

    A matching timing also survives a rollback, a repair or a change of software release. The new provider is
    verified before the update commits to it, and a refusal can still keep the CPU.
    """
    from daecore.daemon.profile_setup import GpuTiming
    from daecore.inference import profile

    if target.mode == 'cpu':
        return None
    check = profile.load_speed_check()
    if check is None or check.outcome != 'gpu' or not check.describes(target, hardware):
        return None
    return GpuTiming(target, hardware, optional=True, cached=check)


def _served_embedding():
    """What embedded the served index. Only read here: the candidate repairs it under its own fence."""
    from daecore.daemon import embedding_transition

    try:
        return embedding_transition.index_embedding_identity()
    except embedding_transition.ConfigUnavailableError as exc:
        stop(
            'Configuration could not be loaded',
            f'{exc}; the update cannot prove embedding compatibility for '
            'the served index. Candidate convergence needs the same '
            'configuration. Fix the configuration '
            '(`daecore doctor`), then re-run `daecore update`',
        )


__all__ = ['ExecutionUpdate', 'inspect_execution']
