"""Resolve execution-profile changes before update builds or activates a candidate."""
from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

from daecore import term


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


    def models_refusal(self, *, skip_models: bool) -> str | None:
        """Explain whether the command may skip model proof for this selection."""
        if skip_models and (
            self.accelerator_pending or self.profile_state_pending or self.embedding_execution_change
        ):
            return (
                '--skip-models cannot be used while the execution profile or its '
                'persisted state is changing; candidate model probes are an '
                'activation prerequisite'
            )
        return None


def inspect_execution(pre_python: str, current_rt: Path | None) -> ExecutionUpdate | int:
    """Resolve and prove the requested execution profile before choosing a candidate."""
    from daecore import exit_codes
    from daecore.daemon import (
        embedding_transition,
    )
    from daecore.inference import profile as execution_profile
    from daecore.inference.accelerator import (
        runtime_install_plan,
        verify_runtime_provider,
    )

    profile_view = execution_profile.load_state()
    profile_record = profile_view.record
    profile_suspect = execution_profile.effective_suspect(execution_profile.active_profile()) is not None
    profile_activation_unproven = not execution_profile.activation_proven()
    try:
        (
            target_profile, requested_mode, requested_source, _,
        ) = execution_profile.select_update_target(None, profile_record, pre_python)
    except execution_profile.ProfileNotSupported as exc:
        term.step(
            'fail',
            'Accelerator override is not supported on this machine',
            detail=f'{exc}; the active runtime is unchanged',
            stream=sys.stderr,
        )
        term.fix_hint(
            f"daecore setup --accelerator <{'|'.join(exc.supported_modes)}>",
            stream=sys.stderr,
        )
        term.summary('Update request refused', ok=False, stream=sys.stderr)
        return exit_codes.USAGE
    except RuntimeError as exc:
        term.step(
            'fail',
            'Current accelerator could not be verified',
            detail=f'{exc}; the active runtime is unchanged',
            stream=sys.stderr,
        )
        term.fix_hint('daecore setup --accelerator <auto|cpu>', stream=sys.stderr)
        return exit_codes.FAILED
    target_accelerator_mode = target_profile.mode
    target_runtime_plan = runtime_install_plan(target_accelerator_mode)
    accelerator_satisfied, _accelerator_detail = verify_runtime_provider(
        target_runtime_plan,
        python_executable=pre_python,
    )
    accelerator_pending = not accelerator_satisfied
    # The record must exist and name the target profile; anything else is
    # state drift the candidate transaction converges under its own fence.
    profile_state_pending = embedding_transition.profile_record_needs_rewrite(
        profile_record,
        target_profile=target_profile,
        requested_mode=requested_mode,
        requested_source=requested_source,
        current_runtime=current_rt,
        runtime_version=target_runtime_plan.runtime_version,
        runtime_distribution=execution_profile.distribution_for_mode(
            target_profile.mode,
        ),
        profile_suspect=profile_suspect,
    )
    # This is a read-only currency probe. The candidate's own planner repairs
    # missing execution stamps or changed embedding identity under its fence.
    try:
        served_embedding = embedding_transition.index_embedding_identity()
    except embedding_transition.ConfigUnavailableError as exc:
        term.step(
            'fail',
            'Configuration could not be loaded',
            detail=(
                f'{exc}; the update cannot prove embedding compatibility for '
                'the served index. Candidate convergence needs the same '
                'configuration. Fix the configuration '
                '(`daecore doctor`), then re-run `daecore update`'
            ),
            stream=sys.stderr,
        )
        return exit_codes.FAILED
    embedding_execution_change = embedding_transition.embedding_transition_required(
        served_embedding, target_profile,
    )
    return ExecutionUpdate(
        accelerator_mode=target_accelerator_mode, requested_mode=requested_mode,
        requested_source=requested_source, accelerator_pending=accelerator_pending,
        profile_state_pending=profile_state_pending, embedding_execution_change=embedding_execution_change,
        activation_unproven=profile_activation_unproven,
    )
