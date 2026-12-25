"""Apply and verify the install plan's resolved execution profile."""
from __future__ import annotations

import sys
from dataclasses import replace

from daecore.time_utils import utc_now


def after_runtime_switch(plan):
    """Allow an accelerator to move the app only if the reviewed connection stays identical."""
    from daecore.daemon import runtime

    if plan is None or plan.relay is None:
        return plan
    selected = runtime.selected_native_relay()
    if selected is not None and replace(plan.relay, runtime=selected.runtime) == selected:
        return replace(plan, relay=selected)
    # Normal preimage validation will report a mismatch under the setup lock.
    return plan


def _repair(plan) -> str:
    # Repeating the request this plan resolved is the exact repair.
    return f'daecore setup --accelerator {plan.requested_mode}'


def _record(plan, profile, *, reason: str, unfinished: dict | None = None) -> str | None:
    from daecore.inference import profile as execution_profile
    from daecore.inference.hardware import inspect_runtime_identity

    repair = _repair(plan)
    try:
        from daecore.daemon.runtime import current_target

        target = current_target()
        try:
            realized_mode, runtime_version = inspect_runtime_identity(sys.executable)
        except Exception as exc:  # noqa: BLE001 - unfinished state stays honest
            if unfinished is None:
                return (
                    f'active ONNX runtime could not be verified ({exc}); '
                    f'run `{repair}`'
                )
            runtime_version = 'unverified'
        else:
            if realized_mode != profile.mode:
                return (
                    f'active runtime realizes {realized_mode!r}, not the '
                    f'resolved {profile.mode!r} profile; run '
                    f'`{repair}`'
                )
        execution_profile.write_activation(
            requested_mode=plan.requested_mode,
            requested_source=plan.requested_source,
            profile=profile,
            runtime_target=str(target) if target is not None else None,
            onnx_runtime_version=runtime_version,
            selection_reason=reason,
            verification_detail=(
                'install recorded the resolved profile'
                if unfinished is None
                else 'accelerated setup did not complete; safe profile retained'
            ),
            acceleration_unfinished=unfinished,
        )
    except Exception as exc:  # noqa: BLE001 - the note carries the repair
        return (
            f'execution-profile record was not written ({exc}); run '
            f'`{repair}`'
        )
    return None


def _unfinished_note(reason: str) -> str:
    from daecore.setup.bootstrap.words import serving_device

    return f'{reason}; searches use the {serving_device()}'


def record_unfinished(plan, reason: str) -> str | None:
    """Record that ``plan``'s acceleration did not finish and the installation
    kept its safe profile. Returns the unfinished note, with any error from
    writing the record."""

    from daecore.inference import profile as execution_profile

    current = execution_profile.active_profile()
    safe_profile = (
        current.profile
        if current.provenance == 'record'
        else execution_profile.FLOOR_PROFILE
    )
    record_error = _record(
        plan,
        safe_profile,
        reason=plan.selection_reason,
        unfinished={
            'profile': plan.profile_id,
            'reason': reason[:500],
            'repair': _repair(plan),
            'recorded_at': utc_now().isoformat(),
        },
    )
    note = _unfinished_note(reason)
    return note if record_error is None else f'{note}; {record_error}'


def apply_plan(plan, *, defer_unfinished: list[str] | None = None) -> str | None:
    """Establish the resolved execution profile; ``None`` on success.

    A non-``None`` return says why the device did not change and what searches
    use instead: the core installation continues on the CPU floor, the profile
    record carries the resolved-but-unfinished target with its one exact repair
    command, and the install verdict reports partial rather than ready. Never
    raises and never fails the install.

    A setup reads any profile record as models that passed their check. A
    caller that still has to check the models on the safe profile therefore
    passes ``defer_unfinished``: it collects an unfinished outcome's reason
    instead of writing its record, and the caller writes it with
    :func:`record_unfinished` once the models pass.
    """
    from daecore.inference import profile as execution_profile

    if plan.action not in ('record', 'activate', 'unfinished'):
        return None

    def _unfinished(reason: str) -> str | None:
        if defer_unfinished is None:
            return record_unfinished(plan, reason)
        defer_unfinished.append(reason)
        return _unfinished_note(reason)

    if plan.action == 'record':
        profile = execution_profile.get_profile(plan.profile_id)
        if profile is None:
            return (
                f'resolved profile {plan.profile_id!r} is not registered; run '
                f'`{_repair(plan)}`'
            )
        if plan.requested_mode == 'auto':
            # A GPU timing can stop matching while the plan waits for approval, as after a driver update.
            now = execution_profile.resolve_requested('auto', execution_profile.probe_hardware())
            if now.needs_timing or now.profile.profile_id != plan.profile_id:
                return _unfinished('the GPU timing no longer matches this device')
        return _record(plan, profile, reason=plan.selection_reason)

    if plan.action == 'unfinished':
        return _unfinished(plan.notice or 'execution-profile resolution failed')

    before = execution_profile.active_profile().profile
    problem = _change_device(plan)
    if problem is None:
        return None if plan_settled(plan) else _unfinished('the chosen device did not become active')
    if not plan_settled(plan):
        return _unfinished(problem)
    if execution_profile.active_profile().profile == before:
        return _unfinished_note(problem)  # As when the failed change put an earlier record of this device back.
    return f'{problem}; the device changed, but its setup did not finish'


def _change_device(plan) -> str | None:
    """Change to the device the plan resolved, showing each step on Setup's screen. Returns why that stopped."""
    from daecore import term
    from daecore.daemon.profile_setup import change_device
    from daecore.operations.contract import Initiator
    from daecore.operations.runtime import operation_scope, yield_operation_admission

    try:
        with (yield_operation_admission(), operation_scope('daecore.cli.setup.accelerator', initiator=Initiator.CLI),
              term.lifecycle(None, stream=sys.stdout) as flow):
            try:
                change_device(plan.requested_mode, flow, expected_profile=plan.profile_id,
                              requested_source=plan.requested_source)
            finally:
                # Setup's own row says how it ended.
                flow.hand_over()
    except (OSError, RuntimeError, ValueError) as exc:
        return term.reason(exc)
    return None


def current_runtime():
    """The runtime ``current`` names now, so setup can tell whether applying a plan changed it."""
    from daecore.daemon.runtime import current_target

    return current_target()


def plan_settled(plan) -> bool:
    """Whether the profile ``plan`` resolved, or the CPU its GPU timing chose instead, is active and verified."""
    from daecore.inference import profile as execution_profile

    settled = execution_profile.active_profile()
    if settled.profile.profile_id == plan.alternate_profile_id != plan.profile_id:
        # The CPU counts only once a timing chose it: a CPU record from before this attempt proves nothing.
        now = execution_profile.resolve_requested(plan.requested_mode, execution_profile.probe_hardware())
        if now.needs_timing or now.profile.profile_id != plan.alternate_profile_id:
            return False
    return bool(
        settled.provenance == 'record'
        and settled.profile.profile_id in {plan.profile_id, plan.alternate_profile_id} - {None}
        and settled.record is not None
        and settled.record.pending is None
        and settled.record.acceleration_unfinished is None
        and settled.record.verification.get('result') == 'pass'
    )
