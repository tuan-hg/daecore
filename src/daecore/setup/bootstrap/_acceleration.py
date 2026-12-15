"""Apply and verify the install plan's resolved execution profile."""
from __future__ import annotations

import sys
from dataclasses import replace

from daecore.time_utils import utc_now


def after_runtime_switch(plan):
    """Allow an accelerator to move the app only if the reviewed connection stays identical."""
    from daecore.daemon import runtime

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


def _unfinished_note(plan, reason: str) -> str:
    return (
        f'acceleration unfinished: {reason}; the installation kept its '
        f'safe active profile. Repair: `{_repair(plan)}`'
    )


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
    note = _unfinished_note(plan, reason)
    return note if record_error is None else f'{note}; {record_error}'


def apply_plan(plan, *, defer_unfinished: list[str] | None = None) -> str | None:
    """Establish the resolved execution profile; ``None`` on success.

    A non-``None`` return is the acceleration-unfinished note: the core
    installation continues on the CPU floor, the profile record carries the
    resolved-but-unfinished target with its one exact repair command, and the
    install verdict reports partial rather than ready. Never raises and never
    fails the install.

    A setup reads any profile record as models that passed their check. A
    caller that still has to check the models on the safe profile therefore
    passes ``defer_unfinished``: it collects an unfinished outcome's reason
    instead of writing its record, and the caller writes it with
    :func:`record_unfinished` once the models pass.
    """
    from daecore.inference import profile as execution_profile
    from daecore.operations.runtime import yield_operation_admission

    if plan.action not in ('record', 'activate', 'unfinished'):
        return None

    def _unfinished(reason: str) -> str | None:
        if defer_unfinished is None:
            return record_unfinished(plan, reason)
        defer_unfinished.append(reason)
        return _unfinished_note(plan, reason)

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

    from daecore.daemon.profile_setup import configure_accelerator
    from daecore.operations.contract import Initiator
    from daecore.operations.runtime import operation_scope

    # The shared transaction stages and verifies the same installed package.
    # Its lifecycle owns output; a second live task would obscure its progress.
    try:
        with yield_operation_admission():
            with operation_scope('daecore.cli.setup.accelerator', initiator=Initiator.CLI):
                rc = configure_accelerator(plan.requested_mode, expected_profile=plan.profile_id,
                                           requested_source=plan.requested_source)
    except (OSError, RuntimeError, ValueError) as exc:
        return _unfinished(f'runtime configuration could not finish ({exc})')
    if rc != 0:
        if plan_settled(plan):
            return ('acceleration is active, but verification or cleanup is unfinished. '
                    f'Repair: `daecore setup --accelerator {plan.requested_mode}`')
        return _unfinished(f'accelerated runtime configuration exited {rc}')
    if not plan_settled(plan):
        return _unfinished('accelerated profile did not become active')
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
