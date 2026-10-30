"""Apply and verify the install plan's resolved execution profile."""
from __future__ import annotations

import sys


def apply_plan(plan) -> str | None:
    """Establish the resolved execution profile; ``None`` on success.

    A non-``None`` return is the acceleration-unfinished note: the core
    installation continues on the CPU floor, the profile record carries the
    resolved-but-unfinished target with its one exact repair command, and the
    install verdict reports partial rather than ready. Never raises and never
    fails the install.
    """
    from daecore.inference import profile as execution_profile
    from daecore.inference.hardware import inspect_runtime_identity
    from daecore.operations.runtime import yield_operation_admission

    if plan.action not in ('record', 'activate', 'unfinished'):
        return None
    # Repeating the request this plan resolved is the exact repair.
    repair = f'daecore setup --accelerator {plan.requested_mode}'

    def _record(profile, *, reason: str, unfinished: dict | None = None) -> str | None:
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

    if plan.action == 'record':
        profile = execution_profile.get_profile(plan.profile_id)
        if profile is None:
            return (
                f'resolved profile {plan.profile_id!r} is not registered; run '
                f'`{repair}`'
            )
        return _record(profile, reason=plan.selection_reason)

    def _unfinished(reason: str) -> str | None:
        import datetime as _dt

        note = (
            f'acceleration unfinished: {reason}; the installation kept its '
            f'safe active profile. Repair: `{repair}`'
        )
        current = execution_profile.active_profile()
        safe_profile = (
            current.profile
            if current.provenance == 'record'
            else execution_profile.FLOOR_PROFILE
        )
        record_error = _record(
            safe_profile,
            reason=plan.selection_reason,
            unfinished={
                'profile': plan.profile_id,
                'reason': reason[:500],
                'repair': repair,
                'recorded_at': _dt.datetime.now(_dt.UTC).isoformat(),
            },
        )
        return note if record_error is None else f'{note}; {record_error}'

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
        if profile_settled(plan.profile_id):
            return ('acceleration is active, but verification or cleanup is unfinished. '
                    f'Repair: `daecore setup --accelerator {plan.requested_mode}`')
        return _unfinished(f'accelerated runtime configuration exited {rc}')
    if not profile_settled(plan.profile_id):
        return _unfinished('accelerated profile did not become active')
    return None


def profile_settled(profile_id: str | None) -> bool:
    from daecore.inference import profile as execution_profile

    settled = execution_profile.active_profile()
    return bool(
        settled.provenance == 'record'
        and settled.profile.profile_id == profile_id
        and settled.record is not None
        and settled.record.pending is None
        and settled.record.acceleration_unfinished is None
        and settled.record.verification.get('result') == 'pass'
    )
