"""Runtime-pointer repair and GPU-runtime promotion actions."""

from __future__ import annotations

import subprocess
import sys

from daecore.assurance.repair.actions.contracts import (
    RemediationContext,
    RemediationOutcome,
)


def _remediate_repair_runtime_current(ctx: RemediationContext) -> RemediationOutcome:
    """Repoint ``runtime/current`` to the newest valid ``daecore-*/`` target.

    Idempotent: running against a healthy state is a no-op (the check
    only surfaces this finding when the pointer's target is missing).
    Falls back to ``skipped`` when no repair candidate exists — the
    operator must reinstall.
    """
    if ctx.dry_run:
        return RemediationOutcome(
            status='fixed',
            detail='dry-run: would repoint runtime/current to newest valid target',
        )
    from daecore.daemon import runtime
    target = runtime.find_repair_target()
    if target is None:
        return RemediationOutcome(
            status='skipped',
            detail='no valid runtime/daecore-*/ target found; reinstall required',
        )
    try:
        runtime.flip_to(target)
    except Exception as exc:  # noqa: BLE001
        return RemediationOutcome(
            status='error',
            detail=f'flip_to failed: {type(exc).__name__}: {exc}',
        )
    return RemediationOutcome(
        status='fixed',
        detail=f'repointed runtime/current → {target}',
    )


def _apply_gpu_runtime_plan(
    ctx: RemediationContext,
    plan,
    *,
    status=None,
) -> RemediationOutcome:
    """Apply one already-selected provider plan in a fresh runtime.

    Delegates to ``daecore update --accelerator <mode>``: the switch lands in
    a side-by-side venv with the daemon stopped, the realized provider
    verified, and an atomic pointer flip — never as an in-place pip rewrite.
    Replacing loaded ONNX DLLs inside the live venv cannot succeed on Windows
    while the daemon serves from it, and a failed in-place switch left a
    half-uninstalled runtime; a failed promotion leaves the active runtime
    untouched by construction.

    This boundary deliberately never calls ``choose_runtime_install``:
    composite callers such as ``install`` approve a concrete plan and this
    applies exactly that plan without a second material selection.
    """
    from daecore.inference.accelerator import detect_accelerator_status

    status = status or detect_accelerator_status()
    if plan.provider_mode in {'cuda', 'dml'} and not status.gpu_hardware_detected:
        return RemediationOutcome(
            status='skipped',
            detail='the approved GPU runtime is no longer applicable on this machine',
        )
    from daecore.inference.accelerator import runtime_install_plan

    try:
        registered_plan = runtime_install_plan(plan.provider_mode)
    except (AttributeError, ValueError):
        registered_plan = None
    if plan != registered_plan or plan.provider_mode not in {'cpu', 'cuda', 'dml'}:
        return RemediationOutcome(
            status='error',
            detail='the approved runtime plan is not a registered provider contract',
        )
    # ``-m daecore.cli`` is the private direct-dispatch boundary: the repair
    # must run through THIS interpreter, not the ``runtime/current`` redirect.
    command = [
        sys.executable, '-m', 'daecore.cli', 'update', '--accelerator',
        plan.provider_mode,
    ]
    if ctx.dry_run:
        return RemediationOutcome(
            status='fixed',
            detail=f'dry-run: would run {" ".join(command)}',
        )
    try:
        # Inherit stdio so the operator watches the promotion's own lifecycle
        # output (venv build, provider verification, daemon restart) live.
        promoted = subprocess.run(command, timeout=3600.0, check=False)
    except (OSError, subprocess.SubprocessError) as exc:
        return RemediationOutcome(
            status='error',
            detail=f'runtime promotion failed to run: {exc}',
        )
    # Exit 3 (DRIFT) means the promotion landed and a data migration remains
    # pending — the switch itself succeeded.
    if promoted.returncode not in (0, 3):
        return RemediationOutcome(
            status='error',
            detail=(
                f'runtime promotion exited {promoted.returncode}; '
                'see the update output above'
            ),
        )
    return RemediationOutcome(
        status='fixed',
        detail=(
            f'switched to the {plan.label} runtime; '
            'the daemon serves it after its restart'
        ),
    )
