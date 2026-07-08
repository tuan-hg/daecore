"""Runtime-pointer repair remediation."""

from __future__ import annotations

from daecore.doctor.remediation._common import (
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
