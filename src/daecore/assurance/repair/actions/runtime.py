"""Runtime-pointer repair action."""

from __future__ import annotations

from daecore.assurance.repair.actions.contracts import RemediationOutcome


def _remediate_repair_runtime_current() -> RemediationOutcome:
    """Repoint ``runtime/current`` to the newest valid managed target."""
    from daecore.daemon import runtime

    target = runtime.find_repair_target()
    if target is None:
        return RemediationOutcome(
            status="skipped",
            detail="no valid managed runtime target exists; run daecore update",
        )
    try:
        runtime.flip_to(target)
    except Exception as exc:  # noqa: BLE001 - filesystem adapters vary by platform
        return RemediationOutcome(
            status="error",
            detail=f"runtime pointer replacement failed: {type(exc).__name__}: {exc}",
        )
    return RemediationOutcome(
        status="fixed",
        detail=f"selected managed runtime {target.name}",
    )
