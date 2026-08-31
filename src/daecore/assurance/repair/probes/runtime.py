"""Read-only runtime-pointer probe used by its governed repair recipe."""
from __future__ import annotations

from daecore.assurance.repair.probes.findings import ProbeFinding


def _check_runtime_current() -> ProbeFinding:
    """Report whether the managed runtime pointer resolves to a live target."""
    from daecore.daemon import runtime

    health = runtime.health()
    if health.state == runtime.RuntimeState.BROKEN:
        target = health.current_target
        condition = "target missing" if target is None or not target.exists() else "runtime incomplete"
        message = f"pointer -> {target} ({condition})"
        if health.has_repair_target:
            message += "; repair target available"
        return ProbeFinding("runtime-current", "FAIL", message)
    if health.current_target is None:
        return ProbeFinding(
            "runtime-current",
            "OK",
            "managed runtime not configured -- the CLI runs its installed package directly",
        )
    return ProbeFinding(
        "runtime-current", "OK", f"pointer -> {health.current_target}"
    )
