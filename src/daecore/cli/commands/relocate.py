"""Home relocation arguments, approval and output."""
from __future__ import annotations

import sys
from pathlib import Path

from daecore import exit_codes, term
from daecore._exclusive_lock import lock_fault
from daecore.cli import data
from daecore.daemon.relocation import coordinator
from daecore.daemon.relocation.coordinator import RelocatePlan, RelocateResult
from daecore.daemon.relocation.state import normalize_relocation_path
from daecore.home_activation import ENV_VAR
from daecore.paths import home as daecore_home


def _render_plan(plan: RelocatePlan, flow) -> None:
    """Show the exact resolved plan a person is being asked to approve."""
    flow.stage(
        "resolved",
        "Resolved relocation plan",
        detail=f"{plan.source} -> {plan.target}",
    )
    flow.stage(
        "preflight",
        "Checking target filesystem and destination activation",
        detail=plan.reason,
    )
    activation = plan.activation
    if plan.capacity is not None and plan.allowed:
        for capacity in plan.capacity.volumes:
            term.step('info', 'Disk space',
                      detail=f'{term.format_bytes(capacity.required_bytes)} peak additional · '
                             f'{term.format_bytes(capacity.free_bytes)} available on {capacity.path}', stream=sys.stdout)
    if activation is not None:
        term.step(
            "info",
            "Activation",
            detail=(
                f"{ENV_VAR}: "
                f"{activation.predecessor or '(unset)'} -> {activation.intended}"
            ),
            persistent=True,
            stream=sys.stdout,
        )


def cmd_relocate_home(args) -> int:
    """Move the active Daecore home and activate the destination.

    The move and the activation are one approved plan: relocation refuses
    before touching data if it cannot repoint future processes, because a home
    that moved without being activated is stranded rather than relocated.
    """
    from daecore.approval import ApprovalStatus, approve_binary

    source = normalize_relocation_path(daecore_home())
    target = normalize_relocation_path(Path(args.to))
    dry_run = bool(args.dry_run)
    as_json = bool(getattr(args, "json", False))
    assume_yes = bool(getattr(args, "yes", False))

    if as_json and not dry_run and not assume_yes:
        # JSON is non-interactive by construction, so it can never carry an
        # approval; refusing is the only honest answer.
        data.emit_json(
            RelocateResult(
                source=source,
                target=target,
                moved=False,
                dry_run=False,
                detail=(
                    "relocation with --json is non-interactive and requires "
                    "--yes to approve the resolved plan"
                ),
            ).to_dict()
        )
        return exit_codes.USAGE

    def apply(plan: RelocatePlan) -> RelocateResult:
        if dry_run:
            return coordinator.move_home_payload(plan, dry_run=True)
        return coordinator.relocate_home(plan)

    def failure_result(exc: BaseException) -> RelocateResult:
        # A failure after cutover leaves the installation fenced; the result
        # must carry that state, or a consumer reads a half-moved home as an
        # ordinary "move did not happen".
        return RelocateResult(
            source=source,
            target=target,
            moved=False,
            dry_run=False,
            detail=str(exc),
            recovery_required=coordinator.maintenance_recovery_pending(),
        )

    if as_json:
        plan = coordinator.plan_relocate_home(source, target)
        if not plan.can_attempt(dry_run=dry_run):
            data.emit_json(
                RelocateResult(
                    source=plan.source,
                    target=plan.target,
                    moved=False,
                    dry_run=dry_run,
                    detail=plan.reason,
                    plan=plan,
                ).to_dict()
            )
            return exit_codes.FAILED
        try:
            result = apply(plan)
        except Exception as exc:  # noqa: BLE001 -- machine boundary
            if lock_fault(exc) is not None:
                raise  # A lock fault is the operator's to repair; the command boundary reports it.
            result = failure_result(exc)
        data.emit_json(result.to_dict())
        if result.recovery_required:
            term.fix_hint("daecore status", stream=sys.stderr)
            term.step(
                "info",
                "If recovery is blocked, preserve both homes and their "
                "recovery evidence; the original home is the retained recovery copy",
                stream=sys.stderr,
            )
        return exit_codes.OK if result.successful else exit_codes.FAILED

    with term.lifecycle(f"Moving storage to {target}", stream=sys.stdout) as flow:
        plan = coordinator.plan_relocate_home(source, target)
        _render_plan(plan, flow)
        if not plan.can_attempt(dry_run=dry_run):
            term.step(
                "fail",
                "Relocation preflight refused",
                detail=plan.reason,
                stream=sys.stderr,
            )
            term.fix_hint(plan.action_hint, stream=sys.stderr)
            flow.finish("failed", detail=plan.reason)
            return exit_codes.FAILED

        decision = approve_binary(
            prompt=(
                f"Move the complete Daecore home to {plan.target} and set "
                f"{ENV_VAR} for future processes?"
            ),
            assume_yes=assume_yes,
            dry_run=dry_run,
        )
        if decision.status not in {
            ApprovalStatus.APPROVED, ApprovalStatus.NOT_REQUIRED,
        }:
            term.step(
                "fail",
                "Relocation not approved",
                detail=decision.detail,
                stream=sys.stderr,
            )
            flow.finish("failed", detail="nothing was moved")
            return exit_codes.FAILED

        flow.stage(
            "apply",
            "Applying relocation plan",
            detail=(
                "dry-run"
                if dry_run
                else "fencing, backing up, moving, verifying, activating"
            ),
        )
        try:
            if dry_run:
                result = apply(plan)
            else:
                with term.task("Moving DAECORE_HOME", stream=sys.stdout) as task:
                    result = apply(plan)
                    task.stop(
                        "ok" if result.moved else "fail",
                        detail=str(target) if result.moved else result.detail,
                    )
        except Exception as exc:  # noqa: BLE001 -- CLI boundary
            if lock_fault(exc) is not None:
                raise  # A lock fault is the operator's to repair; the command boundary reports it.
            term.step(
                "fail", "Relocation failed", detail=str(exc), stream=sys.stderr,
            )
            pending = coordinator.maintenance_recovery_pending()
            term.fix_hint("daecore status", stream=sys.stderr)
            if pending:
                # The next admitted operation first tries the journal-bound
                # recovery adapter. Ambiguous artifacts stay closed.
                term.step(
                    "info",
                    "Daecore will try the sealed recovery plan on the next "
                    "attempt; if it refuses, preserve the reported artifacts",
                    stream=sys.stderr,
                )
            flow.finish(
                "failed",
                detail=(
                    "relocation requires recovery" if pending else "relocation failed"
                ),
            )
            return exit_codes.FAILED

        return _finish(result, dry_run=dry_run, flow=flow)


def _finish(result: RelocateResult, *, dry_run: bool, flow) -> int:
    """Close the relocation's flow with where the home is now, and return the exit code."""
    succeeded = result.successful
    term.step(
        "ok" if succeeded else "fail",
        "Relocate",
        detail=result.detail,
        stream=sys.stdout,
    )
    term.step("info", ENV_VAR, detail=str(result.target), stream=sys.stdout)
    if result.marker:
        term.step("info", "Marker", detail=str(result.marker), stream=sys.stdout)
    if result.moved and not result.activated:
        term.step(
            "warn",
            "Activation incomplete",
            detail=(
                f"the home moved but {ENV_VAR} was not persisted; set it "
                "for your user and reopen your shell"
            ),
            persistent=True,
            stream=sys.stderr,
        )
    elif succeeded and not dry_run:
        term.step(
            "info",
            "Next shell",
            detail=(
                "reopen your terminal before the next Daecore command so "
                f"it reads {ENV_VAR}={result.target}"
            ),
            persistent=True,
            stream=sys.stdout,
        )
    flow.stage(
        "verify",
        "Verifying relocated home",
        detail=(
            "dry-run remained write-free"
            if dry_run
            else f"moved={result.moved}; activated={result.activated}; "
            f"daemon_restarted={result.daemon_restarted}"
        ),
    )
    flow.finish("complete" if succeeded else "partial", detail=result.detail)
    return exit_codes.OK if succeeded else exit_codes.FAILED
