"""CLI commands for MCP host alignment."""
from __future__ import annotations

import sys
from pathlib import Path

from daecore import term
from daecore.cli import data, exit_codes
from daecore.operations.host_align import align_hosts, default_host_config_paths


def cmd_hosts(args) -> int:
    # Host-config targets are a repeatable path list; they are consumer wiring,
    # not Daecore authority inputs.
    host_configs = getattr(args, 'host_configs', None)
    paths = [Path(p) for p in host_configs] if host_configs else default_host_config_paths(Path.cwd())
    if args.format == "json":
        report = align_hosts(paths, apply=args.apply)
        data.emit_json(report.to_dict())
        return (
            exit_codes.OK
            if report.changed or report.drifted == 0 or not args.apply
            else exit_codes.FAILED
        )

    def _render(report, *, preview: bool = False) -> None:
        for host in report.hosts:
            if host.changed:
                status = "ok"
            elif host.drift:
                # A dry-run has discovered work; it has not failed to apply it.
                # Reserve red failure rows for post-apply drift that remains.
                status = "warn" if preview else "fail"
            elif not host.found:
                status = "skip"
            else:
                status = "info"
            term.step(status, str(host.path), detail=host.detail, stream=sys.stdout)

    if not args.apply:
        report = align_hosts(paths, apply=False)
        term.header("Host configuration", "MCP alignment", stream=sys.stdout)
        _render(report, preview=True)
        term.summary(
            (
                f"host alignment checked · {report.checked} checked · "
                f"{report.drifted} drifted"
            ),
            stream=sys.stdout,
        )
        return exit_codes.OK

    plan = align_hosts(paths, apply=False)
    if plan.drifted == 0:
        term.summary(
            f"checked={plan.checked} drifted=0 changed=0 — already aligned",
            stream=sys.stdout,
        )
        return exit_codes.OK
    with term.lifecycle("Host configuration", stream=sys.stdout) as flow:
        flow.stage(
            "resolved",
            "Resolving host alignment plan",
            detail=f"{plan.checked} checked · {plan.drifted} drifted",
        )
        flow.stage(
            "preflight",
            "Validating host configuration targets",
            detail=f"{len(paths)} path(s)",
        )
        _render(plan)
        flow.stage("apply", "Aligning host configurations", detail="lease-protected writes")
        report = align_hosts(paths, apply=True)
        flow.stage(
            "verify",
            "Verifying host alignment receipt",
            detail=(
                f"checked={report.checked}; drifted={report.drifted}; "
                f"changed={report.changed}"
            ),
        )
        _render(report)
        rc = (
            exit_codes.OK
            if report.changed or report.drifted == 0
            else exit_codes.FAILED
        )
        flow.finish(
            "complete" if rc == exit_codes.OK else "failed",
            detail=(
                f"aligned {report.changed} host configuration(s)"
                if rc == exit_codes.OK
                else "one or more host configurations remain drifted"
            ),
        )
        return rc


__all__ = ["cmd_hosts"]
