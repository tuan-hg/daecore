"""CLI commands for MCP host alignment."""
from __future__ import annotations

import json
import sys
from pathlib import Path

from daecore import term
from daecore.operations.host_align import align_hosts, default_host_config_paths


def cmd_hosts(args) -> int:
    if args.hosts_cmd == "align":
        paths = [Path(p) for p in args.config] if args.config else default_host_config_paths(Path.cwd())
        report = align_hosts(paths, apply=args.apply)
        if args.format == "json":
            print(json.dumps(report.to_dict(), indent=2, sort_keys=True))
        else:
            term.header("daecore hosts", "MCP config alignment", stream=sys.stdout)
            for host in report.hosts:
                if host.changed:
                    status = "ok"
                elif host.drift:
                    status = "fail"
                elif not host.found:
                    status = "skip"
                else:
                    status = "info"
                term.step(status, str(host.path), detail=host.detail, stream=sys.stdout)
            term.summary(
                f"checked={report.checked} drifted={report.drifted} changed={report.changed}",
                ok=report.drifted == 0 or report.changed > 0,
                stream=sys.stdout,
            )
        return 0 if report.changed or report.drifted == 0 or not args.apply else 1
    raise SystemExit(f"unknown hosts command: {args.hosts_cmd}")


__all__ = ["cmd_hosts"]
