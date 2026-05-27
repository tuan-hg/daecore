"""CLI commands for MCP host alignment."""
from __future__ import annotations

import json
from pathlib import Path

from daecore.operations.host_align import align_hosts, default_host_config_paths


def cmd_hosts(args) -> int:
    if args.hosts_cmd == "align":
        paths = [Path(p) for p in args.config] if args.config else default_host_config_paths(Path.cwd())
        report = align_hosts(paths, apply=args.apply)
        if args.format == "json":
            print(json.dumps(report.to_dict(), indent=2, sort_keys=True))
        else:
            print(f"checked={report.checked} drifted={report.drifted} changed={report.changed}")
            for host in report.hosts:
                print(f"- {host.path}: {host.detail}")
        return 0 if report.changed or report.drifted == 0 or not args.apply else 1
    raise SystemExit(f"unknown hosts command: {args.hosts_cmd}")


__all__ = ["cmd_hosts"]
