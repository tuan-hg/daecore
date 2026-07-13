"""`daecore store prune` — reclaim superseded backup/staging artifacts.

Dry-run by default: prints the plan (path, class, age rationale, size) and
touches nothing. `--apply` executes the plan; every deletion is appended to
`~/.daecore/prune_audit.jsonl` (telemetry — kept forever). Policy lives in
`daecore.storage.janitor`; telemetry/event logs, the memory store, the live
index, and the write-queue dead-letter file are never candidates.
"""
from __future__ import annotations

import sys

from daecore import term
from daecore.cli import exit_codes
from daecore.paths import home
from daecore.storage.janitor import execute_prune, plan_prune


def cmd_prune(args) -> int:
    apply = bool(getattr(args, 'apply', False))
    actions = plan_prune(home())
    term.header('daecore store prune', 'apply' if apply else 'dry-run', stream=sys.stdout)
    if not actions:
        term.summary('nothing to prune', ok=True, stream=sys.stdout)
        return exit_codes.OK
    total = sum(a.bytes for a in actions)
    for a in actions:
        term.step(
            'info', a.kind,
            detail=f"{a.path} ({a.bytes:,} B) — {a.reason}",
            stream=sys.stdout,
        )
    if not apply:
        term.summary(
            f"{len(actions)} artifact(s), {total:,} B reclaimable — "
            "re-run with --apply to prune",
            ok=True, stream=sys.stdout,
        )
        return exit_codes.OK
    report = execute_prune(actions)
    term.summary(
        f"pruned {report['deleted']} (skipped {report['skipped']}, "
        f"{report['bytes_reclaimed']:,} B reclaimed)",
        ok=True, stream=sys.stdout,
    )
    return exit_codes.OK
