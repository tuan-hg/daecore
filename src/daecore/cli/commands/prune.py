"""`daecore store prune` — reclaim superseded backup/staging artifacts.

Dry-run by default: prints the plan (path, class, age rationale, size) and
touches nothing. `--apply` executes the plan; every deletion is appended to
`~/.daecore/prune_audit.jsonl` (kept forever). Applying also checks completed
operations and expired caches through the same owners used by the daemon.
Canonical memory, history, and live serving assets remain protected.
"""
from __future__ import annotations

import sys

from daecore import exit_codes, term
from daecore.paths import home
from daecore.storage.janitor import execute_prune, plan_prune


def cmd_prune(args) -> int:
    from daecore.config import load_config

    apply = bool(getattr(args, 'apply', False))
    owner_home = home()
    config = load_config()
    actions = plan_prune(owner_home, index_paths=(config.index_path,))
    inspection_failed = any(outcome.status == 'failed' for outcome in actions.outcomes)
    for outcome in actions.outcomes:
        term.step('fail' if outcome.status == 'failed' else 'warn', 'Cleanup inspection pending',
                  detail=f'{outcome.path}: {outcome.reason}', stream=sys.stderr)
    if not actions and not apply and not actions.outcomes:
        term.summary('Nothing to prune in the file preview', ok=True, stream=sys.stdout)
        term.step('info', 'Applying also checks completed operations and expired caches', stream=sys.stdout)
        return exit_codes.OK
    total = sum(a.bytes for a in actions)
    unmeasured = sum(not a.size_known for a in actions)
    size_detail = term.format_bytes(total) + (
        f' plus {term.count(unmeasured, "work group")} measured during removal' if unmeasured else '')
    if not apply:
        term.header('Clean up storage', 'dry-run', stream=sys.stdout)
    for a in actions:
        term.step(
            'info', a.kind,
            detail=f"{a.path} ({term.format_bytes(a.bytes) if a.size_known else 'size measured during removal'}) — {a.reason}",
            stream=sys.stdout,
        )
    if not apply:
        term.step('info', 'Applying also checks completed operations and expired caches', stream=sys.stdout)
        term.summary(
            f"{'Partial preview: ' if actions.outcomes else ''}{term.count(len(actions), 'artifact')}, {size_detail} of file data — "
            "re-run with --apply to prune",
            ok=not inspection_failed, stream=sys.stdout,
        )
        return exit_codes.FAILED if inspection_failed else exit_codes.PARTIAL if actions.outcomes else exit_codes.OK
    with term.lifecycle('Clean up storage', stream=sys.stdout) as flow:
        flow.stage(
            'resolved',
            'Resolving prune plan',
            detail=f'{term.count(len(actions), "artifact")} · {size_detail}',
        )
        flow.stage('apply', 'Deleting superseded artifacts', detail='appending audit receipt')
        from daecore.artifact_cleanup import artifact_cleanup_owners
        from daecore.memory.canonical.access_lock import store_access
        from daecore.storage.janitor import released_work

        report = execute_prune(
            actions, audit_path=owner_home / 'prune_audit.jsonl', backup_lease=store_access,
            owner_collections=(*artifact_cleanup_owners(owner_home, index_path=config.index_path),
                               (owner_home / 'work', lambda: released_work(owner_home))),
        )
        flow.stage(
            'verify',
            'Verifying prune receipt',
            detail=(
                f"deleted={report['deleted']}; skipped={report['skipped']}; "
                f"file bytes removed={term.format_bytes(report['bytes_reclaimed'])}"
            ),
        )
        for error in report.get('errors', ()):
            term.step('fail', 'Cleanup pending', detail=error, stream=sys.stderr)
        for outcome in report.get('outcomes', ()):
            if outcome.status == 'deferred':
                term.step('warn', 'Cleanup pending', detail=outcome.reason, stream=sys.stderr)
        pending = bool(report.get('deferred'))
        flow.finish(
            'failed' if report.get('errors') else 'partial' if pending else 'complete',
            detail=f"pruned {term.count(report['deleted'], 'artifact')}",
        )
        return exit_codes.FAILED if report.get('errors') else exit_codes.PARTIAL if pending else exit_codes.OK
