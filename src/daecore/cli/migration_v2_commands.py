"""CLI wrapper for `daecore store rekey` (content-only memory-id rekey)."""
from __future__ import annotations

import argparse
import sys

from daecore import term
from daecore.cli import exit_codes


def cmd_migrate_content_rekey(args: argparse.Namespace) -> int:
    """Handler for `daecore store rekey [--apply]`.

    Re-keys the store onto the content-only `memory_id`: same-content records
    written under different scopes/workspaces collapse onto one corroborated
    survivor. Dry run by default (census only); --apply folds + remaps under the
    store lock. Idempotent. Takes a backend-aware pre-apply backup. After
    --apply the operator MUST reproject the corpus index (record ids feed corpus
    chunk ids) via `daecore refresh`.
    """
    from daecore.cli.common import _load_config
    from daecore.memory import MemoryStore
    from daecore.memory.migrations.content_migration import backup_store
    from daecore.memory.migrations.content_rekey import content_rekey

    store = MemoryStore(_load_config(args))
    with term.lifecycle('daecore store rekey', stream=sys.stdout) as flow:
        flow.stage(
            'resolved',
            'Resolved content-id migration',
            detail='apply' if args.apply else 'dry-run',
        )
        if args.apply:
            flow.stage(
                'apply',
                'Create recovery backup',
                detail='before content rekey mutation',
            )
            backups = backup_store(
                store,
                store.memory_dir / 'backups' / 'content-rekey',
            )
            term.step(
                'ok',
                'memory-store backup',
                detail=(
                    f'{len(backups)} file(s): '
                    + '; '.join(str(path) for path in backups)
                ),
                persistent=True,
                stream=sys.stdout,
            )
        result = content_rekey(store, apply=args.apply)
        mode = 'applied' if result['applied'] else 'dry-run'
        flow.stage(
            'apply' if result['applied'] else 'verify',
            f'Content rekey {mode}',
            detail=(
                f"merge_groups={result['merge_groups']}; "
                f"records_removed={result['records_removed']}; "
                f"records_rekeyed={result['records_rekeyed']}"
            ),
        )
        manual_review = result.get('manual_review') or []
        if manual_review:
            term.step(
                'warn',
                f'{len(manual_review)} merge group(s) require review',
                detail='mixed live/dead groups use the most-restrictive state',
                stream=sys.stdout,
            )
            for review in manual_review:
                term.step(
                    'info',
                    f"survivor {review['survivor_id']}",
                    detail=(
                        f"state={review['final_state']}; "
                        f"lifecycle={review['final_lifecycle_state']}; "
                        f"members={[m['id'] for m in review['members']]}"
                    ),
                    persistent=True,
                    stream=sys.stdout,
                )
        # A pure-rekey changes ids too (singletons move off their stale legacy id),
        # so reproject whenever ANY record was merged OR re-keyed.
        if result['applied'] and (
            result['merge_groups'] or result['records_rekeyed']
        ):
            term.step(
                'warn',
                'corpus projection is stale',
                detail='record ids changed',
                stream=sys.stdout,
            )
            term.fix_hint('daecore refresh', stream=sys.stdout)
        flow.finish(
            'complete',
            detail=(
                f"content ids reconciled; removed={result['records_removed']}; "
                f"rekeyed={result['records_rekeyed']}"
                if result['applied']
                else 'preview only; no changes applied'
            ),
        )
    return exit_codes.OK


__all__ = ['cmd_migrate_content_rekey']
