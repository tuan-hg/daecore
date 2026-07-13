"""CLI wrapper for `daecore store rekey` (content-only memory-id rekey)."""
from __future__ import annotations

import argparse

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
    if args.apply:
        backups = backup_store(store, store.memory_dir / 'backups' / 'content-rekey')
        print(f'backup: wrote {len(backups)} file(s) before --apply')
    result = content_rekey(store, apply=args.apply)
    mode = 'applied' if result['applied'] else 'dry-run (use --apply to write)'
    print(
        f"content-rekey {mode}: merge_groups={result['merge_groups']} "
        f"records_removed={result['records_removed']} "
        f"records_rekeyed={result['records_rekeyed']}"
    )
    manual_review = result.get('manual_review') or []
    if manual_review:
        print(
            f'WARNING: {len(manual_review)} merge group(s) mixed live and dead '
            'records -- the survivor took the most-restrictive state; review:'
        )
        for review in manual_review:
            print(
                f"  survivor={review['survivor_id']} "
                f"state={review['final_state']} "
                f"lifecycle={review['final_lifecycle_state']} "
                f"members={[m['id'] for m in review['members']]}"
            )
    # A pure-rekey changes ids too (singletons move off their stale legacy id),
    # so reproject whenever ANY record was merged OR re-keyed.
    if result['applied'] and (result['merge_groups'] or result['records_rekeyed']):
        print('NOTE: record ids changed -- run `daecore refresh` to reproject the corpus index.')
    return exit_codes.OK


__all__ = ['cmd_migrate_content_rekey']
