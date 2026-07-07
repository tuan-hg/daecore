"""CLI wrappers for `daecore migrate ...` schema migrations."""
from __future__ import annotations

import argparse
from pathlib import Path

from daecore.memory.migrations.migration_v2 import migrate_records_to_v2


def cmd_migrate_schema_v2(args: argparse.Namespace) -> int:
    """Handler for `daecore migrate schema-v2 --home <path>`."""
    home = Path(args.home).expanduser()
    records = home / 'memory' / 'records.jsonl'
    if not records.exists():
        print(f'No records.jsonl at {records}; nothing to migrate.')
        return 0
    counters = migrate_records_to_v2(records)
    print(f"migrated={counters['migrated']} already_v2={counters['already_v2']}")
    return 0


def cmd_migrate_epistemic_backfill(args: argparse.Namespace) -> int:
    """Handler for `daecore migrate epistemic-backfill [--apply]`.

    Dry run by default; pass --apply to write. Reversible via `daecore restore`.
    """
    from daecore.cli.common import _load_config
    from daecore.memory import MemoryStore
    from daecore.memory.migrations.epistemic_backfill import backfill_agent_authored

    store = MemoryStore(_load_config(args))
    result = backfill_agent_authored(store, apply=args.apply)
    mode = 'applied' if result['applied'] else 'dry-run (use --apply to write)'
    print(
        f"epistemic-backfill {mode}: scanned={result['scanned']} "
        f"rebackfilled={result['rebackfilled']}"
    )
    return 0


def cmd_migrate_content_rekey(args: argparse.Namespace) -> int:
    """Handler for `daecore migrate content-rekey [--apply]`.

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
    return 0


def cmd_migrate_drop_procedural_firing(args: argparse.Namespace) -> int:
    """Handler for `daecore migrate drop-procedural-firing [--apply]`.

    Retires the explicit-rule firing residue from a pre-inference store: drops
    the `procedural_rule_stats` table (encrypted backend only) and strips any
    stale `trigger_condition` payload key. Dry run by default (census only);
    --apply mutates under the store lock. Idempotent.
    """
    from daecore.cli.common import _load_config
    from daecore.memory import MemoryStore
    from daecore.memory.migrations.drop_procedural_firing import drop_procedural_firing

    store = MemoryStore(_load_config(args))
    result = drop_procedural_firing(store, apply=args.apply)
    mode = 'applied' if result['applied'] else 'dry-run (use --apply to write)'
    print(
        f"drop-procedural-firing {mode}: records_scanned={result['records_scanned']} "
        f"records_stripped={result['records_stripped']} "
        f"table_present={result['table_present']} "
        f"table_dropped={result['table_dropped']}"
    )
    return 0


def cmd_migrate(args: argparse.Namespace) -> int:
    """Top-level `daecore migrate ...` dispatch -- delegates to migrate_func.

    Mirrors the cmd_memory pattern (memory_commands.py:cmd_memory) where the
    inner sub-subcommand stamps `set_defaults(migrate_func=...)` and the
    top-level handler routes via that attribute.
    """
    return args.migrate_func(args)


__all__ = [
    'cmd_migrate',
    'cmd_migrate_content_rekey',
    'cmd_migrate_drop_procedural_firing',
    'cmd_migrate_epistemic_backfill',
    'cmd_migrate_schema_v2',
]
