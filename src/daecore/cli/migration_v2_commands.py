"""CLI wrappers for `daecore migrate ...` schema migrations."""
from __future__ import annotations

import argparse
from pathlib import Path

from daecore.memory.migration_v2 import migrate_records_to_v2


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
    from daecore.memory.epistemic_backfill import backfill_agent_authored

    store = MemoryStore(_load_config(args))
    result = backfill_agent_authored(store, apply=args.apply)
    mode = 'applied' if result['applied'] else 'dry-run (use --apply to write)'
    print(
        f"epistemic-backfill {mode}: scanned={result['scanned']} "
        f"rebackfilled={result['rebackfilled']}"
    )
    return 0


def cmd_migrate(args: argparse.Namespace) -> int:
    """Top-level `daecore migrate ...` dispatch -- delegates to migrate_func.

    Mirrors the cmd_memory pattern (memory_commands.py:cmd_memory) where the
    inner sub-subcommand stamps `set_defaults(migrate_func=...)` and the
    top-level handler routes via that attribute.
    """
    return args.migrate_func(args)


__all__ = ['cmd_migrate', 'cmd_migrate_epistemic_backfill', 'cmd_migrate_schema_v2']
