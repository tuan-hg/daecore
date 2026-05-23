"""Portable generated-memory export/import CLI commands."""
from __future__ import annotations

import sys
from pathlib import Path

from daecore.cli.common import _load_config
from daecore.cli.retrieval import cmd_refresh
from daecore.memory.portable import (
    PortableImportError,
    export_portable_archive,
    import_portable_archive,
)


def cmd_export(args) -> int:
    if args.format != 'portable':
        print(f"ERROR: unsupported export format {args.format!r}", file=sys.stderr)
        return 1
    config = _load_config(args)
    result = export_portable_archive(config, Path(args.archive))
    print(
        f"daecore export: wrote {result.records_exported} record(s) "
        f"to {result.archive}"
    )
    return 0


def cmd_import(args) -> int:
    config = _load_config(args)
    try:
        result = import_portable_archive(
            config,
            Path(args.archive),
            force=bool(args.force),
        )
    except PortableImportError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    print(
        f"daecore import: imported {result.records_imported} record(s) "
        f"from {result.archive}"
    )
    print("daecore import: refreshing index")
    return int(cmd_refresh(args))
