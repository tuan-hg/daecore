"""`daecore migrate-schema` — bring an existing index up to the current corpus
schema in place, without a re-embed, when a minor (decimal) migration exists.

Exit codes are a contract the updater depends on (see
``cli/update_commands.py``); keep them distinct from argparse's own usage exit
(2) so an old executable that does not recognize this subcommand cannot be
misread as "migration says rebuild":

    0  schema is at the current version (already current, or migrated in place)
    1  an error occurred (surfaced on stderr)
    3  schema differs and no in-place path exists — caller must rebuild

Output adapts to the consumer: an interactive terminal gets a styled summary;
when captured (the updater runs this and parses the result) a single plain
line is emitted so the parent can echo it inside its own step list.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

from daecore import term
from daecore.cli import exit_codes
from daecore.cli.common import _load_config

#: The updater parses this exit code (see ``cli/update_commands.py``): schema
#: differs and no in-place path exists, so the caller must rebuild. It is the
#: DRIFT class of the machine-contract exit vocabulary, named here for the one
#: consumer that branches on it (``cli/reconcile_commands._run_rule``).
NEEDS_REBUILD = exit_codes.DRIFT


def _chunk_count(conn) -> int | None:
    try:
        return int(conn.execute("SELECT count(*) FROM chunks").fetchone()[0])
    except Exception:  # noqa: BLE001 — a freshly-built index may lack the table
        return None


def _emit(status: str, label: str, *, detail: str | None = None,
          elapsed: str | None = None, plain: str | None = None) -> None:
    """Styled status line for a human; a single plain line when captured."""
    if sys.stdout.isatty():
        if not getattr(_emit, "_headed", False):
            term.header("daecore", "schema migration", stream=sys.stdout)
            _emit._headed = True
        term.step(status, label, detail=detail, elapsed=elapsed, stream=sys.stdout)
    else:
        print(plain if plain is not None else label)


def cmd_migrate_schema(args, *, config_override=None) -> int:
    from daecore import storage
    from daecore.storage.corpus_migrations import (
        NoMigrationPathError,
        migrate_corpus_schema,
    )
    from daecore.storage.index_generations import resolve_index_path
    from daecore.storage.migrations import MigrationError

    config = config_override if config_override is not None else _load_config(args)
    index_path = resolve_index_path(Path(config.index_path))
    target = str(storage.SCHEMA_VERSION)
    arrow = term.arrow(sys.stdout)

    if not index_path.exists():
        # No index yet — reconciliation must BUILD it. Signal needs-rebuild so
        # `daecore update` HINTS `daecore refresh` (update never rebuilds the
        # index itself). Returning 0 here would let update finish "successfully"
        # with no searchable index.
        _emit("skip", "no index — build required",
              detail="run `daecore refresh` to build",
              plain=f"no index at {index_path}; a build is required (run `daecore refresh`)")
        return NEEDS_REBUILD

    conn = storage.open_db(index_path)
    try:
        stored = storage.get_meta(conn, "schema_version")
        if stored == target:
            _emit("ok", f"already current  v{target}",
                  plain=f"index already at v{target}")
            return exit_codes.OK

        n = _chunk_count(conn)
        chunks = f"{n:,} chunks · " if n is not None else ""
        t0 = time.perf_counter()
        try:
            migrate_corpus_schema(conn, target=target)
        except NoMigrationPathError:
            _emit("skip", f"no in-place path  v{stored or 'pre-versioned'} {arrow} v{target}",
                  detail="run `daecore refresh` to rebuild",
                  plain=(f"no in-place path from v{stored or 'pre-versioned'} to "
                         f"v{target}; a full rebuild is required (run `daecore refresh`)"))
            print(  # the rebuild hint must reach stderr for an operator either way
                f"daecore migrate-schema: run `daecore refresh` to rebuild "
                f"(v{stored or 'pre-versioned'} -> v{target}).",
                file=sys.stderr,
            )
            return NEEDS_REBUILD
        except MigrationError as exc:
            _emit("fail", "migration failed", detail=str(exc), plain=f"migration failed: {exc}")
            print(f"daecore migrate-schema: {exc}", file=sys.stderr)
            return exit_codes.FAILED
        ms = (time.perf_counter() - t0) * 1000
        _emit("ok", f"migrated  v{stored} {arrow} v{target}",
              detail=f"{chunks}embeddings preserved · no re-embed",
              elapsed=f"{ms:.0f}ms",
              plain=(f"migrated v{stored} -> v{target} in place "
                     f"({chunks}embeddings preserved, no re-embed)"))
        return exit_codes.OK
    finally:
        conn.close()


__all__ = ["cmd_migrate_schema", "NEEDS_REBUILD"]
