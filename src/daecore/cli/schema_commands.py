"""`daecore migrate-schema` — bring an existing index up to the current corpus
schema in place, without a re-embed, when a minor (decimal) migration exists.

Exit codes are a contract the updater depends on (see
``cli/update_commands.py``); keep them distinct from argparse's own usage exit
(2) so an old executable that does not recognize this subcommand cannot be
misread as "migration says rebuild":

    0  schema is at the current version (already current, or migrated in place)
    1  an error occurred (surfaced on stderr)
    3  schema differs and no in-place path exists — caller must rebuild

Standalone migrations use the connected lifecycle rail.  Reconcile passes a
child flow so schema work stays subordinate to its one owning rail and verdict.
"""
from __future__ import annotations

import sys
from contextlib import nullcontext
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


def cmd_migrate_schema(args, *, config_override=None, flow=None) -> int:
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
        term.step(
            'warn', 'no index; schema build required',
            detail=str(index_path), stream=sys.stdout,
        )
        if flow is None:
            term.fix_hint('daecore refresh', stream=sys.stdout)
            term.summary(
                'schema migration needs a full build',
                ok=False,
                stream=sys.stdout,
            )
        return NEEDS_REBUILD

    # Resolve the stored version before opening a renderer.  This is the
    # applicability check that lets an already-current invocation honor the
    # one-line no-op contract.
    conn = storage.open_db(index_path)
    stored = storage.get_meta(conn, "schema_version")
    if stored == target:
        conn.close()
        if flow is None:
            term.summary(
                f'schema already current at v{target}',
                stream=sys.stdout,
            )
        else:
            flow.stage('verify', 'Schema already current', detail=f'v{target}')
        return exit_codes.OK

    owned = flow is None
    lifecycle = (
        term.lifecycle('daecore migrate-schema', stream=sys.stdout)
        if owned
        else nullcontext(flow)
    )
    with lifecycle as active:
        active.stage(
            'resolved', 'Resolve schema target', detail=f'v{target}',
        )
        active.stage(
            'preflight', 'Open corpus index', detail=str(index_path),
        )
        try:
            n = _chunk_count(conn)
            chunks = f"{n:,} chunks" if n is not None else "chunk count unavailable"
            active.stage(
                'apply', 'Migrate corpus schema',
                detail=f"v{stored or 'pre-versioned'} {arrow} v{target}",
            )
            try:
                migrate_corpus_schema(conn, target=target)
            except NoMigrationPathError:
                term.step(
                    'warn', 'no in-place path; schema rebuild required',
                    detail=(
                        f"v{stored or 'pre-versioned'} "
                        f"{term.arrow(sys.stdout)} v{target}"
                    ),
                    stream=sys.stdout,
                )
                if owned:
                    term.fix_hint('daecore refresh', stream=sys.stdout)
                    active.finish(
                        'partial', detail='no in-place migration path',
                    )
                return NEEDS_REBUILD
            except MigrationError as exc:
                term.step(
                    'fail', 'schema migration failed', detail=str(exc),
                    stream=sys.stdout,
                )
                term.fix_hint('daecore refresh', stream=sys.stdout)
                if owned:
                    active.finish('failed', detail='schema remains unchanged')
                return exit_codes.FAILED

            active.stage(
                'verify', 'Verify migrated schema',
                detail=f'{chunks}; embeddings preserved; no re-embed',
            )
            if owned:
                active.finish(
                    'complete',
                    detail=f'migrated v{stored} {arrow} v{target}',
                )
            return exit_codes.OK
        finally:
            conn.close()


__all__ = ["cmd_migrate_schema", "NEEDS_REBUILD"]
