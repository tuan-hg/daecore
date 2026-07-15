"""CLI wrapper for `daecore store attribute` (scope -> workspace backfill)."""
from __future__ import annotations

import argparse
import sys

from daecore import term
from daecore.cli import exit_codes

# Census row coloring by decision: a mapped value is a win, an unattributed one
# is a deliberate drop, an unmapped one blocks the apply until the operator
# decides. The status IS the signal, so it carries the color.
_STATUS_STYLES = {
    'workspace': ('green',),
    'unattribute': ('dim',),
    'unmapped': ('red',),
}


def _resolve_workspace_token(token: str, registry) -> str:
    """Resolve a `--map` right-hand side (workspace id OR display name) to an id.

    Fails loud on unknown/ambiguous: a typo must never silently attribute an
    operator's memory to the wrong workspace.
    """
    token = token.strip()
    entry = registry.get(token)
    if entry is not None:
        return entry.workspace_id
    named = [e for e in registry.workspaces if e.display_name == token]
    if len(named) == 1:
        return named[0].workspace_id
    if len(named) > 1:
        raise ValueError(
            f'workspace name {token!r} is ambiguous; use its workspace_id'
        )
    available = ', '.join(
        f'{e.workspace_id} ({e.display_name})' for e in registry.workspaces
    ) or '(none registered)'
    raise ValueError(f'unknown workspace {token!r}; registered: {available}')


def _parse_map(pairs, registry) -> dict[str, str]:
    """Parse repeated `--map "<scope>=<workspace>"` into {scope: workspace_id}."""
    mapping: dict[str, str] = {}
    for raw in pairs:
        scope, sep, workspace = raw.partition('=')
        scope = scope.strip()
        if not sep or not scope or not workspace.strip():
            raise ValueError(f'expected "<scope>=<workspace>", got {raw!r}')
        if scope in mapping:
            raise ValueError(f'duplicate --map for scope {scope!r}')
        mapping[scope] = _resolve_workspace_token(workspace, registry)
    return mapping


def _census_rows(census) -> list[tuple[str, str, tuple]]:
    rows: list[tuple[str, str, tuple]] = []
    for entry in census:
        if entry['status'] == 'workspace':
            target = entry['workspace_label'] or entry['workspace_id']
        elif entry['status'] == 'unattribute':
            target = '(unattributed)'
        else:
            target = 'UNMAPPED - needs --map'
        rows.append((
            entry['scope'],
            f"{entry['count']} record(s)  ->  {target}",
            _STATUS_STYLES[entry['status']],
        ))
    return rows


def cmd_store_attribute(args: argparse.Namespace) -> int:
    """Handler for `daecore store attribute [--map V=W] [--unmapped ...] [--apply]`.

    Maps the retired free-text scope onto the machine-derived `workspace_id` and
    strips the retired keys. Dry run by default (census only); --apply rewrites
    under the store lock behind a backend-aware backup. Idempotent.
    """
    from daecore.cli.common import _load_config
    from daecore.memory import MemoryStore
    from daecore.memory.migrations.content_migration import backup_store
    from daecore.memory.migrations.scope_attribution import (
        ScopeAttributionError,
        scope_attribution,
    )
    from daecore.workspace.registry import Registry, load_registry

    try:
        registry = load_registry() or Registry()
    except ValueError as exc:
        term.step(
            'fail', 'workspace registry unreadable',
            detail=str(exc), stream=sys.stderr,
        )
        term.fix_hint('daecore doctor', stream=sys.stderr)
        return exit_codes.FAILED

    try:
        mapping = _parse_map(getattr(args, 'map', None) or [], registry)
    except ValueError as exc:
        term.step('fail', 'invalid --map', detail=str(exc), stream=sys.stderr)
        term.fix_hint(
            'daecore store attribute --map "<scope>=<workspace>"',
            stream=sys.stderr,
        )
        return exit_codes.USAGE

    unattribute = getattr(args, 'unmapped', None) == 'unattribute'
    store = MemoryStore(_load_config(args))

    with term.lifecycle('daecore store attribute', stream=sys.stdout) as flow:
        flow.stage(
            'resolved',
            'Resolved attribution backfill',
            detail='apply' if args.apply else 'dry-run',
        )
        try:
            # One cross-process critical section covers BOTH the recovery
            # backup and the rewrite (`_locked` is re-entrant, so the
            # migration's own acquisition nests). Taken around the backup too
            # because a daemon write landing between backup and rewrite would
            # make a rollback silently lose that acknowledged write, and a
            # write DURING the file copy could tear the SQLite sidecar set.
            with store._locked():
                if args.apply:
                    flow.stage(
                        'apply', 'Create recovery backup',
                        detail='before attribution rewrite',
                    )
                    backups = backup_store(
                        store, store.memory_dir / 'backups' / 'scope-attribution',
                    )
                    term.step(
                        'ok', 'memory-store backup',
                        detail=(
                            f'{len(backups)} file(s): '
                            + '; '.join(str(path) for path in backups)
                        ),
                        persistent=True, stream=sys.stdout,
                    )
                result = scope_attribution(
                    store,
                    apply=args.apply,
                    mapping=mapping,
                    unattribute_unmapped=unattribute,
                )
        except ScopeAttributionError as exc:
            term.step(
                'fail', 'attribution backfill refused',
                detail=str(exc), stream=sys.stderr,
            )
            term.fix_hint(
                'daecore store attribute --map "<scope>=<workspace>" '
                '--unmapped unattribute --apply',
                stream=sys.stderr,
            )
            flow.finish('failed', detail='unmapped scope values remain')
            return exit_codes.FAILED

        if result['already_migrated']:
            term.step(
                'skip', 'attribution backfill already applied',
                detail='store meta marker present; nothing to do',
                stream=sys.stdout,
            )
            flow.finish('complete', detail='already migrated')
            return exit_codes.OK

        rows = _census_rows(result['census'])
        if rows:
            term.panel(
                'legacy scope -> workspace census', rows, stream=sys.stdout,
            )
        else:
            term.step(
                'info', 'no legacy scope values found',
                detail='every record is already attributed or unattributed',
                stream=sys.stdout,
            )

        term.panel(
            'record disposition',
            [
                ('total records', str(result['total_records'])),
                ('would attribute' if not result['applied'] else 'attributed',
                 str(result['records_attributed'])),
                ('left unattributed', str(result['records_unattributed'])),
                ('kept existing workspace', str(result['records_kept_existing'])),
                ('already unattributed', str(result['records_already_unattributed'])),
                ('alternate-scope keys stripped',
                 str(result['alternate_scopes_stripped'])),
            ],
            stream=sys.stdout,
        )

        if result['records_unregistered_workspace']:
            term.step(
                'warn',
                f"{result['records_unregistered_workspace']} record(s) carry a "
                'workspace_id that is not registered',
                detail=(
                    'left untouched (an existing machine-derived attribution is '
                    'never overwritten); re-absorb the workspace or forget them'
                ),
                persistent=True, stream=sys.stdout,
            )

        if result['unmapped_values'] and not unattribute:
            term.step(
                'warn',
                f"{len(result['unmapped_values'])} scope value(s) resolve to no "
                'registered workspace',
                detail=', '.join(repr(v) for v in result['unmapped_values']),
                persistent=True, stream=sys.stdout,
            )
            term.fix_hint(
                'daecore store attribute --map "<scope>=<workspace>" '
                '--unmapped unattribute --apply',
                stream=sys.stdout,
            )

        if result['applied']:
            # Attribution feeds the projected corpus rows' workspace tag, so the
            # served index lags the store until it is reprojected.
            term.step(
                'warn', 'corpus projection is stale',
                detail='record attribution changed',
                stream=sys.stdout,
            )
            term.fix_hint('daecore refresh --all', stream=sys.stdout)

        flow.finish(
            'complete',
            detail=(
                f"attribution reconciled; attributed="
                f"{result['records_attributed']}; unattributed="
                f"{result['records_unattributed']}"
                if result['applied']
                else 'preview only; no changes applied'
            ),
        )
    return exit_codes.OK


__all__ = ['cmd_store_attribute']
