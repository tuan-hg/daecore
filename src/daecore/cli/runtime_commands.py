"""`daecore runtime` -- side-by-side runtime target inventory + rollback.

The rollback verb is an adapter over the one runtime-activation owner
(`daecore.daemon.activation`): it renders the lifecycle rail and typed
outcome while the owner runs the same journaled, verified transaction as an
update — authority acquisition, daemon stop, the pointer/record pair swap,
daemon verification, and commit, with automatic restoration of the pair
being rolled back from when the transaction cannot complete. The inventory
verb renders on-disk runtime targets alongside recent update history.
"""
from __future__ import annotations

import json
import sys

from daecore import term
from daecore.cli import data, exit_codes, machine, update_commands
from daecore.daemon import runtime
from daecore.daemon.update import default_runtime_root, read_update_history


def cmd_runtime_rollback(args) -> int:
    """Return the active runtime to the previously-installed target.

    Refuses when no rollback target is recorded -- the marker is written
    during a transition's pointer flip and consumed when that same
    transition commits (the predecessor then becomes collectable), so any
    committed history has nothing to roll back to. A marker only survives a
    crash between commit steps or a history written before commits consumed
    markers. The transition itself — stop, flip, record re-adoption,
    restart, and verification — runs entirely inside the activation owner.
    """
    from daecore.daemon import activation

    with term.lifecycle('Runtime rollback', stream=sys.stdout) as flow:
        rolled_back_from = runtime.current_target()
        flow.stage(
            'resolved',
            'Resolving rollback target',
            detail=str(runtime.health().rollback_target or 'recorded target'),
        )
        flow.stage(
            'preflight',
            'Validating runtime pointers',
            detail=str(rolled_back_from or 'current target unavailable'),
        )

        def _notify(kind: str, label: str, detail: str | None = None) -> None:
            if kind == 'stage':
                flow.stage('apply', label, detail=detail)
            else:
                term.step(
                    'warn' if kind == 'warn' else 'info',
                    label, detail=detail, stream=sys.stdout,
                )

        outcome = activation.rollback_to_recorded_predecessor(notify=_notify)
        if outcome.status == 'refused-maintenance':
            payload = outcome.maintenance_payload or {
                'active': True,
                'mode': None,
                'operation': 'runtime rollback',
                'retryable': True,
                'reason': outcome.detail,
            }
            with term.suspend_live_output(stream=sys.stderr):
                data.emit(json.dumps({
                    'kind': 'daecore.lifecycle.maintenance',
                    **payload,
                }, sort_keys=True), stream=sys.stderr)
            flow.finish('failed', detail=outcome.detail)
            return exit_codes.FAILED
        if outcome.status != 'committed':
            for note in outcome.notes:
                term.step('warn', 'rollback', detail=note, stream=sys.stderr)
            if outcome.status == 'restoration-failed':
                term.step(
                    'fail',
                    'rollback failed and automatic restoration is incomplete',
                    detail=outcome.detail,
                    stream=sys.stderr,
                )
                term.fix_hint('daecore update', stream=sys.stderr)
                term.fix_hint('daecore doctor', stream=sys.stderr)
            else:
                term.step(
                    'fail', 'runtime rollback did not complete',
                    detail=outcome.detail, stream=sys.stderr,
                )
                if outcome.status == 'refused-state':
                    term.fix_hint('daecore update', stream=sys.stderr)
            flow.finish('failed', detail=outcome.detail)
            return exit_codes.FAILED

        restored = outcome.target_dir
        assert restored is not None
        target_version = update_commands._installed_version(restored)
        term.panel('runtime rollback', [
            ('rolled back to', f'{restored.name} ({target_version or "unknown"})'),
            (
                'rolled back from',
                rolled_back_from.name if rolled_back_from is not None else 'unknown',
            ),
            (
                'daemon',
                'restarted on restored runtime'
                if outcome.daemon_restarted else 'relaunches on next tool call',
            ),
        ], stream=sys.stdout)
        flow.finish(
            'complete',
            detail=(
                f'active pointer restored to {restored.name}; daemon '
                + ('restarted' if outcome.daemon_restarted else 'restart deferred')
            ),
        )
        return exit_codes.OK


def _collect_runtime_targets() -> list[dict]:
    """Gather every installed side-by-side runtime target with its provenance.

    Shared by the styled listing and the `--json` payload so both read
    identical data. Enumerates `~/.daecore/runtime/daecore-*` directories,
    newest first by mtime, excluding the `.gc-tmp` rename-before-delete
    staging suffix `daecore update`'s garbage collector uses (a `.gc-tmp` dir
    is mid-removal, not an installed target). Each entry is tagged with
    whether it is the currently active target and/or the target the next
    `daecore runtime rollback` would restore. Each directory's installed
    version is probed out-of-process, best-effort -- a broken or partial
    install renders as 'unknown' rather than failing the whole listing.
    """
    root = default_runtime_root()
    candidates = sorted(
        (
            p for p in root.glob('daecore-*')
            if p.is_dir() and not p.name.endswith('.gc-tmp')
        ),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    ) if root.exists() else []

    current = runtime.current_target()
    rollback_target = runtime.health().rollback_target
    current_resolved = current.resolve() if current is not None else None
    rollback_resolved = rollback_target.resolve() if rollback_target is not None else None

    targets = []
    for cand in candidates:
        version = update_commands._installed_version(cand) or 'unknown'
        cand_resolved = cand.resolve()
        targets.append({
            'path': cand,
            'version': version,
            'current': current_resolved is not None and cand_resolved == current_resolved,
            'rollback': rollback_resolved is not None and cand_resolved == rollback_resolved,
        })
    return targets


_RUNTIME_VERSIONS_JSON_SCHEMA = 1


def _emit_runtime_versions_json(*, limit: int) -> int:
    """Machine-contract surface: installed runtime targets + update history.

    Reads the same data the styled listing renders (`_collect_runtime_targets`
    / `read_update_history`) into a versioned JSON envelope. Unlike the hidden
    package-drift plan, there is no `drift` field -- an installed-runtime inventory has
    no stored-vs-package fingerprint to diff against, only a point-in-time
    listing of what is on disk.
    """
    try:
        targets = _collect_runtime_targets()
        history = read_update_history(limit=limit)
    except Exception as exc:  # noqa: BLE001 -- a --json probe must fail as JSON,
        # not as a traceback, so a machine consumer always parses an envelope.
        machine.emit_error(str(exc), schema_version=_RUNTIME_VERSIONS_JSON_SCHEMA)
        return exit_codes.FAILED

    machine.emit_success({
        'targets': [
            {
                'version': entry['version'],
                'path': str(entry['path']),
                'current': entry['current'],
                'rollback': entry['rollback'],
            }
            for entry in targets
        ],
        'history': history,
    }, schema_version=_RUNTIME_VERSIONS_JSON_SCHEMA)
    return exit_codes.OK


def cmd_runtime_versions(args) -> int:
    """List every installed side-by-side runtime target with its provenance.

    Styled listing: the inventory from `_collect_runtime_targets` (current /
    rollback tags inline) followed by recent update/rollback history from the
    daemon event log, for at-a-glance context on how the current state was
    reached. `--json` emits the same inventory + history as a versioned
    machine envelope instead of rendering styled output.
    """
    raw_limit = getattr(args, 'limit', None)
    limit = 5 if raw_limit is None else int(raw_limit)
    if limit < 1:
        message = f'--limit must be 1 or more; got {limit}'
        if getattr(args, 'json', False):
            machine.emit_error(
                message,
                schema_version=_RUNTIME_VERSIONS_JSON_SCHEMA,
                limit=limit,
            )
            return exit_codes.USAGE
        term.step(
            'fail', '--limit must be 1 or more',
            detail=f'got {limit}; omit --limit for the default of 5',
            stream=sys.stderr,
        )
        return exit_codes.USAGE

    if getattr(args, 'json', False):
        return _emit_runtime_versions_json(limit=limit)

    targets = _collect_runtime_targets()

    term.header('Runtime versions', stream=sys.stdout)
    if not targets:
        term.step('info', 'no installed runtime targets found', stream=sys.stdout)
    for entry in targets:
        tags = []
        if entry['current']:
            tags.append('current')
        if entry['rollback']:
            tags.append('rollback')
        detail = f'{entry["version"]}  ({", ".join(tags)})' if tags else entry['version']
        term.step('info', entry['path'].name, detail=detail, stream=sys.stdout)

    history = read_update_history(limit=limit)
    if not history:
        # An explicit zero-state, not silence: this surface inherited update
        # history from `daecore version`, and an operator following that
        # pointer on a fresh install must be able to tell "nothing has
        # happened yet" from "this view forgot to render".
        term.step(
            'info', 'update history',
            detail='no update events recorded', stream=sys.stdout,
        )
    else:
        term.header('update history', stream=sys.stdout)
        for record in history:
            kind = str(record.get('kind', 'unknown'))
            bits = []
            versions_seen: set[str] = set()
            timestamp = record.get('timestamp')
            if timestamp:
                bits.append(str(timestamp))
            for field_name in ('target_version', 'current_version'):
                value = record.get(field_name)
                rendered = str(value) if value else ''
                if rendered and rendered not in versions_seen:
                    bits.append(rendered)
                    versions_seen.add(rendered)
            term.step('info', kind, detail='  '.join(bits) if bits else None, stream=sys.stdout)

    term.summary('runtime inventory ready', stream=sys.stdout)
    return exit_codes.OK


__all__ = ['cmd_runtime_rollback', 'cmd_runtime_versions']
