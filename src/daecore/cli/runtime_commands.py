"""`daecore runtime` -- side-by-side runtime target inventory + rollback.

Reads and mutates the same `runtime/current` + `current.rollback` pointer
machinery `daecore update` writes, all of which is owned by
`daecore.daemon.runtime` (the pointer flip, the health snapshot, the
rollback-file consumption). This module only orchestrates the CLI-facing
verbs on top of it: stopping and restarting the daemon around a rollback,
emitting the audit event, and rendering the on-disk runtime inventory
alongside recent update history. Daemon stop/restart and executable
resolution are never reimplemented here -- they are imported directly from
`daecore.cli.update_commands`, which already owns that logic for `daecore
update` itself.
"""
from __future__ import annotations

import sys

from daecore import term
from daecore.cli import exit_codes, machine, update_commands
from daecore.daemon import runtime
from daecore.daemon.update import default_runtime_root, read_update_history


def _resolve_rollback_profile(rollback_target):
    """Prove a rollback keeps the served corpus realization unchanged."""
    from daecore.inference import profile as execution_profile
    from daecore.inference.accelerator import inspect_runtime_identity
    from daecore.inference.profile import transition as profile_transition

    if profile_transition.journal_path().exists():
        raise RuntimeError(
            'an execution-profile transition is unfinished; run '
            '`daecore refresh` to recover it first'
        )
    active = execution_profile.active_profile()
    if active.provenance != 'record':
        raise RuntimeError(
            'the active execution profile is not authoritative; run '
            '`daecore update --accelerator auto` first'
        )
    restored_mode, restored_onnx_version = inspect_runtime_identity(
        str(update_commands._exe(rollback_target, 'python')),
    )
    restored_profile = execution_profile.profile_for_mode(restored_mode)
    current_corpus = active.profile.placement(
        execution_profile.ModelRole.CORPUS_EMBEDDING,
    )
    restored_corpus = restored_profile.placement(
        execution_profile.ModelRole.CORPUS_EMBEDDING,
    )
    current_query = active.profile.placement(
        execution_profile.ModelRole.QUERY_EMBEDDING,
    )
    restored_query = restored_profile.placement(
        execution_profile.ModelRole.QUERY_EMBEDDING,
    )
    if (
        active.profile.embedding_compatibility.contract_id
        != restored_profile.embedding_compatibility.contract_id
        or current_corpus.provider != restored_corpus.provider
        or current_corpus.realization != restored_corpus.realization
        or current_query.realization != restored_query.realization
    ):
        raise RuntimeError(
            'the rollback runtime uses a different corpus embedding '
            'realization; use `daecore update --accelerator '
            f'{restored_mode}` so Daecore rebuilds and switches the pair'
        )
    return (
        execution_profile,
        restored_profile,
        restored_mode,
        restored_onnx_version,
    )


def cmd_runtime_rollback(args) -> int:
    """Flip the active runtime back to the previously-installed target.

    Refuses when no rollback target is recorded -- that marker is written by
    `daecore update`'s side-by-side install, so a fresh install or an
    install-free home has nothing to roll back to. On a valid rollback the
    running daemon is stopped first, since it holds the old runtime's
    modules loaded in memory and would otherwise keep serving stale code
    after the pointer flips. The pointer is then flipped back through
    `daemon.runtime.rollback`, an `update.rollback` daemon event is recorded
    for the audit trail, and the daemon is restarted on the restored runtime
    so the reverted code is live immediately rather than waiting for the
    next tool call to trigger a relaunch.

    The pre-rollback current target is captured before the flip runs and
    used for the event's `prior_dir` field (the version rolled back FROM);
    `daemon.runtime.rollback`'s return value is the restored target (the
    version rolled back TO) and is reused for `target_dir`, the version
    probe, and the restart executable so the post-flip state is read once.
    """
    health = runtime.health()
    if not health.has_rollback:
        term.precondition('no rollback target', 'update')
        return exit_codes.FAILED
    rollback_target = getattr(health, 'rollback_target', None)
    if rollback_target is None:
        term.precondition('rollback target is unreadable', 'update')
        return exit_codes.FAILED
    try:
        (
            execution_profile,
            restored_profile,
            restored_mode,
            restored_onnx_version,
        ) = (
            _resolve_rollback_profile(rollback_target)
        )
    except Exception as exc:  # noqa: BLE001 - preflight must leave pointers intact
        term.step(
            'fail', 'runtime rollback is not safe', detail=str(exc),
            stream=sys.stderr,
        )
        return exit_codes.FAILED

    with term.lifecycle('Runtime rollback', stream=sys.stdout) as flow:
        rolled_back_from = runtime.current_target()
        flow.stage(
            'resolved',
            'Resolving rollback target',
            detail=(
                str(getattr(health, 'rollback_target', None) or 'recorded target')
            ),
        )
        flow.stage(
            'preflight',
            'Validating runtime pointers',
            detail=str(rolled_back_from or 'current target unavailable'),
        )
        flow.stage('apply', 'Stopping daemon', detail='quiescing the active runtime')
        if not update_commands._stop_daemon():
            term.step('info', 'daemon', detail='already stopped', stream=sys.stdout)

        flow.stage('apply', 'Restoring previous runtime', detail='atomic pointer flip')
        restored = runtime.rollback()
        if restored is None:
            term.fix_hint('daecore update', stream=sys.stdout)
            flow.finish('failed', detail='rollback target disappeared before pointer flip')
            return exit_codes.FAILED

        target_version = update_commands._installed_version(restored)
        flow.stage(
            'verify',
            'Recording rollback evidence',
            detail=f'{restored.name} ({target_version or "unknown"})',
        )
        # The profile record and the runtime pointer are one pair: leaving
        # the old record over the restored runtime would keep handing out
        # placements (a DirectML chain, say) the restored runtime cannot
        # create sessions for. Re-adopt what the restored runtime actually
        # realizes; any staged pending transition dies with the rollback.
        try:
            prior = execution_profile.load_state().record
            execution_profile.write_activation(
                requested_mode=(
                    prior.requested_mode if prior is not None else 'auto'
                ),
                requested_source=(
                    prior.requested_source if prior is not None else 'auto'
                ),
                profile=restored_profile,
                runtime_target=str(restored),
                onnx_runtime_version=restored_onnx_version,
                selection_reason=(
                    f'adopted from the restored runtime ({restored_mode}) '
                    'after an operator rollback'
                ),
                verification_detail=(
                    'profile follows the restored runtime; re-run '
                    '`daecore update --accelerator auto` to re-accelerate'
                ),
            )
            term.step(
                'info', 'execution profile',
                detail=f'follows the restored runtime ({restored_mode})',
                stream=sys.stdout,
            )
        except Exception as exc:  # noqa: BLE001 - the pointer flip stands; name the repair
            term.step(
                'warn', 'execution profile was not re-adopted',
                detail=f'{exc}',
                stream=sys.stdout,
            )
            term.fix_hint('daecore update --accelerator auto', stream=sys.stdout)
        from daecore.observability.event_log import append_daemon_event
        append_daemon_event(
            'update.rollback', 'info',
            target_version=target_version,
            target_dir=str(restored),
            prior_dir=str(rolled_back_from) if rolled_back_from is not None else None,
        )

        flow.stage('verify', 'Restarting daemon', detail='restored runtime serves immediately')
        restart_rc = update_commands._run(
            [str(update_commands._exe(restored, 'daecore')), 'restart'],
            check=False, quiet=True,
        )
        if restart_rc != 0:
            term.step(
                'warn', 'daemon restart deferred',
                detail=(
                    'the restored runtime is active; the daemon relaunches on '
                    'next tool call'
                ),
                stream=sys.stdout,
            )
            term.fix_hint('daecore restart', stream=sys.stdout)

        term.panel('runtime rollback', [
            ('rolled back to', f'{restored.name} ({target_version or "unknown"})'),
            (
                'rolled back from',
                rolled_back_from.name if rolled_back_from is not None else 'unknown',
            ),
            (
                'daemon',
                'restarted on restored runtime'
                if restart_rc == 0 else 'relaunches on next tool call',
            ),
        ], stream=sys.stdout)
        flow.finish(
            'complete',
            detail=(
                f'active pointer restored to {restored.name}; daemon restarted'
                if restart_rc == 0
                else f'active pointer restored to {restored.name}; daemon restart deferred'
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
