"""Operator surface for corpus and native-memory synchronization."""
from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass

from daecore import term
from daecore.cli import exit_codes


@dataclass(frozen=True)
class _SyncFailure:
    source: str
    action: str
    # What is true of the rest of the installation, when the stage that
    # failed knows it better than the source name alone can say.
    state: str | None = None


def _child_args(args, **updates) -> argparse.Namespace:
    values = dict(vars(args))
    values.update(updates)
    return argparse.Namespace(**values)


def _catch_up(args) -> _SyncFailure | None:
    """Reconcile the corpus first, then every consented native mirror."""
    from daecore.cli.memory_commands.verbs import cmd_memory_sync_native
    from daecore.cli.retrieval_commands.refresh import cmd_refresh

    try:
        from daecore.workspace.registry import load_registry

        registry = load_registry()
        has_corpus = bool(registry and registry.enabled_workspaces())
    except Exception:  # noqa: BLE001 - refresh owns the detailed registry error
        has_corpus = True
    if has_corpus:
        from daecore.config import load_config
        from daecore.config.application import hard_refresh_required

        config = load_config()
        if hard_refresh_required(config):
            # Sync owns cache-aware catch-up only.  A hard authority swap is a
            # deliberate refresh boundary and must never become an implicit
            # clean-room build under another verb.
            return _SyncFailure('configuration', 'daecore refresh')
        refresh_args = _child_args(
            args,
            rebuild_global=True,
            cold=False,
            reembed_only=False,
            _skip_daemon_restart=True,
        )
        if cmd_refresh(refresh_args) != exit_codes.OK:
            return _SyncFailure('corpus', 'daecore refresh --all')
    native_args = _child_args(
        args,
        confirm_detected=False,
        format='markdown',
    )
    if cmd_memory_sync_native(native_args) != exit_codes.OK:
        return _SyncFailure(
            'native memory',
            'daecore memory sync-native',
            state=(
                'the corpus is reconciled; native memory is not'
                if has_corpus
                else 'no workspace is registered, so there was no corpus '
                     'to reconcile; native memory is not'
            ),
        )
    return None


def _daemon_running() -> bool:
    try:
        from daecore.daemon.status import build_snapshot

        return bool(build_snapshot().get('alive'))
    except Exception:  # noqa: BLE001 - a status probe never blocks policy writes
        return False


def _restart(args) -> int:
    from daecore.cli.restart_commands import cmd_restart

    return cmd_restart(args)


# What is true about the rest of the installation once one stage has failed.
# `_catch_up` runs configuration, then corpus, then native memory, so where
# it stopped decides what did and did not land. Native memory is absent
# here on purpose: whether a corpus stage even ran depends on the registry,
# so that failure carries its own state.
_FAILURE_STATE = {
    'configuration': 'nothing was reconciled and no state changed',
    'corpus': 'the corpus was not reconciled, and native memory was not attempted',
}


def _render_failure(failure: _SyncFailure, *, mode: str) -> int:
    # A failed `--auto` also owes the operator the policy fact, because the
    # request was to change it. A plain catch-up never asked, and answering a
    # failed reconciliation with news about a policy the operator did not
    # mention reads as an unrelated problem. (`--off` writes its policy and
    # returns before the catch-up, so it never arrives here.)
    detail = failure.state or _FAILURE_STATE.get(
        failure.source, 'the installation was left partly reconciled',
    )
    if mode == 'auto':
        detail = f'{detail}; the saved automatic-sync policy was not changed'
    term.step(
        'fail',
        f'{failure.source} did not synchronize',
        detail=detail,
        stream=sys.stderr,
    )
    term.fix_hint(failure.action, stream=sys.stderr)
    return exit_codes.FAILED


def _unconsented_native_sources() -> list[tuple[str, str, int, str | None]]:
    """Newly detected native-memory sources awaiting a consent decision.

    Each row is ``(kind, path, file_count, consent_root)``. ``consent_root``
    is the registered workspace root the consent command must run from
    (Claude consent is cwd-scoped); None when no registered root resolves.
    """
    from daecore.memory.native_import import (
        consent_state,
        discover_native_memory_sources,
    )

    state = consent_state()
    rows: list[tuple[str, str, int, str | None]] = []
    for source in discover_native_memory_sources():
        entry = state.get(source.consent_key)
        # A recorded disabled state is an explicit detach decision. The
        # --confirm-detected command intentionally considers only unknown
        # keys, so advertising it for a detached source would be a dead end.
        if entry is not None:
            continue
        consent_root: str | None = None
        if source.workspace_id:
            try:
                from daecore.workspace.registry import load_registry

                entry = load_registry().get(source.workspace_id)
                if entry is not None and entry.root_path:
                    consent_root = str(entry.root_path)
            except Exception:  # noqa: BLE001 - root attribution is best-effort
                consent_root = None
        rows.append((source.kind, str(source.path), len(source.files), consent_root))
    return rows


def _render_status() -> int:
    from daecore.daemon.sync_policy import SyncPolicyError, read_sync_policy

    try:
        policy = read_sync_policy()
    except SyncPolicyError as exc:
        term.step(
            'fail', 'automatic sync policy is unreadable',
            detail=str(exc), stream=sys.stderr,
        )
        term.fix_hint('daecore sync --off', stream=sys.stderr)
        return exit_codes.FAILED
    live_updates = None
    alive = False
    try:
        from daecore.daemon.status import build_snapshot

        snapshot = build_snapshot()
        alive = bool(snapshot.get('alive'))
        live_updates = snapshot.get('live_updates')
    except Exception:  # noqa: BLE001 - persisted policy remains reportable
        pass
    try:
        from dataclasses import asdict

        from daecore.server.watcher_state import read_corpus_pauses

        durable_pauses = [asdict(pause) for pause in read_corpus_pauses()]
    except Exception:  # noqa: BLE001 - policy and daemon state remain reportable
        durable_pauses = []
    if not isinstance(live_updates, dict):
        live_updates = {
            'corpus': {
                'state': 'not_running',
                'pauses': durable_pauses,
                'paused_scopes': len(durable_pauses),
            },
            'native_memory': {'state': 'not_running'},
        }
    else:
        corpus = live_updates.get('corpus')
        if isinstance(corpus, dict) and durable_pauses:
            corpus = dict(corpus)
            corpus['pauses'] = durable_pauses
            corpus['paused_scopes'] = len(durable_pauses)
            live_updates = dict(live_updates)
            live_updates['corpus'] = corpus

    rows = [
        ('automatic', 'on' if policy.automatic else 'off'),
        ('policy source', policy.source),
        ('daemon', 'running' if alive else 'not running'),
    ]
    if updated_at := getattr(policy, 'updated_at', None):
        rows.insert(2, ('policy changed', str(updated_at)))
    guidance: list[str] = []
    try:
        from daecore.config.application import inspect_config_application

        application = inspect_config_application(daemon_running=alive)
    except Exception as exc:  # noqa: BLE001 - base sync state remains reportable
        application = None
        rows.append(('configuration', f'check failed ({type(exc).__name__})'))
    if application is not None:
        rows.append((
            'configuration authority',
            'valid' if application.valid else 'invalid',
        ))
        if application.valid:
            rows.extend((
                (
                    'corpus configuration',
                    'pending' if application.corpus_pending else 'current',
                ),
                (
                    'refresh required',
                    'yes' if application.hard_refresh_required else 'no',
                ),
                (
                    'restart required',
                    'yes' if application.restart_required else 'no',
                ),
                (
                    'setup required',
                    'yes' if application.setup_required else 'no',
                ),
            ))
        elif application.error:
            rows.append(('configuration error', application.error))
        guidance.extend(application.actions)
    if isinstance(live_updates, dict):
        corpus = live_updates.get('corpus') or {}
        native = live_updates.get('native_memory') or {}
        paused_scopes = int(corpus.get('paused_scopes') or 0)
        rows.extend((
            ('corpus watcher', str(corpus.get('state') or 'unknown')),
            ('native-memory watcher', str(native.get('state') or 'unknown')),
            ('paused workspaces', str(paused_scopes)),
        ))
        if paused_scopes:
            pauses = corpus.get('pauses')
            pause_rows = pauses if isinstance(pauses, list) else []
            actions = list(dict.fromkeys(
                str(pause.get('required_action'))
                for pause in pause_rows
                if isinstance(pause, dict)
                and pause.get('required_action')
            ))
            guidance.extend(actions)
            if not guidance:
                guidance.append('daecore sync')
    try:
        unconsented = _unconsented_native_sources()
    except Exception:  # noqa: BLE001 - base sync state remains reportable
        unconsented = []
    for kind, path, file_count, consent_root in unconsented:
        rows.append((
            'unconsented native source',
            f'{kind} ({file_count} files): {path}',
        ))
        command = 'daecore memory sync-native --confirm-detected'
        guidance.append(
            f'{command} (run from {consent_root})'
            if consent_root
            else f"{command} (run from that source's project root)"
        )
    guidance = list(dict.fromkeys(guidance))
    term.panel('Synchronization', rows, stream=sys.stdout)
    for index, action in enumerate(guidance, start=1):
        term.step(
            'info', f'next action {index}', detail=action, stream=sys.stdout,
        )
    return exit_codes.OK


def cmd_sync(args) -> int:
    """Run one catch-up or control installation-wide automatic sync."""
    from daecore.daemon.sync_policy import (
        SyncPolicyError,
        read_sync_policy,
        write_sync_policy,
    )

    mode = getattr(args, 'sync_mode', 'manual')
    if mode == 'status':
        return _render_status()
    if mode == 'off':
        try:
            write_sync_policy(automatic=False)
        except SyncPolicyError as exc:
            term.step('fail', 'could not disable automatic sync', detail=str(exc),
                      stream=sys.stderr)
            return exit_codes.FAILED
        if _daemon_running() and _restart(args) != exit_codes.OK:
            term.step(
                'fail', 'automatic sync is off, but daemon restart failed',
                detail='the running daemon rechecks the policy before new work',
                stream=sys.stderr,
            )
            return exit_codes.FAILED
        term.summary('automatic source synchronization is off', stream=sys.stdout)
        return exit_codes.OK

    failure = _catch_up(args)
    if failure is not None:
        return _render_failure(failure, mode=mode)

    if mode == 'auto':
        try:
            previous = read_sync_policy()
        except SyncPolicyError:
            # Corrupt policy already fails closed. A successful --auto is a
            # legitimate repair; if daemon activation fails, restore the same
            # effective off state as an explicit, readable policy.
            previous = None
        try:
            write_sync_policy(automatic=True)
        except SyncPolicyError as exc:
            term.step('fail', 'could not enable automatic sync', detail=str(exc),
                      stream=sys.stderr)
            return exit_codes.FAILED
        # Policy is applied by the next demand start; starting a daemon to
        # apply a setting would contradict demand lifetime.
        if _daemon_running() and _restart(args) != exit_codes.OK:
            rollback_error = None
            try:
                write_sync_policy(
                    automatic=(previous.automatic if previous is not None else False)
                )
            except SyncPolicyError as exc:
                rollback_error = str(exc)
            restored = (
                'the prior policy was restored'
                if previous is not None
                else 'the effective off state was restored as a readable policy'
            )
            if rollback_error is not None:
                restored = (
                    'the prior policy could not be restored: '
                    f'{rollback_error}'
                )
            term.step(
                'fail', 'automatic sync did not become active',
                detail=f'daemon restart failed; {restored}',
                stream=sys.stderr,
            )
            term.fix_hint('daecore restart', stream=sys.stderr)
            return exit_codes.FAILED
        term.summary(
            'sources are current and automatic synchronization is on',
            stream=sys.stdout,
        )
        return exit_codes.OK

    if _daemon_running() and _restart(args) != exit_codes.OK:
        term.step(
            'fail', 'sources synchronized, but daemon restart failed',
            detail='the new index is durable; restart before relying on live recall',
            stream=sys.stderr,
        )
        term.fix_hint('daecore restart', stream=sys.stderr)
        return exit_codes.FAILED
    term.summary('corpus and native-memory mirrors are synchronized', stream=sys.stdout)
    return exit_codes.OK


__all__ = ['cmd_sync']
