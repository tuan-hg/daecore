"""Lifecycle transitions: the enable/disable verbs, sentinel result
rendering, and the daemon stop/start legs of a lifecycle change."""
from __future__ import annotations

import sys
from pathlib import Path

from daecore import exit_codes, term
from daecore.daemon import disable as daemon_control
from daecore.daemon.disable import DaemonControlResult

_LIFECYCLE_STATUS = {
    'created': 'ok',
    'removed': 'ok',
    'noop': 'skip',
    'error': 'fail',
}


def _render_lifecycle_results(
    label: str,
    results,
    *,
    action: str,
    daemon_result: DaemonControlResult | None = None,
) -> int:
    """Render static sentinel results for a no-op transition.

    `daemon_result` carries a same-call shutdown reconciliation outcome for a
    disabled-sentinel no-op (see `_reconcile_daemon_for_noop`). Installation
    enable always uses the live transition and shared restart path.
    """
    if not results:
        term.summary('no applicable scope changed', stream=sys.stdout)
        return exit_codes.OK
    if all(r.status == 'noop' for r in results):
        past = 'enabled' if action == 'enable' else 'disabled'
        daemon_action = 'startup' if action == 'enable' else 'shutdown'
        if daemon_result is not None and daemon_result.status == 'error':
            term.step(
                'fail', f'daemon {daemon_action}', detail=daemon_result.detail,
                stream=sys.stdout,
            )
            # The sentinel leg is durable and already holds; only the live
            # process is unaccounted for. Saying so keeps a failed retry from
            # reading as "disable never took effect".
            term.step(
                'info', 'lifecycle state',
                detail=_sentinel_held_note(),
                stream=sys.stdout,
            )
            term.summary(
                f'daemon {daemon_action} failed; see lifecycle state above',
                ok=False, stream=sys.stdout,
            )
            return exit_codes.FAILED
        if daemon_result is not None and daemon_result.status == 'unowned':
            # The disable sentinel holds, but an unidentified listener still
            # occupies the endpoint. It is unsafe to terminate on suspicion,
            # and the non-zero result keeps automation from reading this as a
            # fully clean no-op.
            term.step(
                'warn', f'daemon {daemon_action}', detail=daemon_result.detail,
                persistent=True, stream=sys.stdout,
            )
            term.summary(
                f'Needs attention — already {past}; endpoint ownership is unverified',
                ok=False, stream=sys.stdout,
            )
            return exit_codes.DRIFT
        if daemon_result is not None and daemon_result.status in ('stopped', 'started'):
            # The sentinel needed no change, but the daemon was out of sync
            # with it (a prior run's stop/start leg failed) — surface the
            # repair so a quiet "nothing changed" verdict never hides that
            # the daemon actually moved this time.
            term.step(
                'ok', f'daemon {daemon_result.status}', detail=daemon_result.detail,
                stream=sys.stdout,
            )
        term.summary(f'already {past} — nothing changed', stream=sys.stdout)
        return exit_codes.OK
    term.header(label, stream=sys.stdout)
    errors = 0
    for r in results:
        status = _LIFECYCLE_STATUS.get(r.status, 'info')
        term.step(
            status, f'{r.scope}  {r.status}',
            detail=f'{r.target_path}  {r.detail}', stream=sys.stdout,
        )
        if r.status == 'error':
            errors += 1
    term.summary(
        'lifecycle change failed' if errors else 'lifecycle state updated',
        ok=errors == 0,
        stream=sys.stdout,
    )
    return exit_codes.FAILED if errors else exit_codes.OK


def _reconcile_daemon_for_noop(
    *,
    scope: str,
    results,
    daemon_control,
) -> DaemonControlResult | None:
    """Verify + repair daemon state when a live transition changed nothing.

    A no-op on the disable sentinel is not a no-op on the daemon: the live daemon
    does not continuously enforce the sentinel file, so a prior invocation
    could have flipped it and then failed to stop/start the daemon, leaving
    the two out of sync. Every invocation touching the 'user' scope
    re-verifies shutdown even when the sentinel itself needed no change this
    call. `_stop_daemon_for_lifecycle` already checks live state before acting,
    so calling it here is cheap when the daemon already matches intent.
    """
    if scope not in ('user', 'all') or not results:
        return None
    if not all(r.status == 'noop' for r in results):
        return None
    return daemon_control()


def _sentinel_transition_expected(
    *,
    scope: str,
    project_root: Path,
    target_disabled: bool,
) -> bool:
    """Whether at least one requested scope differs from the target state."""
    from daecore.enablement import is_disabled

    scopes = ('user', 'project') if scope == 'all' else (scope,)
    return any(
        is_disabled(
            scope=requested_scope,
            project_root=project_root if requested_scope == 'project' else None,
        ) != target_disabled
        for requested_scope in scopes
    )


def _sentinel_held_note() -> str:
    """Observe the current fence; a concurrent toggle may supersede this call."""
    from daecore.enablement import sentinel_state

    state = sentinel_state(scope='user')
    if state == 'disabled':
        return (
            'the disabled sentinel is in place; hooks, MCP, and daemon '
            'startups are fenced — only live-process shutdown is unconfirmed'
        )
    if state == 'enabled':
        return (
            'the disabled sentinel is absent; hooks, MCP, and daemon startups '
            'are unfenced — daemon health is unconfirmed'
        )
    return 'the disabled state could not be read; inspect `daecore status` and home permissions'


def _finish_lifecycle_transition(
    flow,
    *,
    action: str,
    results,
    daemon_result: DaemonControlResult | None,
) -> int:
    """Close a live enable/disable rail with one truthful verdict."""
    errors = [
        f'{result.scope} {result.target_path}: {result.detail}'
        for result in results
        if result.status == 'error'
    ]
    sentinel_ok = not errors
    if daemon_result is not None and daemon_result.status == 'error':
        errors.append(daemon_result.detail)
        if sentinel_ok:
            errors.append(_sentinel_held_note())
    if errors:
        flow.finish('failed', detail='; '.join(errors))
        return exit_codes.FAILED

    past = 'enabled' if action == 'enable' else 'disabled'
    if daemon_result is not None and daemon_result.status == 'unowned':
        # The durable disable succeeded and fences every future Daecore
        # startup. The occupied endpoint is still material, but without
        # ownership proof it is not safe to stop that process.
        flow.finish(
            'partial',
            detail=(
                f'{past}; {daemon_result.detail} — hooks, MCP, and daemon '
                'startups are fenced'
            ),
        )
        return exit_codes.DRIFT

    changed_status = 'removed' if action == 'enable' else 'created'
    if action == 'enable' and daemon_result is not None:
        flow.finish('ready', detail='enabled; daemon restarted and verified')
        return exit_codes.OK
    if not any(result.status == changed_status for result in results):
        flow.finish('complete', detail=f'already {past}; nothing changed')
        return exit_codes.OK

    detail = past
    if daemon_result is not None:
        detail += '; daemon stopped'
    flow.finish('complete', detail=detail)
    return exit_codes.OK


def _run_lifecycle_transition(
    *,
    label: str,
    action: str,
    sentinel_stage: str,
    daemon_stage: str,
    daemon_stage_detail: str,
    transition,
    daemon_control=None,
    results=None,
) -> int:
    """Run one real toggle through a single live lifecycle row."""
    with term.lifecycle(label, stream=sys.stdout) as flow:
        if results is None:
            flow.stage('apply', sentinel_stage)
            results = transition()

        daemon_result = None
        # A sentinel no-op still owns the daemon leg: disable repairs an
        # incomplete shutdown, while enable explicitly requests a restart.
        # Enable must not stop a live process when removing its startup fence
        # failed. Disable still attempts shutdown even if writing the fence
        # failed, so its two independently useful effects keep their semantics.
        enable_failed = action == 'enable' and any(
            result.status == 'error' for result in results
        )
        if daemon_control is not None and not enable_failed and any(
            result.scope == 'user' for result in results
        ):
            flow.stage('apply', daemon_stage, detail=daemon_stage_detail)
            daemon_result = daemon_control()
        return _finish_lifecycle_transition(
            flow,
            action=action,
            results=results,
            daemon_result=daemon_result,
        )


def _resolve_workspace_token(token: str):
    """Resolve the shared id/name/qualified-name selector surface."""
    from daecore.workspace.registry import load_registry
    from daecore.workspace.scope import WorkspaceSelectorError, resolve_selector

    try:
        registry = load_registry()
    except ValueError as exc:
        return None, str(exc)
    if not registry.workspaces:
        return None, (
            'no workspace registered — run `daecore absorb <path>` first'
        )
    try:
        return resolve_selector(registry, token), None
    except WorkspaceSelectorError as exc:
        return None, str(exc)


def _sync_workspace_mirror(entry, *, disabled: bool, reason=None):
    """Reconcile the registry-owned mirror at `<root>/.daecore/disabled`.

    The mirror exists for the no-import hook layer (JS hooks and the MCP
    transport probe the filesystem without loading daecore); the registry flag
    is authoritative. Returns ``(warning, drifted)``: a missing root is a
    plain warning (nothing to mirror, ``drifted`` False); a WRITE failure sets
    ``drifted`` True — the hooks and the CLI fence in that root now disagree
    with the registry, so the verb must report detected drift. Doctor's
    workspace-registry check flags the same drift durably.
    """
    from daecore.enablement import disable as sentinel_disable
    from daecore.enablement import enable as sentinel_enable

    root = Path(entry.root_path)
    if not root.exists():
        return (
            f'workspace root {root} is missing; the registry flag still applies',
            False,
        )
    try:
        if disabled:
            results = sentinel_disable(
                scope='project',
                project_root=root,
                reason=reason or f'workspace {entry.display_name} disabled',
            )
        else:
            results = sentinel_enable(scope='project', project_root=root)
        failures = [result for result in results if result.status == 'error']
        detail = '; '.join(result.detail or result.status for result in failures)
    except Exception as exc:  # noqa: BLE001 - surfaced as DRIFT + Doctor evidence
        detail = f'{type(exc).__name__}: {exc}'
    if detail:
        return (
            f'could not update the workspace sentinel mirror at '
            f'{root / ".daecore" / "disabled"}: {detail}; hooks and CLI verbs in '
            f'this root still follow the stale mirror — re-run the command or '
            f'`daecore doctor` once the path is writable',
            True,
        )
    return (None, False)


def _cmd_workspace_availability(args, *, disable: bool) -> int:
    """`daecore disable <workspace>` / `daecore enable <workspace>`."""
    from daecore.workspace.config_transaction import set_workspace_disabled
    from daecore.workspace.registry import load_registry
    from daecore.workspace.scope import display_label, selector_argument

    token = str(getattr(args, 'workspace', '') or '').strip()
    reason = getattr(args, 'reason', None)
    entry, error = _resolve_workspace_token(token)
    if entry is None:
        term.step('fail', error, stream=sys.stderr)
        return exit_codes.FAILED

    state_word = 'disabled' if disable else 'enabled'
    already = entry.disabled == disable
    if not already:
        entry = set_workspace_disabled(entry.workspace_id, disable)
    registry = load_registry()
    label = display_label(entry, registry)
    token = selector_argument(entry, registry)
    warning, mirror_drifted = _sync_workspace_mirror(
        entry, disabled=disable, reason=reason,
    )
    term.step(
        'ok',
        f'workspace {state_word}' + (' (already)' if already else ''),
        detail=f'{label} ({entry.root_path})',
        stream=sys.stdout,
    )
    if warning:
        term.step('warn', warning, stream=sys.stderr)
    if disable:
        term.summary(
            'recall, indexing, watching, and hooks skip this workspace until '
            f'`daecore enable {token}`',
            stream=sys.stdout,
        )
    else:
        term.summary(
            'a running daemon rescans this workspace to catch up file '
            'changes; without one, the next daemon start sweeps it. If a '
            'full refresh ran while it was disabled, run `daecore refresh` '
            'in the workspace to restore its rows.',
            stream=sys.stdout,
        )
    # The registry flip stands (it is authoritative), but a failed mirror
    # write leaves the root's hooks and CLI fence on the stale state. That is
    # detected drift, not an operator-approved partial plan, and scripts must
    # see the distinct non-zero exit.
    return exit_codes.DRIFT if mirror_drifted else exit_codes.OK


def cmd_disable(args):
    """Toggle Daecore hook + MCP activity OFF without removing files.

    Bare form: durable installation-wide disable sentinel at
    `~/.daecore/disabled`; memory store untouched. Also stops the singleton
    daemon, and re-verifies it is stopped even when the sentinel was already
    set — the sentinel and the live daemon are independent state, so a
    repeat call still checks and repairs the daemon rather than trusting the
    earlier attempt. With a workspace selector, flips that workspace's
    registry availability flag instead. Reverse with `daecore enable`.
    """
    if getattr(args, 'workspace', None):
        return _cmd_workspace_availability(args, disable=True)
    from daecore.enablement import disable as lifecycle_disable

    project_root = Path.cwd().resolve()
    scope = 'user'
    reason = getattr(args, 'reason', None)

    def _transition():
        return lifecycle_disable(
            scope=scope,
            project_root=project_root,
            reason=reason,
        )

    label = 'Disable Daecore'
    transition_expected = _sentinel_transition_expected(
        scope=scope,
        project_root=project_root,
        target_disabled=True,
    )
    if transition_expected:
        return _run_lifecycle_transition(
            label=label,
            action='disable',
            sentinel_stage='Creating disabled state',
            daemon_stage='Stopping daemon',
            daemon_stage_detail='waiting for shutdown',
            transition=_transition,
            daemon_control=daemon_control.stop_disabled_daemon,
        )

    results = _transition()
    if any(result.status == 'created' for result in results):
        return _run_lifecycle_transition(
            label=label,
            action='disable',
            sentinel_stage='Creating disabled state',
            daemon_stage='Stopping daemon',
            daemon_stage_detail='waiting for shutdown',
            transition=_transition,
            daemon_control=daemon_control.stop_disabled_daemon,
            results=results,
        )
    daemon_result = _reconcile_daemon_for_noop(
        scope=scope,
        results=results,
        daemon_control=daemon_control.stop_disabled_daemon,
    )
    return _render_lifecycle_results(
        label, results, action='disable', daemon_result=daemon_result,
    )


def cmd_enable(args):
    """Re-enable Daecore hooks + MCP server by removing the disable sentinel.

    Bare form removes the installation-wide sentinel, then restarts and verifies
    the daemon even when already enabled. With a workspace selector, re-enables
    that workspace's registry availability flag instead.
    """
    if getattr(args, 'workspace', None):
        return _cmd_workspace_availability(args, disable=False)
    from daecore.cli.commands.restart import cmd_restart
    from daecore.enablement import enable as lifecycle_enable

    project_root = Path.cwd().resolve()
    scope = 'user'

    def _transition():
        return lifecycle_enable(scope=scope, project_root=project_root)

    def _restart():
        from daecore.enablement import sentinel_state

        with term.child_flow(stream=sys.stdout) as flow:
            rc = cmd_restart(args, flow=flow)
        if rc == exit_codes.OK and sentinel_state(scope='user') != 'enabled':
            return DaemonControlResult(
                'error', 'enable state changed or became unreadable during restart',
            )
        return DaemonControlResult(
            'started' if rc == exit_codes.OK else 'error',
            'daemon restarted and verified' if rc == exit_codes.OK else
            'daemon restart failed; inspect the error above and retry `daecore enable`',
        )

    return _run_lifecycle_transition(
        label='Enable Daecore',
        action='enable',
        sentinel_stage='Removing disabled state',
        daemon_stage='Restarting daemon',
        daemon_stage_detail='waiting for verified health',
        transition=_transition,
        daemon_control=_restart,
    )
