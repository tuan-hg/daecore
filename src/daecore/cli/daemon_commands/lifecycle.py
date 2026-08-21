"""Lifecycle transitions: the enable/disable verbs, sentinel result
rendering, and the daemon stop/start legs of a lifecycle change."""
from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

from daecore import envconf, term
from daecore.cli import exit_codes

_LIFECYCLE_STATUS = {
    'created': 'ok',
    'removed': 'ok',
    'noop': 'skip',
    'dry-run-create': 'info',
    'dry-run-remove': 'info',
    'error': 'fail',
}


@dataclass(frozen=True)
class DaemonControlResult:
    """Outcome of the singleton-daemon leg of a lifecycle transition."""

    status: str
    detail: str


def _render_lifecycle_results(
    label: str,
    results,
    *,
    action: str,
    daemon_result: DaemonControlResult | None = None,
) -> int:
    """Render static sentinel results for dry-runs and no-op transitions.

    `daemon_result` carries a same-call daemon reconciliation outcome for a
    sentinel no-op (see `_reconcile_daemon_for_noop`). The sentinel not
    changing does not mean the daemon already matched its intent — a prior
    invocation may have flipped the sentinel and then failed to stop/start
    the daemon — so this still has to gate the final verdict rather than
    rubber-stamping "nothing changed".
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
                detail=_sentinel_held_note(
                    action
                ),
                stream=sys.stdout,
            )
            term.summary(
                f'sentinel already {past}; daemon {daemon_action} failed',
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
    dry_run = any(str(r.status).startswith('dry-run-') for r in results)
    for r in results:
        status = _LIFECYCLE_STATUS.get(r.status, 'info')
        term.step(
            status, f'{r.scope}  {r.status}',
            detail=f'{r.target_path}  {r.detail}', stream=sys.stdout,
        )
        if r.status == 'error':
            errors += 1
    term.summary(
        'lifecycle preview failed'
        if errors and dry_run
        else 'lifecycle change failed'
        if errors
        else 'lifecycle preview ready · no changes applied'
        if dry_run
        else 'lifecycle state updated',
        ok=errors == 0,
        stream=sys.stdout,
    )
    return exit_codes.FAILED if errors else exit_codes.OK


def _reconcile_daemon_for_noop(
    *,
    scope: str,
    dry_run: bool,
    results,
    daemon_control,
) -> DaemonControlResult | None:
    """Verify + repair daemon state when a live transition changed nothing.

    A no-op on the sentinel is not a no-op on the daemon: the live daemon
    does not continuously enforce the sentinel file, so a prior invocation
    could have flipped it and then failed to stop/start the daemon, leaving
    the two out of sync. Every non-dry-run invocation touching the 'user'
    scope re-verifies the daemon against the sentinel's intent, even when
    the sentinel itself needed no change this call. `daemon_control` (one of
    `_stop_daemon_for_lifecycle` / `_start_daemon_for_lifecycle`) already
    checks live state before acting, so calling it here is cheap when the
    daemon already matches intent.
    """
    if dry_run or scope not in ('user', 'all') or not results:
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
    from daecore.sentinel.lifecycle import is_disabled

    scopes = ('user', 'project') if scope == 'all' else (scope,)
    return any(
        is_disabled(
            scope=requested_scope,
            project_root=project_root if requested_scope == 'project' else None,
        ) != target_disabled
        for requested_scope in scopes
    )


def _sentinel_held_note(action: str) -> str:
    """State what the written sentinel already guarantees on a partial failure.

    The sentinel leg runs first and is durable. When only the daemon leg
    fails, a bare process-level error reads as "the command did not work" and
    invites a second attempt at something already done, so the verdict has to
    name the half that holds.
    """
    if action == 'disable':
        return (
            'the disabled sentinel is in place; hooks, MCP, and daemon '
            'startups are fenced — only live-process shutdown is unconfirmed'
        )
    return (
        'the disabled sentinel is removed; hooks, MCP, and daemon startups '
        'are unfenced — only the live daemon is unconfirmed'
    )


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
            errors.append(_sentinel_held_note(action))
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
    if not any(result.status == changed_status for result in results):
        flow.finish('complete', detail=f'already {past}; nothing changed')
        return exit_codes.OK

    detail = past
    if daemon_result is not None:
        detail += '; daemon healthy' if action == 'enable' else '; daemon stopped'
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
    daemon_control,
    results=None,
) -> int:
    """Run one real toggle through a single live lifecycle row."""
    with term.lifecycle(label, stream=sys.stdout) as flow:
        if results is None:
            flow.stage('apply', sentinel_stage)
            results = transition()

        daemon_result = None
        # Reconcile whenever THIS call touched user scope, not only when the
        # sentinel value changed on this call: the live daemon does not
        # continuously enforce the sentinel, so a user-scope result of
        # 'noop' can still mean the daemon is out of sync with it (a prior
        # invocation's stop/start leg failed after its sentinel write
        # succeeded). `daemon_control` already checks live state first, so
        # this is cheap when nothing actually needs to move.
        if any(result.scope == 'user' for result in results):
            flow.stage('apply', daemon_stage, detail=daemon_stage_detail)
            daemon_result = daemon_control()
        return _finish_lifecycle_transition(
            flow,
            action=action,
            results=results,
            daemon_result=daemon_result,
        )


#: Wait budget for the port going down after termination could not be
#: confirmed. A host slow enough to lose the process-exit race is slow enough
#: that the default probe window is the wrong thing to judge it by.
_DEGRADED_TCP_DOWN_TIMEOUT_SEC = 15.0
#: A disable sentinel can make Daecore release its listener between the first
#: TCP probe and the health/pidfile ownership reads. Give that narrow race one
#: short settle window without making a genuinely foreign port stall the CLI.
_IDENTITY_SETTLE_TIMEOUT_SEC = 1.0


#: Exit budget for the PROCESS after its port already went down. The port
#: going down proves the listener is gone, not the process; a daemon reported
#: 'stopped' while provably alive would leave it untracked once the pidfile
#: clears. Mirrors restart_commands._DEGRADED_PROCESS_EXIT_TIMEOUT_SEC.
_DEGRADED_PROCESS_EXIT_TIMEOUT_SEC = 10.0


def _drop_stale_pidfile(mcp_launcher) -> None:
    """Remove a pidfile whose recorded process is provably gone.

    A pidfile outliving its daemon is not inert: pids are reused, so a later
    lifecycle command can read it, find the recycled pid alive, and treat an
    unrelated process as the daemon. Only a pid proven dead is cleared --
    anything unreadable or still running is left exactly as found.
    """
    try:
        pidfile = mcp_launcher._read_pidfile()
        if not pidfile:
            return
        pid = int(pidfile["pid"])
    except (KeyError, TypeError, ValueError, OSError):
        return
    if mcp_launcher._process_alive(pid):
        return
    try:
        mcp_launcher._pidfile_path().unlink(missing_ok=True)
    except OSError:
        pass


def _preserve_shutdown_identity(mcp_launcher, *, pid: int, host: str, port: int) -> None:
    """Retain a durable handle when an owned daemon released its listener but lived.

    ``cmd_serve`` removes the ordinary pidfile when its HTTP main thread
    unwinds.  Watchdog or another non-daemon worker can still keep the process
    alive after that cleanup.  Re-publishing the captured identity under the
    lifecycle lease prevents an exit-1 stop from losing the only actionable
    process handle; the disable sentinel simultaneously prevents a replacement
    daemon from racing this recovery record.
    """
    import json

    path = mcp_launcher._pidfile_path()
    payload = {
        'host': host,
        'pid': int(pid),
        'port': int(port),
        'state': 'shutdown-incomplete',
    }
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + '.tmp')
        tmp.write_text(json.dumps(payload, sort_keys=True), encoding='utf-8')
        tmp.replace(path)
    except OSError:
        # The returned error still names the captured PID. Persistence is
        # defense-in-depth and must never hide the primary shutdown verdict.
        pass


def _stop_daemon_for_lifecycle() -> DaemonControlResult:
    """Stop the owned singleton and hold off racing daemon startups."""
    from daecore.daemon.lifecycle_gate import (
        LifecycleGateError,
        LifecycleMode,
        acquire_lifecycle_lease,
    )
    from daecore.scripts import mcp_launcher

    try:
        attempt = acquire_lifecycle_lease(
            LifecycleMode.MAINTENANCE,
            operation='disable',
            timeout_sec=float(envconf.get('DAECORE_LAUNCHER_SPAWN_BUDGET_SEC')),
        )
    except (LifecycleGateError, OSError, TypeError, ValueError) as exc:
        return DaemonControlResult(
            'error',
            f'could not acquire lifecycle control: {type(exc).__name__}: {exc}',
        )
    if attempt.lease is None:
        return DaemonControlResult(
            'error',
            attempt.decision.reason or 'another lifecycle operation is active',
        )

    lease = attempt.lease
    try:
        _url, host, port, _explicit_url = mcp_launcher._resolve_daemon_url()
        if not mcp_launcher._tcp_alive(host, port):
            _drop_stale_pidfile(mcp_launcher)
            return DaemonControlResult('absent', f'{host}:{port} was not running')

        health = mcp_launcher._read_daemon_health(host, port)
        health_owned = mcp_launcher._health_claims_daecore(health)
        pidfile_owned = mcp_launcher._pidfile_claims_daemon(host, port)
        if not health_owned and not pidfile_owned:
            if mcp_launcher._wait_for_tcp_down(
                host, port, _IDENTITY_SETTLE_TIMEOUT_SEC,
            ):
                _drop_stale_pidfile(mcp_launcher)
                return DaemonControlResult(
                    'absent',
                    f'{host}:{port} went away before ownership could be verified',
                )
            return DaemonControlResult(
                'unowned',
                f'a process on {host}:{port} does not identify as Daecore '
                'and was left running',
            )

        # Freeze the owned process identity before graceful drain.  The drain
        # can unwind the HTTP main thread, whose finally block removes
        # daemon.pid, while watchdog/native workers still keep Python alive.
        # Reading the pidfile after drain turns that dangerous half-shutdown
        # into ``pid is None`` and used to report success on port closure alone.
        pid = mcp_launcher._pidfile_daemon_pid(host, port)
        if pid is None and isinstance(health, dict):
            try:
                health_pid = int(health.get('pid'))
            except (TypeError, ValueError):
                health_pid = 0
            if health_pid > 0 and mcp_launcher._process_alive(health_pid):
                pid = health_pid

        if health_owned:
            mcp_launcher._request_daemon_replace(host, port)
        # The contract an operator can observe is the endpoint, not the
        # process table. A termination that could not be confirmed inside its
        # own poll budget is therefore not yet a failure: a loaded host can
        # take longer to tear a process down than to release its listener, so
        # the port is asked -- with a wider budget -- before any verdict.
        terminated = pid is not None and mcp_launcher._terminate_pid(pid)
        port_down = (
            mcp_launcher._wait_for_tcp_down(host, port)
            if terminated
            else mcp_launcher._wait_for_tcp_down(
                host, port, _DEGRADED_TCP_DOWN_TIMEOUT_SEC
            )
        )
        if not port_down:
            if not terminated:
                return DaemonControlResult(
                    'error',
                    f'daemon pid {pid} did not terminate and {host}:{port} is '
                    f'still reachable',
                )
            return DaemonControlResult(
                'error',
                f'{host}:{port} remained reachable after shutdown',
            )
        if pid is None:
            # Ownership was proven and the graceful replace settled the port,
            # but no process identity was capturable before the drain (pidfile
            # endpoint mismatch, health without a pid field). The contract an
            # operator observes is the endpoint: report stopped with the
            # caveat instead of demanding intervention on a daemon that is
            # gone — an 'error' here made `daecore disable` exit 1 after a
            # clean shutdown.
            return DaemonControlResult(
                'stopped',
                f'{host}:{port} is down; the daemon process identity was '
                'unavailable before drain, so process exit was not verified',
            )
        if not terminated and not mcp_launcher._wait_for_process_down(
            pid, _DEGRADED_PROCESS_EXIT_TIMEOUT_SEC,
        ):
            # The port settled but the process did not. Reporting 'stopped'
            # here would exit 0 with a live daemon, and clearing the pidfile
            # would discard the only remaining handle on it — the exact state
            # `_drop_stale_pidfile` promises never to create. The pidfile
            # stays and the operator gets the pid.
            _preserve_shutdown_identity(
                mcp_launcher, pid=pid, host=host, port=port,
            )
            return DaemonControlResult(
                'error',
                f'daemon pid {pid} released {host}:{port} but did not exit; '
                f'the pidfile was kept or restored as a recovery identity — '
                f'stop pid {pid} manually, then re-run',
            )
        try:
            mcp_launcher._pidfile_path().unlink(missing_ok=True)
        except OSError:
            pass
        if not terminated:
            return DaemonControlResult(
                'stopped',
                f'{host}:{port} is down; pid {pid} exited after its own '
                f'termination poll timed out',
            )
        return DaemonControlResult('stopped', f'{host}:{port} is down')
    except Exception as exc:  # noqa: BLE001 - convert process faults to CLI state
        return DaemonControlResult(
            'error',
            f'daemon shutdown failed: {type(exc).__name__}: {exc}',
        )
    finally:
        lease.release()


def _start_daemon_for_lifecycle() -> DaemonControlResult:
    """Start or adopt the trusted singleton after enable removes its sentinel."""
    from daecore.daemon.spawn_guard import daemon_spawn_refusal
    from daecore.scripts import mcp_launcher

    try:
        refusal = daemon_spawn_refusal()
        if refusal is not None:
            return DaemonControlResult(
                'error',
                getattr(refusal, 'reason', '') or 'daemon startup is refused',
            )
        _url, host, port, explicit_url = mcp_launcher._resolve_daemon_url()
        if mcp_launcher._daemon_alive_and_trusted(
            host,
            port,
            explicit_url=explicit_url,
        ):
            return DaemonControlResult('running', f'{host}:{port} was already healthy')
        if mcp_launcher._tcp_alive(host, port):
            if not mcp_launcher._recover_untrusted_daemon(host, port):
                return DaemonControlResult(
                    'error',
                    f'{host}:{port} could not be replaced safely',
                )
            return DaemonControlResult('started', f'{host}:{port} is healthy')
        if not mcp_launcher._spawn_and_wait_with_backoff(host, port, explicit_url):
            return DaemonControlResult(
                'error',
                f'{host}:{port} did not become healthy',
            )
        return DaemonControlResult('started', f'{host}:{port} is healthy')
    except Exception as exc:  # noqa: BLE001 - convert process faults to CLI state
        return DaemonControlResult(
            'error',
            f'daemon startup failed: {type(exc).__name__}: {exc}',
        )


def _resolve_workspace_token(token: str):
    """Resolve a workspace selector (id first, then unique display name)."""
    from daecore.workspace.registry import load_registry

    try:
        registry = load_registry()
    except ValueError as exc:
        return None, str(exc)
    if not registry.workspaces:
        return None, (
            'no workspace registered — run `daecore absorb <path>` first'
        )
    entry = registry.get(token)
    if entry is None:
        matches = [w for w in registry.workspaces if w.display_name == token]
        if len(matches) > 1:
            ids = ', '.join(w.workspace_id for w in matches)
            return None, (
                f'workspace name {token!r} is ambiguous ({ids}) — use the '
                'workspace id'
            )
        entry = matches[0] if matches else None
    if entry is None:
        available = ', '.join(
            f'{w.workspace_id} ({w.display_name})' for w in registry.workspaces
        )
        return None, f'unknown workspace {token!r}. Registered: {available}'
    return entry, None


def _sync_workspace_mirror(entry, *, disabled: bool, reason=None, dry_run=False):
    """Reconcile the registry-owned mirror at `<root>/.daecore/disabled`.

    The mirror exists for the no-import hook layer (JS hooks and the MCP
    transport probe the filesystem without loading daecore); the registry flag
    is authoritative. Returns ``(warning, drifted)``: a missing root is a
    plain warning (nothing to mirror, ``drifted`` False); a WRITE failure sets
    ``drifted`` True — the hooks and the CLI fence in that root now disagree
    with the registry, so the verb must report detected drift. Doctor's
    workspace-registry check flags the same drift durably.
    """
    from daecore.sentinel.lifecycle import disable as sentinel_disable
    from daecore.sentinel.lifecycle import enable as sentinel_enable

    root = Path(entry.root_path)
    if not root.exists():
        return (
            f'workspace root {root} is missing; the registry flag still applies',
            False,
        )
    try:
        if disabled:
            sentinel_disable(
                scope='project',
                project_root=root,
                reason=reason or f'workspace {entry.display_name} disabled',
                dry_run=dry_run,
            )
        else:
            sentinel_enable(scope='project', project_root=root, dry_run=dry_run)
    except Exception as exc:  # noqa: BLE001 - surfaced as DRIFT + Doctor evidence
        return (
            f'could not update the workspace sentinel mirror at '
            f'{root / ".daecore" / "disabled"}: {exc}; hooks and CLI verbs in '
            f'this root still follow the stale mirror — re-run the command or '
            f'`daecore doctor` once the path is writable',
            True,
        )
    return (None, False)


def _cmd_workspace_availability(args, *, disable: bool) -> int:
    """`daecore disable <workspace>` / `daecore enable <workspace>`."""
    from daecore.workspace.registry import set_workspace_disabled

    token = str(getattr(args, 'workspace', '') or '').strip()
    dry_run = bool(getattr(args, 'dry_run', False))
    reason = getattr(args, 'reason', None)
    entry, error = _resolve_workspace_token(token)
    if entry is None:
        term.step('fail', error, stream=sys.stderr)
        return exit_codes.FAILED

    state_word = 'disabled' if disable else 'enabled'
    if dry_run:
        term.step(
            'info',
            f'would mark workspace {state_word}',
            detail=f'{entry.display_name} ({entry.workspace_id})',
            stream=sys.stdout,
        )
        return exit_codes.OK
    already = entry.disabled == disable
    if not already:
        entry = set_workspace_disabled(entry.workspace_id, disable)
    warning, mirror_drifted = _sync_workspace_mirror(
        entry, disabled=disable, reason=reason,
    )
    term.step(
        'ok',
        f'workspace {state_word}' + (' (already)' if already else ''),
        detail=f'{entry.display_name} ({entry.workspace_id})',
        stream=sys.stdout,
    )
    if warning:
        term.step('warn', warning, stream=sys.stderr)
    if disable:
        term.summary(
            'recall, indexing, watching, and hooks skip this workspace until '
            f'`daecore enable {entry.display_name}`',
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
    import daecore.cli.daemon_commands as _pkg
    from daecore.sentinel.lifecycle import disable as lifecycle_disable

    project_root = Path.cwd().resolve()
    scope = 'user'
    dry_run = bool(getattr(args, 'dry_run', False))
    reason = getattr(args, 'reason', None)

    def _transition():
        return lifecycle_disable(
            scope=scope,
            project_root=project_root,
            reason=reason,
            dry_run=dry_run,
        )

    label = 'Disable Daecore (preview)' if dry_run else 'Disable Daecore'
    transition_expected = not dry_run and _sentinel_transition_expected(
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
            daemon_control=_pkg._stop_daemon_for_lifecycle,
        )

    results = _transition()
    if not dry_run and any(result.status == 'created' for result in results):
        return _run_lifecycle_transition(
            label=label,
            action='disable',
            sentinel_stage='Creating disabled state',
            daemon_stage='Stopping daemon',
            daemon_stage_detail='waiting for shutdown',
            transition=_transition,
            daemon_control=_pkg._stop_daemon_for_lifecycle,
            results=results,
        )
    daemon_result = _reconcile_daemon_for_noop(
        scope=scope,
        dry_run=dry_run,
        results=results,
        daemon_control=_pkg._stop_daemon_for_lifecycle,
    )
    return _render_lifecycle_results(
        label, results, action='disable', daemon_result=daemon_result,
    )


def cmd_enable(args):
    """Re-enable Daecore hooks + MCP server by removing the disable sentinel.

    Bare form: removes the installation-wide sentinel, starts the singleton
    daemon, and re-verifies it is running even when the sentinel was already
    absent — the sentinel and the live daemon are independent state, so a
    repeat call still checks and repairs the daemon rather than trusting the
    earlier attempt. With a workspace selector, re-enables that workspace's
    registry availability flag instead. Inverse of `daecore disable`.
    Idempotent on already-enabled scopes.
    """
    if getattr(args, 'workspace', None):
        return _cmd_workspace_availability(args, disable=False)
    import daecore.cli.daemon_commands as _pkg
    from daecore.sentinel.lifecycle import enable as lifecycle_enable

    project_root = Path.cwd().resolve()
    scope = 'user'
    dry_run = bool(getattr(args, 'dry_run', False))

    def _transition():
        return lifecycle_enable(
            scope=scope,
            project_root=project_root,
            dry_run=dry_run,
        )

    label = 'Enable Daecore (preview)' if dry_run else 'Enable Daecore'
    transition_expected = not dry_run and _sentinel_transition_expected(
        scope=scope,
        project_root=project_root,
        target_disabled=False,
    )
    if transition_expected:
        return _run_lifecycle_transition(
            label=label,
            action='enable',
            sentinel_stage='Removing disabled state',
            daemon_stage='Starting daemon',
            daemon_stage_detail='waiting for health',
            transition=_transition,
            daemon_control=_pkg._start_daemon_for_lifecycle,
        )

    results = _transition()
    if not dry_run and any(result.status == 'removed' for result in results):
        return _run_lifecycle_transition(
            label=label,
            action='enable',
            sentinel_stage='Removing disabled state',
            daemon_stage='Starting daemon',
            daemon_stage_detail='waiting for health',
            transition=_transition,
            daemon_control=_pkg._start_daemon_for_lifecycle,
            results=results,
        )
    daemon_result = _reconcile_daemon_for_noop(
        scope=scope,
        dry_run=dry_run,
        results=results,
        daemon_control=_pkg._start_daemon_for_lifecycle,
    )
    return _render_lifecycle_results(
        label, results, action='enable', daemon_result=daemon_result,
    )
