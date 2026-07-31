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
        action = 'enabled' if 'enable' in label and 'disable' not in label else 'disabled'
        if daemon_result is not None and daemon_result.status == 'error':
            term.step(
                'fail', 'daemon reconciliation', detail=daemon_result.detail,
                stream=sys.stdout,
            )
            # The sentinel leg is durable and already holds; only the live
            # process is unaccounted for. Saying so keeps a failed retry from
            # reading as "disable never took effect".
            term.step(
                'info', 'lifecycle state',
                detail=_sentinel_held_note(
                    'disable' if action == 'disabled' else 'enable'
                ),
                stream=sys.stdout,
            )
            term.summary(
                f'sentinel already {action}; daemon reconciliation failed',
                ok=False, stream=sys.stdout,
            )
            return exit_codes.FAILED
        if daemon_result is not None and daemon_result.status in ('stopped', 'started'):
            # The sentinel needed no change, but the daemon was out of sync
            # with it (a prior run's stop/start leg failed) — surface the
            # repair so a quiet "nothing changed" verdict never hides that
            # the daemon actually moved this time.
            term.step(
                'ok', f'daemon {daemon_result.status}', detail=daemon_result.detail,
                stream=sys.stdout,
            )
        term.summary(f'already {action} — nothing changed', stream=sys.stdout)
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
            return DaemonControlResult(
                'error',
                f'{host}:{port} is bound but Daecore ownership is not proven',
            )

        if health_owned:
            mcp_launcher._request_daemon_replace(host, port)
        # The contract an operator can observe is the endpoint, not the
        # process table. A termination that could not be confirmed inside its
        # own poll budget is therefore not yet a failure: a loaded host can
        # take longer to tear a process down than to release its listener, so
        # the port is asked -- with a wider budget -- before any verdict.
        pid = mcp_launcher._pidfile_daemon_pid(host, port)
        terminated = pid is None or mcp_launcher._terminate_pid(pid)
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
        if not terminated and not mcp_launcher._wait_for_process_down(
            pid, _DEGRADED_PROCESS_EXIT_TIMEOUT_SEC,
        ):
            # The port settled but the process did not. Reporting 'stopped'
            # here would exit 0 with a live daemon, and clearing the pidfile
            # would discard the only remaining handle on it — the exact state
            # `_drop_stale_pidfile` promises never to create. The pidfile
            # stays and the operator gets the pid.
            return DaemonControlResult(
                'error',
                f'daemon pid {pid} released {host}:{port} but did not exit; '
                f'the pidfile was kept — stop pid {pid} manually, then re-run',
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


def cmd_disable(args):
    """Toggle Daecore hook + MCP activity OFF without removing files.

    Durable disable sentinel file at `~/.daecore/disabled` (user scope) or
    `<project>/.daecore/disabled` (project scope). Memory store untouched.
    User/all scope also stops the singleton daemon, and re-verifies it is
    stopped even when the sentinel was already set — the sentinel and the
    live daemon are independent state, so a repeat call still checks and
    repairs the daemon rather than trusting the earlier attempt. Reverse
    with `daecore enable`.
    """
    import daecore.cli.daemon_commands as _pkg
    from daecore.sentinel.lifecycle import disable as lifecycle_disable

    project_root = Path(getattr(args, 'project_root', None) or Path.cwd()).resolve()
    scope = getattr(args, 'scope', 'user')
    dry_run = bool(getattr(args, 'dry_run', False))
    reason = getattr(args, 'reason', None)

    def _transition():
        return lifecycle_disable(
            scope=scope,
            project_root=project_root,
            reason=reason,
            dry_run=dry_run,
        )

    label = 'daecore disable (dry-run)' if dry_run else 'daecore disable'
    transition_expected = not dry_run and _sentinel_transition_expected(
        scope=scope,
        project_root=project_root,
        target_disabled=True,
    )
    if transition_expected:
        return _run_lifecycle_transition(
            label=label,
            action='disable',
            sentinel_stage='Create disabled state',
            daemon_stage='Stop daemon',
            daemon_stage_detail='waiting for shutdown',
            transition=_transition,
            daemon_control=_pkg._stop_daemon_for_lifecycle,
        )

    results = _transition()
    if not dry_run and any(result.status == 'created' for result in results):
        return _run_lifecycle_transition(
            label=label,
            action='disable',
            sentinel_stage='Create disabled state',
            daemon_stage='Stop daemon',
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
    return _render_lifecycle_results(label, results, daemon_result=daemon_result)


def cmd_enable(args):
    """Re-enable Daecore hooks + MCP server by removing the disable sentinel.

    User/all scope also starts the singleton daemon, and re-verifies it is
    running even when the sentinel was already absent — the sentinel and the
    live daemon are independent state, so a repeat call still checks and
    repairs the daemon rather than trusting the earlier attempt. Inverse of
    `daecore disable`. Idempotent on already-enabled scopes.
    """
    import daecore.cli.daemon_commands as _pkg
    from daecore.sentinel.lifecycle import enable as lifecycle_enable

    project_root = Path(getattr(args, 'project_root', None) or Path.cwd()).resolve()
    scope = getattr(args, 'scope', 'user')
    dry_run = bool(getattr(args, 'dry_run', False))

    def _transition():
        return lifecycle_enable(
            scope=scope,
            project_root=project_root,
            dry_run=dry_run,
        )

    label = 'daecore enable (dry-run)' if dry_run else 'daecore enable'
    transition_expected = not dry_run and _sentinel_transition_expected(
        scope=scope,
        project_root=project_root,
        target_disabled=False,
    )
    if transition_expected:
        return _run_lifecycle_transition(
            label=label,
            action='enable',
            sentinel_stage='Remove disabled state',
            daemon_stage='Start daemon',
            daemon_stage_detail='waiting for health',
            transition=_transition,
            daemon_control=_pkg._start_daemon_for_lifecycle,
        )

    results = _transition()
    if not dry_run and any(result.status == 'removed' for result in results):
        return _run_lifecycle_transition(
            label=label,
            action='enable',
            sentinel_stage='Remove disabled state',
            daemon_stage='Start daemon',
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
    return _render_lifecycle_results(label, results, daemon_result=daemon_result)
