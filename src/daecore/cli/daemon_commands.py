"""Daemon, lifecycle, status, update, and doctor CLI commands."""
from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from daecore import envconf, term
from daecore.cli import data, exit_codes, machine
from daecore.cli.common import _load_config, _load_daemon_config
from daecore.daemon.identity import runtime_fingerprint
from daecore.security.keys import (
    bootstrap_master_key,
    derive_project_key,
    validate_master_key_against_existing_artifacts,
)
from daecore.setup.fs_probe import read_virtualization_ack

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
            daemon_control=_stop_daemon_for_lifecycle,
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
            daemon_control=_stop_daemon_for_lifecycle,
            results=results,
        )
    daemon_result = _reconcile_daemon_for_noop(
        scope=scope,
        dry_run=dry_run,
        results=results,
        daemon_control=_stop_daemon_for_lifecycle,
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
            daemon_control=_start_daemon_for_lifecycle,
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
            daemon_control=_start_daemon_for_lifecycle,
            results=results,
        )
    daemon_result = _reconcile_daemon_for_noop(
        scope=scope,
        dry_run=dry_run,
        results=results,
        daemon_control=_start_daemon_for_lifecycle,
    )
    return _render_lifecycle_results(label, results, daemon_result=daemon_result)


def cmd_version(args):
    """Print the daecore version + last N hot-swap updates.

    Reads update events from ``~/.daecore/daemon_events.jsonl`` so the
    operator can see which side-by-side venvs landed and when, without
    chasing pipx logs.  Doctor stays silent on healthy updates; this
    surface is the explicit "what happened recently" view.
    """
    from daecore.daemon.auto_update import read_update_history

    version = _daecore_version()
    term.header('daecore version', stream=sys.stdout)
    # The version string stays bare in `detail` so a human (or a scrape that
    # reads this surface) gets `daecore X.Y.Z` without ANSI in the way.
    term.step('info', 'installed', detail=f'daecore {version}', stream=sys.stdout)
    limit = int(getattr(args, 'limit', 5) or 5)
    history = read_update_history(limit=limit)
    if not history:
        term.step('skip', 'update history', detail='no auto-update events recorded',
                  stream=sys.stdout)
        term.summary('version details ready', stream=sys.stdout)
        return exit_codes.OK
    arrow = term.arrow(sys.stdout)
    term.step('info', 'recent updates', detail='newest first', stream=sys.stdout)
    for record in history:
        ts = record.get('timestamp', '?')
        ver = record.get('target_version', '?')
        term.step('ok', f'{ts}  {arrow}  {ver}', stream=sys.stdout)
    term.summary('version details ready', stream=sys.stdout)
    return exit_codes.OK


_STATUS_JSON_SCHEMA = 1


def _read_served_generation() -> tuple[int | None, float | None]:
    """The served index generation and when its pointer was installed.

    Reads the generation pointer directly rather than the daemon's ``/health``
    snapshot: the generation is a property of the INDEX, not of the daemon, so
    it must still answer after a `daecore refresh` with no daemon running —
    which is precisely when an operator checks whether the rebuild landed.

    The index location honours ``DAECORE_INDEX`` and otherwise takes the
    installation default. A ``[index] path`` relocation declared in a
    ``daecore.toml`` is not resolved here: ``status`` loads no config, and
    reporting nothing is the correct degrade — the daemon's ``/health``
    reflects the real configured location for that case.

    Tolerant: the pointer read RAISES in the fail-closed state (generations
    activated, pointer unusable), and `status` must report rather than crash.
    """
    from daecore.storage.index_generations import (
        observed_index_base,
        served_generation_state,
    )

    return served_generation_state(observed_index_base())


def _fmt_generation(number: int, last_flip: float | None) -> str:
    """``7 (flipped 2h 15m ago)`` — the served generation and its flip age."""
    import time

    from daecore.doctor.live_status import _fmt_duration

    if not last_flip:
        return str(number)
    age = time.time() - float(last_flip)
    if age < 0:
        return str(number)
    return f'{number} (flipped {_fmt_duration(age)} ago)'


def cmd_status(args):
    """Report per-scope enabled/disabled state + memory-store presence.

    Read-only.  `--live` switches to an htop-style refresh-every-1s view
    of the daemon's operational surface sourced from `/health` plus
    on-disk fallback artifacts.  Plain `daecore status` keeps the
    lifecycle disabled/enabled view; `--json` emits the same shape
    machine-readably.
    """
    if getattr(args, 'live', False):
        if getattr(args, 'json', False):
            machine.emit_error(
                '--live cannot be combined with --json; --live is an interactive '
                'refreshing view, --json emits a single machine snapshot. Use plain '
                '`daecore status --json`.',
                schema_version=_STATUS_JSON_SCHEMA,
            )
            return exit_codes.USAGE
        from daecore.doctor.live_status import run_live
        refresh_sec = float(getattr(args, 'refresh', 1.0) or 1.0)
        return run_live(refresh_sec=refresh_sec)

    as_json = bool(getattr(args, 'json', False))
    def _gather_status():
        from daecore.sentinel.lifecycle import status as lifecycle_status

        project_root = Path(getattr(args, 'project_root', None) or Path.cwd()).resolve()
        report = lifecycle_status(project_root=project_root)

        # --- Daemon visibility panel ---
        from daecore.doctor.live_status import build_snapshot as _build_snap
        _snap = _build_snap()
        _daemon_alive = bool(_snap.get('alive'))
        _d_host = _snap.get('host') or '127.0.0.1'
        _d_port = _snap.get('port') or 7424
        _d_accel = _snap.get('accelerator') or {}
        _d_accel_label = _d_accel.get('label') or 'CPU'
        _d_models_warm = _snap.get('models_warm')
        _d_models_str = (
            'ready'
            if _d_models_warm
            else ('cold' if _d_models_warm is not None else '-')
        )
        _d_countdown = _snap.get('idle_countdown_sec')
        _d_locked = _snap.get('locked') or {}
        _maintenance = _snap.get('maintenance')
        if not _maintenance:
            from daecore.daemon.maintenance.status import read_maintenance_status

            _maintenance = read_maintenance_status().as_dict()
        # Residency observability: per-model warmth from /health, plus the durable
        # daemon skip marker (a deferred background rebuild). The marker is
        # home-scoped and independent of daemon liveness, read through the shared
        # tolerant reader as the consuming seam.
        _d_model_residency = _snap.get('model_residency')
        from daecore.operations import resource_posture as _resource_posture
        _residency_skip = _resource_posture.read_daemon_residency_skip(None)
        # Served index generation. Read from the pointer on disk, NOT from the
        # daemon snapshot: the generation is a property of the index, so it
        # must still report after a refresh with no daemon running — the same
        # shape as the durable residency-skip marker above.
        _generation, _last_flip = _read_served_generation()
        return (
            report,
            project_root,
            _daemon_alive,
            _d_host,
            _d_port,
            _d_accel_label,
            _d_models_warm,
            _d_models_str,
            _d_countdown,
            _d_locked,
            _maintenance,
            _d_model_residency,
            _residency_skip,
            _generation,
            _last_flip,
        )

    gathered_ok, gathered = machine.guard_json_call(
        _gather_status,
        enabled=as_json,
        schema_version=_STATUS_JSON_SCHEMA,
    )
    if not gathered_ok:
        return exit_codes.FAILED
    assert gathered is not None
    (
        report,
        project_root,
        _daemon_alive,
        _d_host,
        _d_port,
        _d_accel_label,
        _d_models_warm,
        _d_models_str,
        _d_countdown,
        _d_locked,
        _maintenance,
        _d_model_residency,
        _residency_skip,
        _generation,
        _last_flip,
    ) = gathered

    # Compact residency-skip JSON: only the neutral note + timestamp cross the
    # machine surface — never the decision's raw vram/ram telemetry.
    _residency_skip_json = (
        {
            'recorded_at': _residency_skip.get('recorded_at'),
            'note': _residency_skip.get('note'),
        }
        if isinstance(_residency_skip, dict)
        else None
    )

    if as_json:
        payload = {
            'daemon': {
                'alive': _daemon_alive,
                'host': _d_host if _daemon_alive else None,
                'port': _d_port if _daemon_alive else None,
                'accelerator': _d_accel_label if _daemon_alive else None,
                'models_warm': _d_models_warm if _daemon_alive else None,
                'idle_countdown_sec': _d_countdown if _daemon_alive else None,
                'locked': _d_locked if _daemon_alive else None,
            },
            # Residency observability. Top-level (not under `daemon`) so the
            # exact-dict `daemon` contract stays intact; additive, so the
            # envelope schema_version is unchanged. model_residency reflects the
            # live daemon; skip is a durable marker independent of liveness.
            'residency': {
                'model_residency': _d_model_residency if _daemon_alive else None,
                'skip': _residency_skip_json,
            },
            # Served index generation. Top-level for the same reason as
            # `residency`: the `daemon` object is pinned by exact-dict
            # equality, so an additive field must not land inside it. Both
            # members are None before anything is published and in the
            # fail-closed state where the pointer no longer resolves.
            'generation': {
                'number': _generation,
                'last_flip': _last_flip,
            },
            'maintenance': _maintenance,
            'user': {
                'disabled': report.user_disabled,
                'sentinel_path': str(report.user_sentinel),
                'sentinel_state': report.user_sentinel_state,
            },
            'project': {
                'disabled': report.project_disabled,
                'sentinel_path': str(report.project_sentinel) if report.project_sentinel else None,
                'sentinel_state': report.project_sentinel_state,
                'project_root': str(project_root),
            },
            'daecore_home': str(report.daecore_home),
            'memory_store_present': report.memory_store_present,
            'notes': report.notes,
        }
        machine.emit_success(payload, schema_version=_STATUS_JSON_SCHEMA)
        return exit_codes.OK

    term.header('daecore status', stream=sys.stdout)

    if _daemon_alive:
        from daecore.doctor.live_status import _fmt_duration as _dfmt
        from daecore.doctor.live_status import _fmt_model_residency
        term.panel('daemon', [
            ('state', 'running', ('green',)),
            ('bind', f'{_d_host}:{_d_port}'),
            ('accelerator', _d_accel_label),
            # ``models_warm`` is the compatibility name for the
            # embedder+searcher readiness predicate. Model-by-model residency
            # is rendered separately and includes the lazily loaded reranker.
            ('recall path', _d_models_str),
            ('model residency', _fmt_model_residency(_d_model_residency)),
            ('idle shutdown in', _dfmt(_d_countdown)),
            (
                'store',
                'locked — run `daecore doctor`'
                if _d_locked.get('active') else 'available',
            ),
        ], stream=sys.stdout)
    else:
        term.step('skip', 'daemon', detail='not running', stream=sys.stdout)

    if _maintenance.get('active'):
        maintenance_rows = [
            ('operation', _maintenance.get('operation') or 'unknown'),
            ('posture', _maintenance.get('posture') or 'not yet recorded'),
            (
                'daemon at entry',
                'running'
                if _maintenance.get('daemon_was_running') is True
                else (
                    'stopped'
                    if _maintenance.get('daemon_was_running') is False
                    else 'not yet recorded'
                ),
            ),
            ('phase', _maintenance.get('phase') or 'unknown'),
            ('integrity', _maintenance.get('integrity') or 'unknown'),
        ]
        if _maintenance.get('frozen_at'):
            maintenance_rows.append(('frozen at', _maintenance['frozen_at']))
        if _maintenance.get('detail'):
            maintenance_rows.append(('detail', _maintenance['detail']))
        term.panel('maintenance', maintenance_rows, stream=sys.stdout)

    # Durable residency-skip marker: a background rebuild the daemon deferred
    # because the host could not fit the models. Neutral one-liner — no path, no
    # telemetry — independent of daemon liveness.
    if isinstance(_residency_skip, dict):
        term.step(
            'info', 'background index rebuild deferred',
            detail='run `daecore refresh` to perform it',
            stream=sys.stdout,
        )

    # One aligned block; a deliberately disabled scope is an operator choice,
    # not a failure — it renders as plain state, with the re-enable action as
    # a single hint below. Sentinel paths stay in --json (diagnostic detail).
    def _scope_cell(state):
        # An unreadable sentinel must render as the fault it is: every gated
        # surface is failing closed on this exact probe, so 'enabled' here
        # would contradict the refusals that point at this command.
        if state == 'indeterminate':
            return 'unreadable — failing closed'
        return 'disabled' if state == 'disabled' else 'enabled'

    env_rows = [
        ('home', str(report.daecore_home)),
        ('memory store', 'present' if report.memory_store_present else 'absent'),
        ('user scope', _scope_cell(report.user_sentinel_state)),
    ]
    # Served generation belongs to the environment panel, not the daemon panel:
    # it is an on-disk property and must render whether or not a daemon is up.
    if _generation is not None:
        env_rows.append(('generation', _fmt_generation(_generation, _last_flip)))
    project_disabled = report.project_disabled and report.project_sentinel is not None
    if report.project_sentinel is not None:
        env_rows.append(
            ('project scope', _scope_cell(report.project_sentinel_state)),
        )
    term.panel('environment', env_rows, stream=sys.stdout)
    disabled_scopes = [name for name, off in (
        ('user', report.user_disabled), ('project', project_disabled)) if off]
    if disabled_scopes:
        term.step('info', f"{' and '.join(disabled_scopes)} scope disabled",
                  detail='re-enable with `daecore enable`', stream=sys.stdout)

    for note in report.notes:
        term.step('info', note, stream=sys.stdout)
    term.summary('status ready', stream=sys.stdout)
    return exit_codes.OK

def _resolve_idle_timeout(argparse_default: int) -> int:
    """Resolve idle-timeout with env > daecore.toml [daemon] > argparse default.

    Precedence (highest to lowest):
      1. DAECORE_IDLE_TIMEOUT_SEC environment variable
      2. [daemon].idle_timeout_sec in daecore.toml
      3. argparse default (28800 = 8h)
    Value 0 disables idle shutdown regardless of source.
    """
    import os as _os
    # Env presence wins, but only when actually set — envconf returns
    # the registry default for unset, which would collapse the precedence
    # chain (env > toml > argparse). Read the raw env directly for the
    # presence check + isolate coercion errors so the warning message
    # surfaces the invalid value verbatim.
    if 'DAECORE_IDLE_TIMEOUT_SEC' in _os.environ:
        raw = _os.environ['DAECORE_IDLE_TIMEOUT_SEC']
        try:
            return int(raw)
        except ValueError:
            term.step(
                'warn', f'DAECORE_IDLE_TIMEOUT_SEC={raw!r} is not an integer',
                detail='falling back to daecore.toml or the command default',
                stream=sys.stderr,
            )
    try:
        cfg = _load_config(None)
        if cfg.daemon.idle_timeout_sec is not None:
            return cfg.daemon.idle_timeout_sec
    except Exception:
        pass
    return argparse_default


class _ProjectKeyCache:
    """Thread-safe lazy cache of derived project keys for daemon lifetime.

    Cache is in-process only; the keys never persist to disk. Held in
    a module-level singleton so the daemon hot path (recall, remember)
    can derive once per process-life per project.
    """

    def __init__(self) -> None:
        self._master_key: bytes | None = None
        self._cache: dict[str, bytes] = {}
        self._lock = __import__('threading').RLock()

    def set_master(self, master_key: bytes | None) -> None:
        with self._lock:
            self._master_key = master_key
            # Master rotation MUST invalidate per-project derivations.
            self._cache.clear()

    def get_project_key(self, project_id: str) -> bytes:
        with self._lock:
            if self._master_key is None:
                raise RuntimeError(
                    'project key requested before master key bootstrap; '
                    'call bootstrap_master_key(config) first.'
                )
            cached = self._cache.get(project_id)
            if cached is not None:
                return cached
            derived = derive_project_key(self._master_key, project_id)
            self._cache[project_id] = derived
            return derived

    def has_master(self) -> bool:
        with self._lock:
            return self._master_key is not None

    def clear(self) -> None:
        with self._lock:
            self._master_key = None
            self._cache.clear()


# Module-level singleton — accessed by the daemon hot path; tests rely
# on the explicit clear() handle.
_PROJECT_KEY_CACHE = _ProjectKeyCache()


def _preflight_embed_warmup() -> None:
    """Fire a synthetic embed call to amortize ONNX InferenceSession init.

    Deferred import of daecore.server keeps this helper patchable from
    tests without forcing server module-level code to run at import time.
    Best-effort: any exception logs a single warning and returns.
    """
    try:
        from daecore.server import _embed as _server_embed
        _server_embed("warmup")
    except Exception as exc:
        term.step(
            'warn', 'pre-flight embedder warmup skipped', detail=str(exc),
            stream=sys.stderr,
        )


def _preflight_warmup() -> None:
    """Warm both inference engines on one startup thread, before traffic.

    Embedder first, then the write-classifier, so both ONNX sessions are
    constructed sequentially in the quiet pre-traffic window — not lazily on
    the WAL drainer under concurrent recall load, the native heap-corruption
    window. Sequential construction on this single thread also avoids the two
    sessions racing each other's build. Both steps are individually fail-soft.
    """
    _preflight_embed_warmup()
    try:
        from daecore.memory.engine import warm_write_classifier
        warm_write_classifier()
    except Exception as exc:  # noqa: BLE001 — classifier warmup is best-effort
        term.step(
            'warn', 'pre-flight classifier warmup skipped', detail=str(exc),
            stream=sys.stderr,
        )


def _ensure_daemon_store_filesystems(config) -> None:
    """Guard the system and effective store homes before daemon store use."""
    from daecore.paths import effective_home, home
    from daecore.storage.fs_safety import ensure_active_store_fs

    homes: list[Path] = []
    for candidate in (home(), effective_home(config)):
        if candidate not in homes:
            homes.append(candidate)
    ack_present = read_virtualization_ack() is not None
    for candidate in homes:
        ensure_active_store_fs(candidate, ack_present=ack_present)


def cmd_serve(args):
    """Acquire the external startup lease, then enter the daemon lifecycle."""
    import json
    import os

    from daecore.daemon.lifecycle_gate import (
        LifecycleGateError,
        LifecycleMode,
        acquire_lifecycle_lease,
    )
    from daecore.daemon.spawn_guard import (
        maintenance_artifact_spawn_refusal,
        render_daemon_spawn_refusal,
        user_disabled_spawn_refusal,
    )
    from daecore.daemon.uninstall_transaction import (
        INSTALL_TRANSACTION_ENV_VAR,
        RecoveryStatus,
        completed_uninstall_allows_install_start,
        recover_uninstall_transaction,
    )
    from daecore.paths import home

    # A crashed committed full uninstall owns startup semantically even after
    # its process-scoped OS lease is released. Recover it before competing for
    # startup; a verified full-uninstall tombstone returns ``uninstalled`` and
    # deliberately does not revive the daemon. Scoped recovery never fences
    # startup because it leaves the shared daemon intact.
    install_transaction_id = os.environ.pop(INSTALL_TRANSACTION_ENV_VAR, None)
    recovery = recover_uninstall_transaction()
    install_start_allowed = completed_uninstall_allows_install_start(
        install_transaction_id,
        require_home=home(),
    )
    if not recovery.spawn_allowed and not install_start_allowed:
        data.emit(json.dumps(recovery.as_dict(), sort_keys=True), stream=sys.stderr)
        return (
            exit_codes.OK
            if recovery.status is RecoveryStatus.UNINSTALLED
            else exit_codes.FAILED
        )

    durable_maintenance = maintenance_artifact_spawn_refusal()
    if durable_maintenance is not None:
        render_daemon_spawn_refusal(durable_maintenance)
        return exit_codes.FAILED

    disabled = user_disabled_spawn_refusal()
    if disabled is not None:
        render_daemon_spawn_refusal(disabled)
        return exit_codes.OK

    try:
        attempt = acquire_lifecycle_lease(
            LifecycleMode.STARTUP,
            operation='serve',
        )
    except (LifecycleGateError, OSError) as exc:
        data.emit(json.dumps({
            'kind': 'daecore.lifecycle.maintenance',
            'active': True,
            'mode': None,
            'operation': 'serve',
            'retryable': True,
            'reason': f'lifecycle control unavailable: {type(exc).__name__}: {exc}',
        }, sort_keys=True), stream=sys.stderr)
        return exit_codes.FAILED
    if attempt.lease is None:
        payload = {
            'kind': 'daecore.lifecycle.maintenance',
            **attempt.decision.as_dict(),
        }
        data.emit(json.dumps(payload, sort_keys=True), stream=sys.stderr)
        # A peer startup is equivalent to the existing daemon.lock race: the
        # launcher waits for that peer's pidfile. Destructive maintenance is a
        # real refusal and must stay non-zero.
        return (
            exit_codes.OK
            if attempt.decision.mode is LifecycleMode.STARTUP
            else exit_codes.FAILED
        )
    try:
        # The startup lease closes the check-to-start race. A durable intent
        # left by a dead coordinator has no live lease, so it must be checked
        # again after startup ownership is acquired and before daemon state is
        # touched.
        durable_maintenance = maintenance_artifact_spawn_refusal()
        if durable_maintenance is not None:
            render_daemon_spawn_refusal(durable_maintenance)
            return exit_codes.FAILED
        return _cmd_serve_with_lifecycle_lease(args, startup_lease=attempt.lease)
    finally:
        # The pidfile writer normally releases this immediately after
        # publication. This idempotent fallback covers every earlier return,
        # SystemExit, bind failure, and server-start exception.
        attempt.lease.release()


def _cmd_serve_with_lifecycle_lease(args, *, startup_lease):
    """`daecore serve` — run the MCP server as a singleton HTTP daemon.

    Localhost-bind is enforced unless `--allow-remote` is explicit:
    the daemon has no auth/CSRF and exposes the full write surface
    (`remember`, conflict tools), so a non-loopback bind on an
    untrusted network leaks durable agent memory.

    Idle shutdown: self-exits after `--idle-timeout-sec` with no
    in-flight requests so the host doesn't hold an idle ONNX model.
    The auto-spawn launcher resurrects on the next client call.

    Transport is `streamable-http`; clients reach the same MCP tool
    surface via `http://<host>:<port>/mcp` (see MCPServer's
    `streamable_http_path`).
    """
    import json as _json
    import os as _os
    import socket as _socket
    import time as _time

    host = args.host
    port = args.port
    idle_timeout = _resolve_idle_timeout(args.idle_timeout_sec)

    pidfile = Path(args.pidfile).expanduser() if args.pidfile else _default_pidfile_path()

    # Singleton guard — must run before the bind probe so that a pre-existing
    # daemon owning the port produces a clean exit rather than an OSError.
    rc = _check_singleton(host, port, pidfile)
    if rc is not None:
        return rc

    # Acquire the daemon.lock contention primitive. This is what `runtime.health()`
    # reads to distinguish UP / STARTING / ORPHAN. Without acquisition, a live
    # daemon registers as ORPHAN (pid file present, no lock holder) and the
    # state machine is meaningless. Acquire BEFORE the bind probe so a racing
    # second-daemon start that beats the pidfile write still fails fast here.
    # The `with` block guarantees release on every exit path — including the
    # SystemExit branches below — so the docstring contract in
    # `daemon/lock.py` ("held for entire lifetime") holds in every scenario,
    # not only when the process dies.
    from daecore.daemon.lock import LockHeldError, acquire_exclusive
    from daecore.paths import home as _daecore_home_fn
    _lock_path = _daecore_home_fn() / 'daemon.lock'
    try:
        with acquire_exclusive(_lock_path):
            # Master key bootstrap — runs before the bind probe so a
            # keystore-unreachable failure short-circuits the daemon
            # start with the operator-visible
            # F-encstore-keychain-unreachable-at-startup error before
            # any pidfile or socket allocation.
            # Load daecore's OWN config once (global config + index + index-
            # matched embedder in global mode; the cwd workspace config in
            # single-repo mode). Used for the master key, the serving-config
            # seed, the scheduler, and the reconciler home so they all agree.
            try:
                _daemon_cfg = _load_daemon_config()
            except Exception as exc:  # noqa: BLE001
                # Surface the failure — a silent None here would quietly revert
                # the served config + scheduler + reconciler to the launch-context
                # config with no operator signal as to why.
                term.step(
                    'warn', 'could not load the daemon config',
                    detail=f'{exc}; falling back to the launch-context config',
                    stream=sys.stderr,
                )
                _daemon_cfg = None
            from daecore.storage.fs_safety import StoreFsUnsafeError
            try:
                _ensure_daemon_store_filesystems(_daemon_cfg)
            except StoreFsUnsafeError as exc:
                term.step(
                    'fail', 'daemon store filesystem is unsafe', detail=str(exc),
                    stream=sys.stderr,
                )
                raise SystemExit(exit_codes.USAGE) from None
            _bootstrap_cfg = _daemon_cfg
            from daecore.security import lock_state as _lock_state
            from daecore.security.sqlcipher_keystore import KeystoreUnavailableError
            _lock_state.clear_locked()
            try:
                _master_key = bootstrap_master_key(_bootstrap_cfg)
                if _master_key is not None:
                    validate_master_key_against_existing_artifacts(
                        _bootstrap_cfg,
                        _master_key,
                    )
            except KeystoreUnavailableError as exc:
                from daecore.security.keys import (
                    encrypted_artifacts_present_for_config,
                )
                _encrypted_existing = encrypted_artifacts_present_for_config(
                    _bootstrap_cfg
                )
                if not _encrypted_existing:
                    term.step(
                        'fail', 'daemon keystore is unavailable', detail=str(exc),
                        stream=sys.stderr,
                    )
                    raise SystemExit(exit_codes.USAGE) from None
                _master_key = None
                _lock_state.set_locked(str(exc))
                term.step(
                    'warn', 'daemon started in locked diagnostic mode',
                    detail=(
                        'master key unavailable; health remains available, '
                        'content tools are refused. Check the OS keychain, then '
                        'run `daecore doctor`'
                    ),
                    stream=sys.stderr,
                )
            # In-process cache; per-project keys derive lazily on first
            # access. A None master means locked diagnostic mode; content
            # dispatch is refused before a backend can be selected.
            _PROJECT_KEY_CACHE.set_master(_master_key)
            # NOTE: the serving config (searcher, embedder, recall tools, and the
            # intent instructions) is resolved by server.lifecycle._get_config(),
            # which now loads daecore's own global config via _load_daemon_config.
            # No explicit _state._config seed is needed here — and importing
            # daecore.server this early would pull the heavy server package in
            # before the bind/warmup path.

            if host not in ('127.0.0.1', 'localhost', '::1'):
                if not getattr(args, 'allow_remote', False):
                    term.step(
                        'fail', 'remote daemon bind refused',
                        detail=(
                            f'{host} is outside localhost; the daemon has no auth or '
                            'CSRF protection and exposes memory writes'
                        ),
                        stream=sys.stderr,
                    )
                    term.fix_hint('daecore serve', stream=sys.stderr)
                    raise SystemExit(exit_codes.USAGE)
                term.step(
                    'warn', 'remote daemon bind',
                    detail=(
                        f'{host}; Daecore is single-user and has no auth or CSRF '
                        'protection'
                    ),
                    stream=sys.stderr,
                )

            # Fail-fast bind check — otherwise MCPServer can surface OSError deep
            # in uvicorn and leave a stale pidfile pointing at a dead daemon.
            probe = _socket.socket(_socket.AF_INET, _socket.SOCK_STREAM)
            probe.setsockopt(_socket.SOL_SOCKET, _socket.SO_REUSEADDR, 1)
            try:
                probe.bind((host, port))
            except OSError as e:
                term.step(
                    'fail', f'cannot bind {host}:{port}',
                    detail=(
                        f'{e}; another daemon may already be running. Check the '
                        'pidfile before stopping any process'
                    ),
                    stream=sys.stderr,
                )
                raise SystemExit(exit_codes.USAGE) from None
            finally:
                probe.close()

            term.step(
                'info', 'starting Daecore daemon',
                detail=(
                    f'pid={_os.getpid()} bind=http://{host}:{port}/mcp '
                    f'idle_timeout={idle_timeout}s pidfile={pidfile}'
                ),
                stream=sys.stderr,
            )

            # Inference warmup (embedder, then write-classifier) runs on a
            # background thread so it cannot block the bind-and-pidfile
            # readiness path. The launcher's TCP+pidfile probe has a fixed
            # budget; a cold ONNX model load (especially first-run download)
            # can exceed it and would otherwise fail auto-start hard. First
            # real recall/write may briefly wait on a model lock if warmup
            # hasn't finished — acceptable; orphan-proc accumulation from a
            # failed launcher is the worse outcome.
            if not _lock_state.snapshot().locked:
                import threading as _warmup_threading
                _warmup_threading.Thread(
                    target=_preflight_warmup,
                    name='daecore-warmup',
                    daemon=True,
                ).start()

            # Idle-shutdown watcher — wakes every 60s, calls `os._exit(0)` when
            # `(now - last_request_at) > idle_timeout` AND no in-flight requests.
            # The server module exposes `_last_request_at` + `_active_request_count`
            # for this purpose (added in the same commit as `run_http`).
            if idle_timeout > 0:
                _start_idle_watcher(idle_timeout, pidfile)

            # Heartbeat thread — writes wall-clock timestamp every 60s so downstream
            # tooling can compute offline duration without querying the daemon.
            last_seen_path = _default_last_seen_path()
            last_seen_path.parent.mkdir(parents=True, exist_ok=True)
            _start_heartbeat(last_seen_path)
            if not _lock_state.snapshot().locked:
                try:
                    _start_scheduler(config=_daemon_cfg or _load_config(args))
                except Exception as exc:  # noqa: BLE001 — background tasks must not block serve
                    term.step(
                        'warn', 'scheduler startup skipped', detail=str(exc),
                        stream=sys.stderr,
                    )

            # Reconciler loop — dispatches every registered reconciler
            # at the cadence resolved from env or default. The chain
            # integrity reconciler routes through BreachWatcher so any
            # detected break persists the recall-refuse sentinel; the
            # recall path reads the sentinel on every request, so the
            # writer side must run in production for the breach gate to
            # carry meaning. Startup failure must not block serve.
            if not _lock_state.snapshot().locked:
                try:
                    from daecore.paths import home as _resolve_daecore_home
                    _reconciler_home = (
                        _resolve_doctor_home(_daemon_cfg or _load_config(args))
                        or _resolve_daecore_home()
                    )
                    _start_reconciler_loop(
                        home=_reconciler_home,
                        master_key=_master_key,
                    )
                except Exception as exc:  # noqa: BLE001 — background tasks must not block serve
                    term.step(
                        'warn', 'reconciler loop startup skipped', detail=str(exc),
                        stream=sys.stderr,
                    )

            # Auto-reconcile executor — converges drift the boot pass detected
            # (schema/embedder/classifier), daemon-side and serialized under
            # `reconcile.lock`. Always-on (a core lifecycle guarantee, not a
            # maintenance opt-in); best-effort startup like the loops above.
            if not _lock_state.snapshot().locked:
                try:
                    _start_convergence_executor(args, _daemon_cfg or _load_config(args))
                except Exception as exc:  # noqa: BLE001 — background tasks must not block serve
                    term.step(
                        'warn', 'convergence executor startup skipped', detail=str(exc),
                        stream=sys.stderr,
                    )

            # Pidfile is written inside a startup thread that polls until the port is
            # actually bound. This ensures the launcher never reads a pidfile pointing
            # at a daemon that hasn't finished booting — the ownership check in
            # `_daemon_alive_and_trusted` only succeeds after the port is live.
            # `config` records the daemon's effective config IDENTITY (the global
            # registry path in global mode, else DAECORE_CONFIG) as a string — the
            # singleton-attach key both this daemon and the launcher compare against.
            _config_path = _effective_config_identity()
            _runtime_python = _os.environ.get('__PYVENV_LAUNCHER__') or sys.executable
            # Publish the daemon's EFFECTIVE per-tool timeout (env > config >
            # default) so the native-free relay can size its HTTP read timeout a
            # buffer ABOVE it. The relay imports zero daecore and cannot read the
            # config itself; without this field it falls back to env/default and
            # a config-only timeout bump would make a long-but-alive tool trip
            # the relay's unreachable path. Resolved via the SAME function the
            # tool runtime uses, so the two can never diverge.
            try:
                from daecore.server.tool_runtime import _resolve_timeout_seconds
                _tool_timeout = _resolve_timeout_seconds()
            except Exception:  # noqa: BLE001 — pidfile must stay best-effort
                _tool_timeout = None
            pidfile_data = {
                'pid': _os.getpid(),
                'host': host,
                'port': port,
                'started_at': _time.time(),
                'idle_timeout_sec': idle_timeout,
                'tool_timeout_sec': _tool_timeout,
                'version': _daecore_version(),
                'runtime_fingerprint': runtime_fingerprint(),
                'python_executable': _runtime_python,
                'config': _config_path,
            }
            if _runtime_python != sys.executable:
                pidfile_data['process_executable'] = sys.executable

            def _write_pidfile_after_bind():
                import socket as _sock
                import time as _t
                try:
                    deadline = _t.monotonic() + 30.0
                    bound = False
                    while _t.monotonic() < deadline:
                        try:
                            with _sock.create_connection((host, port), timeout=1.0):
                                bound = True
                                break
                        except OSError:
                            _t.sleep(0.1)
                    if not bound:
                        # The port never came live within the bind window — the daemon
                        # is non-functional. Publishing a pidfile here would advertise a
                        # daemon that isn't serving; consumers already treat a TCP-dead
                        # pidfile as stale, but not writing one is strictly cleaner.
                        term.step(
                            'warn', f'{host}:{port} was not live within 30s',
                            detail='skipping pidfile write', stream=sys.stderr,
                        )
                        return
                    pidfile.parent.mkdir(parents=True, exist_ok=True)
                    try:
                        # Write-then-rename for atomicity — a launcher reading the
                        # pidfile mid-write must never see a partial JSON document.
                        tmp = pidfile.with_suffix('.tmp')
                        tmp.write_text(_json.dumps(pidfile_data, indent=2, default=str))
                        tmp.replace(pidfile)
                    except OSError as e:
                        term.step(
                            'warn', f'cannot write pidfile {pidfile}', detail=str(e),
                            stream=sys.stderr,
                        )
                finally:
                    # This closes the startup-vs-uninstall race: maintenance
                    # cannot begin until bind/pidfile publication settles, and
                    # the running daemon does not hold this external lease for
                    # its lifetime.
                    startup_lease.release()

            import threading as _threading
            _threading.Thread(
                target=_write_pidfile_after_bind,
                name='daecore-pidfile-writer',
                daemon=True,
            ).start()

            try:
                from daecore.server import run_http
                run_http(host=host, port=port)
            finally:
                try:
                    pidfile.unlink(missing_ok=True)
                except OSError:
                    pass
    except LockHeldError:
        # Another daemon is in the bind/startup window. Exit cleanly so the
        # launcher's wait-for-pidfile retry resolves against the live daemon
        # without producing a confusing OSError.
        term.step(
            'info', 'another daemon instance owns startup',
            detail=f'{_lock_path} is held; exiting', stream=sys.stderr,
        )
        return exit_codes.OK


def _default_pidfile_path():
    """Default daemon pidfile: $DAECORE_HOME/daemon.pid or ~/.daecore/daemon.pid.

    Co-locates with the queries.jsonl / memory store written by the
    server, so a `cat ~/.daecore/daemon.pid` doctor check just works.
    """
    from daecore.paths import home
    return home() / 'daemon.pid'


def _default_last_seen_path():
    """Heartbeat file: $DAECORE_HOME/daemon.last_seen or ~/.daecore/daemon.last_seen."""
    from daecore.paths import home
    return home() / 'daemon.last_seen'


def _effective_config_identity():
    """Config identity for the daemon pidfile + singleton-attach check.

    In GLOBAL multi-workspace mode (a `~/.daecore/config.toml` registry exists)
    every workspace's daemon is the SAME singleton serving the shared global
    index — so the identity is the global registry path, NOT each workspace's
    launch `DAECORE_CONFIG`. Stamping this into the pidfile AND comparing against
    it on both the daemon (`_check_singleton`) and launcher adoption sides lets
    workspace B reuse the daemon workspace A spawned instead of thrashing on
    differing `DAECORE_CONFIG`. Single-repo mode keeps the launch-config guard
    (returns `DAECORE_CONFIG`), so a stray config leak is still refused there.
    """
    from daecore.paths import home
    registry = home() / 'config.toml'
    if registry.is_file():
        return str(registry)
    cfg = envconf.get('DAECORE_CONFIG')
    return str(cfg) if cfg is not None else None


def _check_singleton(host: str, port: int, pidfile: Path) -> int | None:
    """Check whether a daemon is already running on host:port.

    Reads the pidfile and validates the running daemon's ownership.
    Returns an exit code to short-circuit `cmd_serve`, or None to continue.

    Exit codes:
      0 — daemon already running with matching interpreter + config; nothing to do.
      2 — pidfile claims a different interpreter or config; manual intervention needed.
      None — no valid daemon found; proceed with clean start.
    """
    import json as _json
    import os as _os
    import socket as _socket

    try:
        data = _json.loads(pidfile.read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return None  # absent or corrupt — clean start

    try:
        pid = int(data['pid'])
        claimed_host = str(data['host'])
        claimed_port = int(data['port'])
    except (KeyError, TypeError, ValueError):
        return None  # unreadable shape — treat as stale

    # Check process liveness
    alive = False
    if pid > 0:
        if _os.name == 'nt':
            import ctypes as _ctypes
            kernel32 = _ctypes.WinDLL('kernel32', use_last_error=True)
            handle = kernel32.OpenProcess(0x1000, False, pid)
            if handle:
                kernel32.CloseHandle(handle)
                alive = True
            elif _ctypes.get_last_error() == 5:
                alive = True
        else:
            try:
                _os.kill(pid, 0)
                alive = True
            except PermissionError:
                alive = True
            except OSError:
                pass

    if not alive:
        return None  # stale pidfile — clean start

    # Check interpreter match
    claimed_python = data.get('python_executable')
    if claimed_python:
        try:
            same_env = Path(claimed_python).expanduser().resolve() == Path(sys.executable).expanduser().resolve()
            if not same_env and _os.name == 'nt':
                # pythonw.exe vs python.exe in same dir counts as same env
                cp = Path(claimed_python).expanduser()
                lp = Path(sys.executable).expanduser()
                python_bins = {'python.exe', 'pythonw.exe'}
                if cp.name.lower() in python_bins and lp.name.lower() in python_bins:
                    try:
                        same_env = cp.resolve().parent == lp.resolve().parent
                    except OSError:
                        same_env = cp.parent == lp.parent
        except OSError:
            same_env = False
    else:
        same_env = True  # no executable recorded — treat as match

    # Check config match — against the effective identity (global registry in
    # global mode) so two workspaces sharing one global daemon don't read as
    # "different config" and refuse to reuse it.
    claimed_config = data.get('config')
    expected_config = _effective_config_identity()
    if expected_config and claimed_config:
        try:
            config_match = (
                Path(claimed_config).expanduser().resolve()
                == Path(expected_config).expanduser().resolve()
            )
        except OSError:
            config_match = str(claimed_config) == str(expected_config)
    else:
        config_match = True  # one or both absent — no conflict to declare

    if not same_env or not config_match:
        term.step(
            'fail', 'pidfile claims a different interpreter or config',
            detail=f'refusing to start; manually clear {pidfile} to override',
            stream=sys.stderr,
        )
        return 2

    # Check TCP liveness — is the daemon actually serving?
    tcp_alive = False
    try:
        with _socket.create_connection((claimed_host, claimed_port), timeout=2.0):
            tcp_alive = True
    except OSError:
        pass

    if tcp_alive and claimed_host == host and claimed_port == port:
        term.step(
            'info', 'daemon already running',
            detail=f'{claimed_host}:{claimed_port} (pid {pid}); exiting',
            stream=sys.stdout,
        )
        return 0

    # Pidfile present but TCP dead — stale; proceed
    return None


def _start_heartbeat(last_seen_path: Path, cadence_sec: int = 60, stop_event=None) -> None:
    """Spawn a daemon thread that writes wall-clock time to last_seen_path every cadence_sec.

    The file contains a single float (seconds since epoch) written atomically
    via rename. Downstream tooling computes offline duration as
    `time.time() - float(last_seen_path.read_text())`.
    """
    import threading as _threading
    import time as _time

    def _beat():
        while True:
            if stop_event is not None and stop_event.is_set():
                break
            try:
                tmp = last_seen_path.with_suffix('.tmp')
                tmp.write_text(str(_time.time()), encoding='utf-8')
                tmp.replace(last_seen_path)
            except OSError:
                pass
            for _ in range(cadence_sec * 10):
                if stop_event is not None and stop_event.is_set():
                    return
                _time.sleep(0.1)

    t = _threading.Thread(target=_beat, name='daecore-heartbeat', daemon=True)
    t.start()


def _replay_scheduler_if_due(scheduler) -> list[str]:
    """Run due scheduler work without tracing an idle cadence poll."""
    if not scheduler.has_overdue():
        return []

    from daecore.daemon.maintenance.quiescence import background_mutation_unit

    with background_mutation_unit("daemon-scheduler") as admitted:
        return scheduler.replay_overdue() if admitted else []


def _start_scheduler(
    *,
    config=None,
    stop_event=None,
    wake_sec: float = 300.0,
):
    """Start daemon background task scheduling.

    Registers up to three background tasks behind independent enablement
    flags; starts the loop thread when at least one task is registered.

    Tasks:
      ``auto_update_poll``        — gated on ``update.auto``; interval from
                                    ``DEFAULT_POLL_INTERVAL_SEC``.
      ``memory_decay``            — gated on ``maintenance.decay_enabled``
                                    (DEFAULT-OFF); calls ``apply_decay``.
      ``coactivation_synthesis``  — gated on ``maintenance.synthesis_enabled``
                                    (DEFAULT-OFF); calls
                                    ``synthesize_coactivations``.

    The maintenance tasks resolve their ``MemoryStore`` lazily at each fire
    rather than constructing one at registration time, mirroring the pattern
    used by the rest of the daemon (no store singleton in ``cmd_serve``).
    Each maintenance callback is also wrapped fail-soft: any exception is
    logged and re-raised so the scheduler's own retry logic sets a near-term
    retry_ts rather than scheduling a full-interval wait.
    """
    import logging as _logging
    import threading as _threading
    import time as _time

    from daecore.daemon.auto_update import (
        DEFAULT_POLL_INTERVAL_SEC,
        auto_update_enabled,
        run_auto_update_check,
    )
    from daecore.daemon.maintenance.quiescence import background_mutation_unit
    from daecore.daemon.scheduler import Scheduler, default_state_path

    if config is None:
        config = _load_config(None)

    _au_enabled = auto_update_enabled(config=config)
    _maint = getattr(config, 'maintenance', None)
    _decay_enabled = getattr(_maint, 'decay_enabled', False)
    _synthesis_enabled = getattr(_maint, 'synthesis_enabled', False)
    _interval_sec = getattr(_maint, 'interval_sec', 86400)

    # Nothing to do — return None, no thread started.
    if not (_au_enabled or _decay_enabled or _synthesis_enabled):
        return None

    _log = _logging.getLogger(__name__)
    scheduler = Scheduler(default_state_path())

    def _admitted_task(name, callback):
        def _run():
            with background_mutation_unit(name) as admitted:
                if not admitted:
                    raise RuntimeError(
                        f"background operation {name!r} was deferred by maintenance"
                    )
                return callback()

        return _run

    if _au_enabled:
        scheduler.register(
            'auto_update_poll',
            DEFAULT_POLL_INTERVAL_SEC,
            _admitted_task(
                'auto-update',
                lambda: run_auto_update_check(config=config),
            ),
        )

    if _decay_enabled:
        def _decay_task():
            from daecore.memory import MemoryStore
            from daecore.memory.decay import apply_decay
            try:
                store = MemoryStore(config)
                result = apply_decay(store, apply=True)
                _log.info(
                    "daecore maintenance [memory_decay]: checked=%d decayed=%d applied=%s",
                    result['checked'], result['decayed'], result['applied'],
                )
            except Exception as exc:
                _log.error(
                    "daecore maintenance [memory_decay]: failed — %s: %s",
                    type(exc).__name__, exc,
                )
                raise

        scheduler.register(
            'memory_decay',
            float(_interval_sec),
            _admitted_task('memory-decay', _decay_task),
        )

    if not envconf.get('DAECORE_ARTIFACT_PRUNE_DISABLED'):
        def _prune_task():
            from daecore.paths import home
            from daecore.storage.janitor import execute_prune, plan_prune
            try:
                report = execute_prune(plan_prune(home()))
                if report['deleted'] or report['skipped']:
                    _log.info(
                        "daecore maintenance [artifact_prune]: deleted=%d "
                        "skipped=%d bytes=%d",
                        report['deleted'], report['skipped'],
                        report['bytes_reclaimed'],
                    )
            except Exception as exc:
                _log.error(
                    "daecore maintenance [artifact_prune]: failed — %s: %s",
                    type(exc).__name__, exc,
                )
                raise

        scheduler.register(
            'artifact_prune',
            86400.0,
            _admitted_task('artifact-prune', _prune_task),
        )

    if _synthesis_enabled:
        def _synthesis_task():
            from daecore.memory import MemoryStore
            from daecore.memory.synthesis import synthesize_coactivations
            try:
                store = MemoryStore(config)
                created = synthesize_coactivations(store, apply=True)
                _log.info(
                    "daecore maintenance [coactivation_synthesis]: created=%d",
                    len(created),
                )
            except Exception as exc:
                _log.error(
                    "daecore maintenance [coactivation_synthesis]: failed — %s: %s",
                    type(exc).__name__, exc,
                )
                raise

        scheduler.register(
            'coactivation_synthesis',
            float(_interval_sec),
            _admitted_task('coactivation-synthesis', _synthesis_task),
        )

    _replay_scheduler_if_due(scheduler)

    _loop_cadence = max(1.0, min(float(wake_sec), float(DEFAULT_POLL_INTERVAL_SEC)))

    def _loop():
        while True:
            if stop_event is not None and stop_event.is_set():
                return
            _time.sleep(_loop_cadence)
            if stop_event is not None and stop_event.is_set():
                return
            _replay_scheduler_if_due(scheduler)

    t = _threading.Thread(target=_loop, name='daecore-scheduler', daemon=True)
    t.start()
    return scheduler


def _start_convergence_executor(
    args,
    config,
    *,
    initial_delay_sec: float = 8.0,
    cadence_sec: float = 300.0,
    stop_event=None,
):
    """Start the daemon-owned auto-reconcile executor thread.

    Converges drift the boot pass detected (schema / embedder / classifier)
    and retries backed-off rules on a slow cadence. ALWAYS started —
    convergence is a core lifecycle guarantee, not a maintenance opt-in like
    decay/synthesis, so it must not sit behind ``_start_scheduler``'s
    enablement gate. A DEDICATED thread rather than a scheduler task: the
    per-rule backoff state (`reconcile-failures.json`) already owns retry
    timing, so a scheduler `last_run` would be a second, conflicting source of
    truth. Each pass is drain-aware and serialized by `reconcile.lock`; the
    thread dies with the process (a force-close drain kills it mid-rule
    safely — see `daecore.daemon.convergence`).
    """
    import logging as _logging
    import threading as _threading
    import time as _time

    from daecore.daemon.convergence import run_convergence_pass
    from daecore.daemon.maintenance.quiescence import background_mutation_unit

    _log = _logging.getLogger(__name__)

    def _loop():
        # Let the boot drift snapshot land and warmup settle before the first
        # pass; a missed snapshot just no-ops the gate and the next cadence
        # picks it up.
        if stop_event is not None:
            if stop_event.wait(initial_delay_sec):
                return
        else:
            _time.sleep(initial_delay_sec)
        while True:
            try:
                with background_mutation_unit("package-convergence") as admitted:
                    if admitted:
                        result = run_convergence_pass(args, config=config)
                        if result.ran:
                            _log.info(
                                "daecore convergence: reconciled %s",
                                ", ".join(result.ran),
                            )
            except Exception as exc:  # noqa: BLE001 — a pass hiccup never kills the loop
                _log.warning(
                    "daecore convergence: pass skipped — %s: %s",
                    type(exc).__name__, exc,
                )
            if stop_event is not None:
                if stop_event.wait(cadence_sec):
                    return
            else:
                _time.sleep(cadence_sec)

    t = _threading.Thread(target=_loop, name='daecore-convergence', daemon=True)
    t.start()
    return t


def _daecore_version():
    """Best-effort version string for pidfile diagnostics."""
    try:
        from daecore._version import __version__
        return __version__
    except ImportError:
        return 'unknown'


RECONCILER_LOOP_DEFAULT_CADENCE_SEC: float = 60.0
"""How often the reconciler loop runs ``evaluate_all()``.

Sixty seconds is the contract: every reconciler evaluates at least
once per minute under steady state. Tests override via the
``cadence_sec`` parameter; operators override via the
``DAECORE_RECONCILER_CADENCE_SEC`` env var.
"""

RECONCILER_STATE_SNAPSHOT_FILENAME: str = 'reconciler_state.json'
"""Per-iteration snapshot file written under ``<home>/.archon/``.

``daecore report inspect reconcilers`` reads this file to surface the live
state of every registered reconciler without crossing a process
boundary. The file is rewritten atomically each iteration.
"""


def _write_reconciler_snapshot(home, registry):
    """Write the latest state of every registered reconciler to a JSON file.

    Best-effort: write failures are logged once but do not interrupt the
    loop. The file is the operator-facing read surface for ``daecore
    inspect reconcilers``; staleness of the file (mtime gap) is itself
    operator-observable.
    """
    from datetime import UTC, datetime
    archon_dir = Path(home) / '.archon'
    try:
        archon_dir.mkdir(parents=True, exist_ok=True)
    except OSError:
        return
    snapshot = {
        'snapshot_at': datetime.now(UTC).isoformat().replace('+00:00', 'Z'),
        'reconcilers': {},
    }
    # The registry tracks evaluations in append-order; pick the latest
    # per reconciler_id so the snapshot reflects current state, not
    # history.
    latest_by_id: dict[str, Any] = {}
    for evaluation in registry.recent_evaluations():
        latest_by_id[evaluation.reconciler_id] = evaluation
    # Include all registered reconcilers so the snapshot lists known
    # reconcilers with no evaluation yet as ``state: PENDING``.
    for reconciler in registry.all():
        rid = reconciler.reconciler_id
        evaluation = latest_by_id.get(rid)
        if evaluation is None:
            snapshot['reconcilers'][rid] = {
                'state': 'PENDING',
                'catalog_categories': list(reconciler.catalog_categories),
                'cadence': str(reconciler.cadence.value),
                'evaluated_at': None,
                'correlation_id': None,
                'detail': 'no evaluation yet',
                'drift_evidence': None,
            }
            continue
        snapshot['reconcilers'][rid] = {
            'state': evaluation.state.value,
            'catalog_categories': list(evaluation.catalog_categories),
            'cadence': str(reconciler.cadence.value),
            'evaluated_at': evaluation.timestamp.isoformat().replace('+00:00', 'Z'),
            'correlation_id': evaluation.correlation_id,
            'detail': evaluation.detail,
            'drift_evidence': evaluation.drift_evidence,
        }
    target = archon_dir / RECONCILER_STATE_SNAPSHOT_FILENAME
    tmp = target.with_suffix('.tmp')
    try:
        tmp.write_text(json.dumps(snapshot, indent=2, sort_keys=True), encoding='utf-8')
        tmp.replace(target)
    except OSError:
        pass


def _drain_archon_bus_if_pending(bus) -> int:
    """Drain queued Archon events without tracing empty one-second polls."""
    if bus.pending_count <= 0:
        return 0

    from daecore.daemon.maintenance.quiescence import background_mutation_unit

    with background_mutation_unit("archon-bus-drain") as admitted:
        return bus.drain() if admitted else 0


def _start_reconciler_loop(
    *,
    home,
    master_key,
    cadence_sec: float | None = None,
    stop_event=None,
    snapshot_each_iteration: bool = True,
):
    """Spawn the periodic reconciler-evaluation thread.

    Builds the default registry and dispatches ``evaluate_all()`` every
    ``cadence_sec``. When ``master_key`` is supplied, attaches the
    ``BreachWatcher`` + ``meta_store`` + every per-project backend to
    :class:`ChainIntegrityReconciler` so chain breaks detected by the
    loop persist the breach sentinel (the recall gate reads it).

    Returns the registry on success, ``None`` if startup failed. The
    returned registry is also stashed on the daemon-side server module
    (``daecore.server._reconciler_registry``) so in-process inspection
    works for tests; out-of-process operators read the snapshot file
    written each iteration.

    Failure modes:
      - encryption opted out (master_key is None): registry runs but
        chain integrity reconciler operates without storage attachments
        (still surfaces process-level signals like crash-mid-evaluation).
      - meta.enc / project store open fails: attach is best-effort; the
        loop runs without storage, retries opportunistically on next
        iteration.
      - evaluate_all() raises: caught per-iteration; loop continues.
    """
    import threading as _threading
    import time as _time

    from daecore.archon.breach import BreachWatcher
    from daecore.archon.bus import ArchonBus
    from daecore.archon.reconcilers import (
        ChainIntegrityReconciler,
        build_default_registry,
        subscribe_reconciler_audit,
    )

    home = Path(home)
    cadence = float(cadence_sec) if cadence_sec is not None else _resolve_reconciler_cadence()

    # Bus drives reconciler-state event flow + decision-audit
    # subscription. Without the Bus the reconcilers run but no
    # subscriber sees their evaluations and no decision audit is
    # wired, the documented audit guarantees are not exercised.
    bus = ArchonBus()

    registry = build_default_registry(bus=bus)

    # Attach storage + breach watcher to ChainIntegrityReconciler when
    # encryption-at-rest is enabled. Without these attachments the
    # reconciler runs but cannot detect chain breaks — the loop still
    # exercises the framework, but its breach-detection contract is
    # only fulfilled when storage is reachable.
    chain_reconciler = None
    for reconciler in registry.all():
        if isinstance(reconciler, ChainIntegrityReconciler):
            chain_reconciler = reconciler
            break
    meta_store_ref = None
    decision_audit_subscribed = False

    def _subscribe_decision_audit_once(meta_store) -> None:
        nonlocal decision_audit_subscribed
        if decision_audit_subscribed or meta_store is None:
            return
        try:
            from daecore.archon.decisions import DecisionLog, subscribe_decision_audit
            decision_log = DecisionLog(meta_store)
            subscribe_decision_audit(bus, decision_log)
            decision_audit_subscribed = True
        except Exception:
            # Bus stays attached even if audit-log construction fails;
            # later storage-retry iterations can try again.
            pass

    if chain_reconciler is not None:
        chain_reconciler.attach_breach_watcher(BreachWatcher(home))
        if master_key is not None:
            meta_store_ref = _attach_chain_storage(
                chain_reconciler, home=home, master_key=master_key
            )

    # Wire the decision-audit subscriber when the meta-store is
    # reachable. Subscribed before the drain thread starts so events
    # published during startup land in the audit log.
    recent_reconciler_evaluations: list = []
    _subscribe_decision_audit_once(meta_store_ref)

    # In-process reconciler-state sink. Bounded to recent N for
    # `daecore status --live` and tests; durable audit of state
    # transitions lives in the DecisionLog above when transitions
    # publish DECISION events.
    _MAX_RECENT_EVALUATIONS = 256

    def _record_recent(evaluation):
        recent_reconciler_evaluations.append(evaluation)
        # Bound the buffer so a long-running daemon doesn't grow it
        # without bound; oldest first.
        while len(recent_reconciler_evaluations) > _MAX_RECENT_EVALUATIONS:
            recent_reconciler_evaluations.pop(0)

    subscribe_reconciler_audit(bus, _record_recent)

    # Wire the DoctorSignalReconciler so it stops reporting the dead
    # "no doctor-findings supplier wired" IN_SYNC. Two halves:
    #   1. An EPHEMERAL findings-supplier. There is no persisted doctor-finding
    #      lifecycle store at this stage (the stuck>24h / aging>7d signals that
    #      need persisted opened_at/last_transition_at are deferred), so the
    #      supplier yields an empty snapshot list. That is enough to take the
    #      reconciler off the "no supplier" dead path; its live signal here is
    #      reconciler-state-drift, driven by the peer-state feed below.
    #   2. A peer-state feed: forward every RECONCILER_STATE event into
    #      record_reconciler_state, EXCEPT the DoctorSignalReconciler's own
    #      events — feeding its own state back would let the state-drift loop
    #      diverge against itself.
    from daecore.archon.reconcilers.doctor_signal import DoctorSignalReconciler
    doctor_signal_reconciler = None
    for _reconciler in registry.all():
        if isinstance(_reconciler, DoctorSignalReconciler):
            doctor_signal_reconciler = _reconciler
            break
    if doctor_signal_reconciler is not None:
        doctor_signal_reconciler.attach_findings_supplier(lambda: [])

        def _feed_peer_state(evaluation):
            rid = getattr(evaluation, 'reconciler_id', None)
            if not rid or rid == DoctorSignalReconciler.reconciler_id:
                return
            doctor_signal_reconciler.record_reconciler_state(rid, evaluation.state)

        subscribe_reconciler_audit(bus, _feed_peer_state)

    # Wire the two wrapper reconcilers to their live evidence sources so they
    # observe for real instead of self-reporting NOT_OBSERVING forever:
    #   * EncryptionReconciler — the encrypted-store doctor battery (the
    #     F-encstore failure modes; breach/external/drift classification).
    #   * EventSchemaReconciler — the SemConv event-log verifier report.
    # Both suppliers are TTL-cached: the loop evaluates every cadence tick
    # (~60s), but the underlying probes — an encrypted-DB page read and a
    # full event-log lint — are too heavy to rerun each tick. Five minutes
    # bounds the worst-case detection lag while keeping an idle daemon cheap.
    _SUPPLIER_TTL_SEC = 300.0

    def _ttl_cached(fn):
        state: dict = {'at': None, 'value': None}

        def wrapped():
            now = _time.monotonic()
            if state['at'] is None or (now - state['at']) > _SUPPLIER_TTL_SEC:
                state['value'] = fn()
                state['at'] = now
            return state['value']

        return wrapped

    def _ecs_findings():
        # Late import: the battery pulls security/keystore modules, which
        # must not load unless the loop actually evaluates. Each check
        # resolves the effective home itself (config=None) and never mints key
        # material.
        from daecore.doctor.checks.encryption import (
            _check_keychain_unreachable_at_startup,
            _check_machine_derived_tier_refused,
            _check_page_checksum_mismatch,
            _check_project_key_decrypt_fail,
            _check_tpm_unavailable_after_opt_in,
        )
        battery = (
            lambda: _check_keychain_unreachable_at_startup(None),
            lambda: _check_project_key_decrypt_fail(None),
            _check_page_checksum_mismatch,
            _check_tpm_unavailable_after_opt_in,
            lambda: _check_machine_derived_tier_refused(None),
        )
        findings = []
        for probe in battery:
            try:
                finding = probe()
            except Exception:  # noqa: BLE001 — one broken probe must not blind the rest
                continue
            if getattr(finding, 'status', None) in ('ACTIVATION', 'WARN'):
                findings.append(finding)
        return findings

    def _event_schema_report():
        from daecore.observability.semconv import verify_event_logs
        return verify_event_logs(home)

    from daecore.archon.reconcilers import (
        EncryptionReconciler,
        EventSchemaReconciler,
    )
    for _wrapper in registry.all():
        if isinstance(_wrapper, EncryptionReconciler):
            _wrapper.set_supplier(_ttl_cached(_ecs_findings))
        elif isinstance(_wrapper, EventSchemaReconciler):
            _wrapper.set_supplier(_ttl_cached(_event_schema_report))

    # Stash the registry + bus + recent-evaluations buffer where the
    # in-process inspect helpers can read them. Cross-process operators
    # get the snapshot file written by the loop.
    try:
        from daecore import server as _server
        _server._reconciler_registry = registry
        _server._archon_bus = bus
        _server._recent_reconciler_evaluations = recent_reconciler_evaluations
    except Exception:
        pass

    def _loop():
        nonlocal meta_store_ref
        from daecore.daemon.maintenance.quiescence import background_mutation_unit

        while True:
            if stop_event is not None and stop_event.is_set():
                return
            with background_mutation_unit("archon-reconcilers") as admitted:
                if admitted:
                    try:
                        if chain_reconciler is not None and master_key is not None:
                            refreshed_meta = _attach_chain_storage(
                                chain_reconciler, home=home, master_key=master_key,
                            )
                            if refreshed_meta is not None and meta_store_ref is None:
                                meta_store_ref = refreshed_meta
                            _subscribe_decision_audit_once(meta_store_ref)
                        registry.evaluate_all()
                    except Exception:
                        # Per-iteration exception never kills the loop.
                        pass
                if admitted and snapshot_each_iteration:
                    try:
                        _write_reconciler_snapshot(home, registry)
                    except Exception:
                        pass
            for _ in range(max(1, int(cadence * 10))):
                if stop_event is not None and stop_event.is_set():
                    return
                _time.sleep(0.1)

    def _drain_loop():
        """Drive Bus drain so subscribers receive published events.

        Without a drain thread the routine deque grows to maxlen and
        the uncapped critical lane grows unbounded — a slow memory
        leak proportional to reconciler-cycle BREACH_SIGNAL emissions.
        Drain cadence is shorter than the reconciler cadence so events
        flow within ~1s of publish on a healthy daemon.
        """
        drain_interval = 1.0
        while True:
            if stop_event is not None and stop_event.is_set():
                return
            try:
                _drain_archon_bus_if_pending(bus)
            except Exception:
                # Subscriber crashes are absorbed inside drain itself
                # (per ArchonBus.drain contract); a thrown exception
                # here would only come from Bus-internal corruption.
                pass
            _time.sleep(drain_interval)

    t = _threading.Thread(target=_loop, name='daecore-reconcilers', daemon=True)
    t.start()
    drain_t = _threading.Thread(target=_drain_loop, name='daecore-bus-drain', daemon=True)
    drain_t.start()
    return registry


def _resolve_reconciler_cadence() -> float:
    """Read ``DAECORE_RECONCILER_CADENCE_SEC`` env override or default."""
    import os as _os
    raw = _os.environ.get('DAECORE_RECONCILER_CADENCE_SEC')
    if not raw:
        return RECONCILER_LOOP_DEFAULT_CADENCE_SEC
    try:
        return max(1.0, float(raw))
    except (TypeError, ValueError):
        return RECONCILER_LOOP_DEFAULT_CADENCE_SEC


def _attach_chain_storage(chain_reconciler, *, home: Path, master_key: bytes):
    """Best-effort attach meta_store + per-project backends.

    Per-store failures are isolated: one corrupt project store does not
    prevent the others from attaching, and a missing ``meta.enc`` simply
    skips the global attachment. The reconciler is robust to None
    attachments (treats them as "nothing to validate").

    Returns the opened meta-store handle (or ``None`` when meta.enc is
    not reachable). The daemon uses this handle to wire the
    ``subscribe_decision_audit`` subscriber so DECISION events on the
    Bus land in the audit log.
    """
    meta = None
    try:
        from daecore.storage.meta_store import open_meta_store
        meta = getattr(chain_reconciler, '_meta', None)
        if meta is None and (home / 'meta.enc').exists():
            meta = open_meta_store(home, master_key)
            chain_reconciler.attach_meta(meta)
    except Exception:
        # meta.enc unreachable — chain reconciler runs with no global
        # attachment; next iteration retries.
        return None
    try:
        from daecore.memory.sqlcipher_backend import SqlcipherBackend
        projects_root = home / 'projects'
        if not projects_root.is_dir():
            return meta
        for project_dir in sorted(projects_root.iterdir()):
            if not project_dir.is_dir():
                continue
            store_enc = project_dir / 'store.enc'
            if not store_enc.is_file():
                continue
            project_id = project_dir.name
            try:
                if project_id in getattr(chain_reconciler, '_projects', {}):
                    continue
                project_key = derive_project_key(master_key, project_id)
                backend = SqlcipherBackend(project_dir, project_key)
                chain_reconciler.attach_project_backend(project_id, backend)
            except Exception:
                # Per-project attach failure does not block other
                # projects from attaching.
                continue
    except Exception:
        # Projects-root traversal failure: skip per-project attaches.
        return meta
    return meta


def _start_idle_watcher(idle_timeout_sec, pidfile):
    """Spawn the daemon idle-shutdown watcher thread.

    Reads `daecore.server._last_request_at` / `_active_request_count`
    every 60s; calls `os._exit(0)` when idle past the timeout AND no
    in-flight requests remain. `os._exit` bypasses `try/finally`, so
    the watcher unlinks the pidfile itself — a stale pidfile would
    fool the launcher's TCP probe into proxying to a dead port.
    """
    import os as _os
    import threading as _threading
    import time as _time

    from daecore import server as _server

    def _watch():
        _time.sleep(max(60, idle_timeout_sec // 6))
        while True:
            now = _time.monotonic()
            last = getattr(_server, '_last_request_at', None) or 0.0
            active = getattr(_server, '_active_request_count', 0)
            idle_for = now - last if last else now
            if idle_for >= idle_timeout_sec and active == 0:
                term.step(
                    'info', 'daemon idle timeout reached',
                    detail=(
                        f'{idle_for:.0f}s > {idle_timeout_sec}s; exiting. The '
                        'launcher will respawn on the next client call'
                    ),
                    stream=sys.stderr,
                )
                try:
                    pidfile.unlink(missing_ok=True)
                except OSError:
                    pass
                _os._exit(0)
            _time.sleep(60)

    t = _threading.Thread(target=_watch, name='daecore-idle-watcher', daemon=True)
    t.start()


_DOCTOR_JSON_SCHEMA = 1


def _doctor_workspace_targets(args) -> list:
    """Resolve the workspace roots doctor's workspace-scoped checks run against.

    Doctor reports the daecore system's global status, so the targets come
    from the workspace registry — one labeled target per registered workspace
    — and never from the process cwd. An explicit ``--project-root`` narrows
    the run to that single root; an empty or unreadable registry falls back
    to the cwd (the pre-registry single-workspace posture), where labeling
    would be noise.
    """
    from daecore.doctor.checks import WorkspaceTarget

    explicit = getattr(args, 'project_root', None)
    if explicit:
        return [WorkspaceTarget(root=Path(explicit).resolve())]
    try:
        from daecore.workspace.registry import load_registry

        registry = load_registry()
    except Exception:  # noqa: BLE001 — the workspace-registry check surfaces this
        registry = None
    if registry is not None and registry.workspaces:
        # `workspace_id` is what `run_fix` routes on — the registry guarantees
        # those are unique. The label is a rendering convenience: two repos
        # named alike in different parents get their ids appended so a reader
        # can tell the rows apart, but nothing keys off that text (a workspace
        # is free to be named literally what another one's label renders as,
        # which is exactly why routing must not read it).
        names = [entry.display_name for entry in registry.workspaces]
        return [
            WorkspaceTarget(
                root=Path(entry.root_path).resolve(),
                label=(
                    entry.display_name
                    if names.count(entry.display_name) == 1
                    else f'{entry.display_name} ({entry.workspace_id})'
                ),
                workspace_id=entry.workspace_id,
            )
            for entry in registry.workspaces
        ]
    return [WorkspaceTarget(root=Path.cwd().resolve())]


def _doctor_global_config(args):
    """Load doctor's config from a CWD-INDEPENDENT global identity.

    An explicit ``--config`` names a file and always wins. An explicit
    ``--project-root`` pins the load to that root (the operator asked for that
    workspace's view). Otherwise the load is pinned to the daecore home — the
    invocation directory's ``daecore.toml`` must neither govern the
    install-wide report (its salience/source settings would silently apply to
    every workspace) nor abort it (a malformed foreign toml would fail a
    report that is supposed to be global). Per-workspace checks resolve each
    registered root's own config separately inside ``run_all_checks``.
    """
    from daecore.config import load_config
    from daecore.paths import home
    explicit_config = getattr(args, 'config', None)
    if explicit_config:
        return load_config(explicit_config)
    explicit_root = getattr(args, 'project_root', None)
    return load_config(None, repo_root=explicit_root or home())


def _finding_row_label(finding) -> str:
    """Row label for a finding: the check name, suffixed with the workspace
    display name when the finding came from a per-workspace run."""
    if getattr(finding, 'workspace', None):
        return f'{finding.name} ({finding.workspace})'
    return finding.name


def cmd_doctor(args, *, config_override=None, connected: bool = False):
    """Run health checks on the install and every registered workspace.

    Exit code: 1 if any FAIL, 0 otherwise (WARN does not fail). Designed
    to be the first thing an AI agent runs after `daecore install` to validate
    the setup, and the first thing a human runs when retrieval feels off.
    Verdicts are global — workspace-scoped checks iterate the workspace
    registry, so running doctor from a foreign directory reports the same
    system status as running it from a registered workspace.
    """
    from daecore.doctor.checks import (
        report as doctor_report,
    )
    from daecore.doctor.checks import (
        run_all_checks,
        run_fix,
        status_summary,
    )

    try:
        config = config_override if config_override is not None else _doctor_global_config(args)
    except Exception as e:
        if getattr(args, 'json', False):
            # A config that won't load is itself a valid, complete report — a
            # single-check FAIL, not a command-level internal error — so it
            # rides the SAME envelope + `ok: true` as any other doctor
            # verdict. Fields are unchanged; only schema_version/ok are added.
            machine.emit_success({
                'status': 'fail',
                'summary': {'ok': 0, 'warn': 0, 'fail': 1, 'skip': 0},
                'checks': [
                    {'name': 'config', 'status': 'FAIL', 'message': str(e)},
                ],
                'memory': None,
            }, schema_version=_DOCTOR_JSON_SCHEMA)
            return exit_codes.FAILED
        if not connected:
            term.header("daecore doctor", stream=sys.stdout)
        term.step('fail', 'config', detail=str(e), stream=sys.stdout)
        if not connected:
            term.summary(
                'could not load daecore.toml — fix the config error before re-running',
                ok=False,
                stream=sys.stdout,
            )
        return exit_codes.FAILED

    targets = _doctor_workspace_targets(args)
    # One live phase line while the slow probes (daemon socket/HTTP, codex
    # subprocess, encrypted-store integrity) run — but only on the human
    # paths. --json keeps stdout a clean machine payload, so it runs the
    # batch silently. term auto-degrades on captured/non-TTY streams, so a
    # piped human run still emits bounded, escape-free progress lines.
    emit_progress = not bool(getattr(args, 'json', False))
    show_all = bool(getattr(args, 'all', False))
    # The flat human screen is decidable before the checks run (json/fix are
    # flags; the Archon surface keys on meta.enc) — render its header FIRST so
    # the live probe line runs beneath it and the verb keeps one shape:
    # header, then probes, then findings, then the tally.
    _home_pre = _resolve_doctor_home(config)
    _flat_human = not (
        bool(getattr(args, 'json', False))
        or bool(getattr(args, 'fix', False))
        or bool(getattr(args, 'three_state', False))
        or (_home_pre is not None and (_home_pre / 'meta.enc').exists())
    )
    if _flat_human and not connected:
        term.header('daecore doctor', 'full checklist' if show_all else None,
                    stream=sys.stdout)
    import time as _time
    doctor_t0 = _time.monotonic()
    as_json = bool(getattr(args, 'json', False))
    def _run_checks():
        checks, memory_stats = run_all_checks(
            config, targets, progress=emit_progress,
        )
        return checks, memory_stats, status_summary(checks)

    checks_ok, checked = machine.guard_json_call(
        _run_checks,
        enabled=as_json,
        schema_version=_DOCTOR_JSON_SCHEMA,
    )
    if not checks_ok:
        return exit_codes.FAILED
    assert checked is not None
    checks, memory_stats, summary = checked

    fails = summary['fail']
    warns = summary['warn']
    # ACTIVATION is loud: an applicable-but-inactive/degraded feature must make
    # cmd_doctor exit non-zero (so `install`'s final doctor step and any agent
    # running `daecore doctor --json` fail loudly rather than reading green).
    activations = summary.get('activation', 0)

    if as_json and getattr(args, 'fix', False):
        machine.emit_error(
            '--fix cannot be combined with --json; a fix mutates state while --json '
            'emits a read-only report. Run `daecore doctor --fix` without --json.',
            schema_version=_DOCTOR_JSON_SCHEMA,
        )
        return exit_codes.USAGE

    if getattr(args, 'fix', False):
        with term.lifecycle('daecore doctor --fix', stream=sys.stdout) as flow:
            rc = run_fix(
                checks=checks,
                memory_stats=memory_stats,
                config=config,
                targets=targets,
                yes=bool(getattr(args, 'yes', False)),
                dry_run=bool(getattr(args, 'dry_run', False)),
                flow=flow,
            )
            if not flow.finished:
                flow.finish(
                    'complete' if rc == 0 else 'failed',
                    detail='doctor remediation exited without a final verdict',
                )
            return rc

    if as_json:
        # Domain health (FAIL/ACTIVATION -> exit 1) is orthogonal to envelope
        # validity: the report below is complete and well-formed, so `ok`
        # stays true even when checks failed — only a build/serialize error
        # (caught here) makes `ok` false.
        report_ok, payload = machine.guard_json_call(
            lambda: doctor_report(checks, memory_stats),
            enabled=True,
            schema_version=_DOCTOR_JSON_SCHEMA,
        )
        if not report_ok:
            return exit_codes.FAILED
        assert payload is not None
        machine.emit_success(payload, schema_version=_DOCTOR_JSON_SCHEMA)
        return exit_codes.FAILED if (fails or activations) else exit_codes.OK

    # Three-state rendering activates when --three-state OR when
    # meta.enc exists (Archon is operational). Falls back to the flat
    # output for legacy/pre-Archon homes so the operator-facing shape
    # stays consistent with what install-time scripts expect.
    three_state_requested = bool(getattr(args, 'three_state', False))
    home_path = _resolve_doctor_home(config)
    archon_active = home_path is not None and (home_path / 'meta.enc').exists()
    if three_state_requested or archon_active:
        from daecore.doctor.three_state import (
            HANDOFF_TEMPLATES_FILENAME,
            _render_handoff,
            load_templates,
            partition_findings,
        )
        templates = None
        if home_path is not None:
            templates_path = home_path / HANDOFF_TEMPLATES_FILENAME
            if templates_path.exists():
                try:
                    templates = load_templates(templates_path)
                except Exception:
                    templates = None
        # Fall back to package-data templates when the operator hasn't
        # placed a customized copy under ~/.daecore/.
        if templates is None:
            try:
                from pathlib import Path as _PPath
                pkg_templates = (
                    _PPath(__file__).resolve().parent.parent
                    / 'setup' / 'templates' / HANDOFF_TEMPLATES_FILENAME
                )
                if pkg_templates.exists():
                    templates = load_templates(pkg_templates)
            except Exception:
                templates = None
        view = partition_findings(checks)
        if not connected:
            term.header('daecore doctor', 'specialist checks', stream=sys.stdout)

        def _band(label, findings, *, action=None):
            if not findings:
                return
            term.step(
                'warn' if all(f.status != 'FAIL' for f in findings) else 'fail',
                label,
                detail=f'{len(findings)} finding(s)',
                stream=sys.stdout,
            )
            term.report(
                [
                    (
                        'fail' if f.status in {'FAIL', 'ACTIVATION'} else 'warn',
                        _finding_row_label(f),
                        f.message,
                    )
                    for f in findings
                ],
                stream=sys.stdout,
            )
            if action:
                term.fix_hint(action, stream=sys.stdout)

        _band(
            'ACTIVATION — applicable feature inactive',
            view.activation,
        )
        _band(
            'BREACH SIGNAL — immediate operator action',
            view.breach_signals,
            action=(
                'daecore archon acknowledge --acknowledge-breach '
                '--reason "<reviewed reason>"'
            ),
        )
        _band('INTERNAL — Archon handling', view.internal_handling)
        _band(
            'ESCALATION — upstream patch required',
            view.upstream_patch_required,
            action='daecore update',
        )
        _band(
            'ESCALATION — operator hardware action',
            view.operator_hardware_action,
        )
        for finding in view.operator_hardware_action:
            handoff = _render_handoff(finding, templates=templates)
            if handoff:
                term.step(
                    'info', f'{_finding_row_label(finding)} AI handoff',
                    detail=handoff,
                    stream=sys.stdout,
                )
        term.step(
            'ok', 'HEALTHY checks',
            detail=f'{view.healthy_count} passed silently',
            stream=sys.stdout,
        )
        # ACTIVATION (applicable-but-inactive) joins breach/upstream/operator as
        # an exit-1 condition so an unwired layer fails the run. (DRIFT and other
        # advisory WARN-class findings route to internal_handling and stay 0.)
        failed = bool(
            view.activation
            or view.breach_signals
            or view.upstream_patch_required
            or view.operator_hardware_action
        )
        rc = exit_codes.FAILED if failed else exit_codes.OK
        elapsed = term._fmt_secs(_time.monotonic() - doctor_t0)
        if failed:
            term.step(
                'info', 'next action',
                detail='complete the surfaced handoff before rerunning checks',
                persistent=True,
                stream=sys.stdout,
            )
            term.fix_hint(
                'daecore doctor',
                stream=sys.stdout,
            )
        if connected:
            term.step(
                'fail' if failed else 'ok',
                'doctor',
                detail=(
                    'action required; follow the handoff above'
                    if failed
                    else 'specialist checks complete'
                ),
                elapsed=elapsed,
                stream=sys.stdout,
            )
        else:
            term.summary(
                'doctor found action-required findings'
                if failed
                else 'doctor checks complete',
                elapsed=elapsed,
                ok=not failed,
                stream=sys.stdout,
            )
        return rc

    # WARN maps to the dedicated 'warn' term status (amber ▲) — a caution that
    # reads distinctly from INFO (cyan ·) and the muted SKIP (‒). OK -> 'ok',
    # FAIL -> 'fail', SKIP -> 'skip', ACTIVATION -> 'fail' (loud: applicable-but-inactive).
    _step_status = {'OK': 'ok', 'FAIL': 'fail', 'SKIP': 'skip', 'WARN': 'warn', 'ACTIVATION': 'fail'}
    passed = summary['ok']
    # SKIP is not applicable and INFO is an out-of-band notice, so neither
    # belongs in the pass ratio. The denominator therefore always reconciles
    # as OK + WARN + FAIL/ACTIVATION.
    total = sum(1 for c in checks if c.status not in ('SKIP', 'INFO'))
    problems = fails + activations
    # Everything the operator might act on. SKIP is not-applicable and OK is
    # silent in the default view — their counts fold into the tally line rather
    # than stacking a row apiece.
    surfaced = [c for c in checks if c.status not in ('OK', 'SKIP')]
    elapsed = term._fmt_secs(_time.monotonic() - doctor_t0)

    verbose = bool(getattr(args, 'verbose', False))
    if show_all:
        # Every row keeps its status glyph — in a checklist the per-row state
        # IS the data.
        term.report(
            [
                (
                    _step_status.get(finding.status, 'info'),
                    _finding_row_label(finding),
                    finding.message,
                )
                for finding in checks
            ],
            stream=sys.stdout,
        )
        if verbose:
            for finding in checks:
                if finding.detail:
                    term.step(
                        'info', f'{_finding_row_label(finding)} detail',
                        detail=finding.detail,
                        stream=sys.stdout,
                    )
    else:
        # Problems-first: only the findings that need attention, each with its
        # own message (which carries any per-finding remediation). A clean run
        # renders nothing here — just the verdict below. Long enumerations are
        # summarized in the message; --verbose expands the full list beneath
        # its finding.
        for finding in surfaced:
            term.step(
                _step_status.get(finding.status, 'info'),
                _finding_row_label(finding),
                detail=finding.message,
                stream=sys.stdout,
            )
            if verbose and finding.detail:
                term.step(
                    'info', f'{_finding_row_label(finding)} detail',
                    detail=finding.detail,
                    stream=sys.stdout,
                )

    if not surfaced:
        # Truly clean — the one bold verdict, carrying the passed count.
        if connected:
            term.step(
                'ok', 'doctor', detail=f'all {passed} checks passed ({elapsed})',
                stream=sys.stdout,
            )
        else:
            term.summary(f'all {passed} checks passed', elapsed=elapsed, stream=sys.stdout)
        return exit_codes.OK

    # Problems and/or advisories surfaced.  Put every pointer before the
    # terminal verdict so the verdict remains the command's final line.
    if problems or warns:
        term.fix_hint('daecore doctor --fix', stream=sys.stdout)
    if not verbose and any(
        f.detail for f in (checks if show_all else surfaced)
    ):
        term.step(
            'info', 'full lists', detail='daecore doctor --verbose',
            stream=sys.stdout,
        )
    if not show_all:
        term.step(
            'info', 'every check', detail='daecore doctor --all',
            stream=sys.stdout,
        )
    tally = _doctor_tally_text(passed, total, warns, problems)
    if connected:
        term.step(
            'fail' if problems else 'ok',
            'doctor',
            detail=tally,
            elapsed=elapsed,
            stream=sys.stdout,
        )
    else:
        term.summary(
            tally,
            elapsed=elapsed,
            ok=not problems,
            stream=sys.stdout,
        )
    return exit_codes.FAILED if problems else exit_codes.OK


def _resolve_doctor_home(config) -> Path | None:
    """Resolve the Daecore home directory from the loaded config."""
    memory_root = getattr(config, 'memory_root', None)
    if memory_root is not None:
        return Path(memory_root).parent
    try:
        from daecore.paths import home as _home
        return _home()
    except Exception:
        return None


def _doctor_tally_text(passed: int, total: int, warns: int, problems: int) -> str:
    """Return the concise doctor verdict shared by flat and connected views."""
    sep = ' · '
    parts = [f'{passed} of {total} checks passed']
    if warns:
        parts.append(f'{warns} warning' if warns == 1 else f'{warns} warnings')
    if problems:
        parts.append(f'{problems} issue' if problems == 1 else f'{problems} issues')
    return sep.join(parts)
