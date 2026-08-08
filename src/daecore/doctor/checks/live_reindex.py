"""Read-only health check for the live-reindex watcher.

`[live_reindex] enabled = true` is a request, not a fact. The watcher can fail
to boot for reasons that never surface to an operator — a missing `watchdog`
package, no resolved watch specs, a failed `Observer.start()`, or simply never
being invoked — and the daemon keeps serving reads perfectly well without it.
The failure mode is silent and open-ended: corpus edits stop reaching the index
while configuration still claims live reindex is on.

The watcher records a lifecycle outcome for EVERY enabled boot attempt, each
stamped with the emitting process id. The newest outcome from the singleton
daemon now serving answers "is it actually running"; a later event from another
process does not supersede it. The pid makes the answer current: an event from a
process that is no longer serving cannot vouch for the active daemon.
"""

from __future__ import annotations

import json

from daecore.doctor.signals import DoctorFinding

_LIFECYCLE = ('watcher_started', 'watcher_failed')

# A maintenance fence legitimately holds live updates for a full rebuild;
# only an age well past any routine refresh reads as a stuck fence.
_DEFERRED_BACKLOG_WARN_SECONDS = 900


def _last_lifecycle_event(*, pid: int | None = None) -> dict | None:
    """Most recent watcher lifecycle event, optionally from one process."""
    from daecore.observability import query_log
    from daecore.observability.rotate import read_rotated_lines

    try:
        path = query_log.reindex_log_path()
        last = None
        for _segment, _line_number, line in read_rotated_lines(path):
            if not any(name in line for name in _LIFECYCLE):
                continue  # cheap prefilter; the log is large
            try:
                event = json.loads(line)
            except ValueError:
                continue
            if not isinstance(event, dict):
                continue
            if (
                event.get('kind') in _LIFECYCLE
                and (pid is None or event.get('pid') == pid)
            ):
                last = event
        return last
    except OSError:
        return None


def _daemon_live_updates() -> dict | None:
    """The serving daemon's live_updates health block, when reachable."""
    from daecore.doctor.live_status import (
        _fetch_health,
        _read_pidfile,
        default_daecore_home,
    )

    try:
        pid_data = _read_pidfile(default_daecore_home())
        if not pid_data:
            return None
        host = pid_data.get('host')
        port = pid_data.get('port')
        if host is None or port is None:
            return None
        health = _fetch_health(str(host), int(port))
    except Exception:  # noqa: BLE001 - an unreachable daemon is not a finding here
        return None
    live = health.get('live_updates') if isinstance(health, dict) else None
    return live if isinstance(live, dict) else None


def _serving_daemon_pid() -> int | None:
    """PID of the daemon holding the live singleton lock, if one is serving."""
    from daecore.daemon.runtime import RuntimeState, health

    snapshot = health()
    if snapshot.state is not RuntimeState.UP:
        return None
    pid = snapshot.pid
    return int(pid) if isinstance(pid, int) and pid > 0 else None


def _check_live_reindex_watcher(config) -> DoctorFinding:
    enabled = bool(getattr(getattr(config, 'live_reindex', None), 'enabled', False))
    if not enabled:
        # Honestly off. Manual `daecore refresh` is the corpus sync path.
        return DoctorFinding(
            'live-reindex-watcher',
            'OK',
            'live reindex is disabled by configuration',
            payload={'enabled': False},
        )

    from daecore.sentinel.lifecycle import sentinel_state

    # USER scope only, deliberately: the install-global watcher's admission
    # gate reads the user sentinel, while a project-scoped disable silences
    # only that project's hooks/MCP/CLI (see sentinel/lifecycle.py) and does
    # not stop background indexing — composing scopes here would report
    # "corpus updates are paused" for a project disable that pauses nothing.
    try:
        lifecycle_state = sentinel_state(scope='user')
    except Exception:  # noqa: BLE001 - an unreadable sentinel reads as indeterminate
        lifecycle_state = 'indeterminate'
    if lifecycle_state == 'disabled':
        return DoctorFinding(
            'live-reindex-watcher',
            'INFO',
            'Daecore is deliberately disabled; automatic corpus updates are '
            'paused. Re-enable Daecore before expecting watcher activity',
            payload={
                'enabled': True,
                'lifecycle_state': lifecycle_state,
                'serving_daemon_pid': None,
            },
        )
    if lifecycle_state == 'indeterminate':
        return DoctorFinding(
            'live-reindex-watcher',
            'WARN',
            'Daecore lifecycle state could not be read, so watcher availability '
            'cannot be verified. Repair access to the disabled-state sentinel '
            'and re-run Doctor',
            payload={
                'enabled': True,
                'lifecycle_state': lifecycle_state,
                'serving_daemon_pid': None,
            },
        )

    from daecore.server.watcher_state import read_corpus_pauses

    # This check runs once for the whole install (ARG_CONFIG), while the
    # watcher latches pauses per workspace under each registered workspace's
    # own id — so the gate must read EVERY pause, not resolve one cwd-derived
    # scope key: a pause latched for a workspace other than the one doctor
    # runs from would otherwise be invisible while its edits are dropped.
    pauses = read_corpus_pauses()
    if pauses:
        reasons = sorted({pause.reason.replace('_', ' ') for pause in pauses})
        actions = list(dict.fromkeys(pause.required_action for pause in pauses))
        shown = ', '.join(pause.scope for pause in pauses[:3])
        if len(pauses) > 3:
            shown += f', … {len(pauses) - 3} more'
        return DoctorFinding(
            'live-reindex-watcher',
            'WARN',
            f'automatic corpus updates are paused for {len(pauses)} '
            f'workspace(s) ({shown}): {"; ".join(reasons)}. '
            f'{pauses[0].detail}. '
            f'Run `{"`, then `".join(actions)}` to resume them',
            payload={
                'enabled': True,
                'pauses': [
                    {
                        'reason': pause.reason,
                        'scope': pause.scope,
                        'detail': pause.detail,
                        'required_action': pause.required_action,
                        'latched_at': pause.latched_at,
                    }
                    for pause in pauses
                ],
            },
        )

    daemon_pid = _serving_daemon_pid()
    event = _last_lifecycle_event()
    if (
        daemon_pid is not None
        and event is not None
        and event.get('pid') != daemon_pid
    ):
        # Lifecycle services belong to the singleton HTTP daemon. A direct
        # stdio/test process may still emit an unrelated event; if this daemon
        # has its own lifecycle outcome, that is the only one that answers for
        # its watcher. Retain the foreign event when no matching outcome exists
        # so the mismatch remains an honest warning.
        event = _last_lifecycle_event(pid=daemon_pid) or event
    payload = {
        'enabled': True,
        'lifecycle_state': lifecycle_state,
        'last_lifecycle_event': event,
        'serving_daemon_pid': daemon_pid,
    }
    if daemon_pid is None:
        # `daemon-health` owns whether the daemon is up. Without one there is
        # no watcher to report on, and calling that healthy is the failure this
        # check exists to prevent.
        return DoctorFinding(
            'live-reindex-watcher',
            'INFO',
            'live reindex is enabled but no daemon is running, so no watcher '
            'state is observable; `daecore refresh` is the corpus sync path '
            'until one starts',
            payload=payload,
        )
    if event is None:
        return DoctorFinding(
            'live-reindex-watcher',
            'WARN',
            'live reindex is enabled but the watcher has never reported '
            'starting; corpus edits are not being indexed automatically. '
            'Restart the daemon (`daecore restart`) and re-run doctor; until '
            'it reports started, `daecore refresh` is the only corpus sync',
            payload=payload,
        )
    event_pid = event.get('pid')
    if event_pid != daemon_pid:
        # Either a previous daemon wrote it, or the running daemon predates
        # pid-stamped lifecycle events. Both mean the log says nothing about
        # the watcher serving right now.
        return DoctorFinding(
            'live-reindex-watcher',
            'WARN',
            'the last watcher lifecycle event came from '
            f'{"pid " + str(event_pid) if event_pid else "an unidentified process"}, '
            f'not the daemon now serving (pid {daemon_pid}); current watcher '
            'state is unverified. Restart the daemon (`daecore restart`) and '
            're-run doctor',
            payload=payload,
        )
    if event.get('kind') == 'watcher_failed':
        return DoctorFinding(
            'live-reindex-watcher',
            'WARN',
            'the live-reindex watcher did not start: '
            f'{event.get("error") or "no error recorded"}. '
            'It does not self-restart; `daecore restart` re-enters the boot '
            'path',
            payload=payload,
        )
    watch_count = event.get('watch_count')
    if (
        isinstance(watch_count, bool)
        or not isinstance(watch_count, int)
        or watch_count < 1
    ):
        return DoctorFinding(
            'live-reindex-watcher',
            'WARN',
            'the live-reindex watcher is running but watching nothing; no '
            'corpus edit can reach the index through it',
            payload=payload,
        )
    requested_watch_count = event.get('requested_watch_count')
    if (
        isinstance(requested_watch_count, int)
        and not isinstance(requested_watch_count, bool)
        and requested_watch_count > watch_count
    ):
        return DoctorFinding(
            'live-reindex-watcher',
            'WARN',
            'the live-reindex watcher started with only '
            f'{watch_count} of {requested_watch_count} requested source '
            'directories; at least one corpus root is not being watched. '
            'Restart the daemon after resolving the watch failure',
            payload=payload,
        )
    # A started watcher can still have stopped delivering: a scope that
    # exhausted its bounded recovery attempts is retained as blocked and
    # applies nothing until an authoritative refresh publishes a new
    # generation. Lifecycle events cannot see that — only the live queue
    # snapshot can.
    live = _daemon_live_updates()
    if live is not None:
        corpus_blocked = (live.get('corpus') or {}).get('blocked_scopes')
        native_blocked = (live.get('native_memory') or {}).get('blocked_scopes')
        blocked_parts = []
        if isinstance(corpus_blocked, int) and corpus_blocked > 0:
            blocked_parts.append(f'{corpus_blocked} corpus workspace(s)')
        if isinstance(native_blocked, int) and native_blocked > 0:
            blocked_parts.append(f'{native_blocked} native-memory source(s)')
        if blocked_parts:
            payload['live_updates'] = live
            # Only corpus scopes re-arm on a published generation; a blocked
            # native source is in-process state that only a restart clears.
            remedy = (
                'Run `daecore refresh` to publish a repaired index (the '
                'watcher re-arms on the new generation); `daecore restart` '
                'also clears the state'
                if isinstance(corpus_blocked, int) and corpus_blocked > 0
                else 'Run `daecore restart` to re-arm native-memory sync'
            )
            return DoctorFinding(
                'live-reindex-watcher',
                'WARN',
                'automatic updates stopped for '
                + ' and '.join(blocked_parts)
                + f' after repeated failures. {remedy}',
                payload=payload,
            )
        # A maintenance fence defers work indefinitely by design — the queue
        # retains it without consuming bounded attempts — so a fence that
        # never clears produces no receipt and no blocked scope. Age is the
        # only signal that live updates have quietly stopped moving.
        deferred_ages = [
            age
            for section in ('corpus', 'native_memory')
            for age in [(live.get(section) or {}).get('oldest_deferred_age_seconds')]
            if isinstance(age, (int, float)) and age > _DEFERRED_BACKLOG_WARN_SECONDS
        ]
        if deferred_ages:
            payload['live_updates'] = live
            return DoctorFinding(
                'live-reindex-watcher',
                'WARN',
                'live updates have been waiting on maintenance admission for '
                f'{int(max(deferred_ages) // 60)} minute(s); the work is '
                'retained and applies when the fence clears. If no '
                'maintenance is actually running, run `daecore restart`',
                payload=payload,
            )
    return DoctorFinding(
        'live-reindex-watcher',
        'OK',
        'live-reindex watcher reported started'
        + (f' ({watch_count} watched)' if watch_count else ''),
        payload=payload,
    )


def _check_live_reindex(config) -> DoctorFinding:
    """Live reindex needs the base ``watchdog`` runtime dependency.

    Without this, ``[live_reindex] enabled = true`` silently degrades to
    "no auto-refresh" with only a stderr line at daecore-mcp boot. The
    user might not see that line until they wonder why edits aren't
    picked up.
    """
    if not config.live_reindex.enabled:
        return DoctorFinding('live-reindex', 'OK', 'disabled in [live_reindex]')
    # `_WATCHDOG_AVAILABLE` is read through the checks package at call time;
    # tests patch `checks._WATCHDOG_AVAILABLE` to simulate a missing runtime dep.
    from daecore.doctor import checks as _pkg

    if not _pkg._WATCHDOG_AVAILABLE:
        return DoctorFinding(
            'live-reindex',
            'WARN',
            '[live_reindex].enabled=true but the active runtime is missing '
            'its `watchdog` dependency; live reindex is disabled. Repair the '
            'managed runtime with `daecore update --full`.',
        )
    quiet = getattr(config.live_reindex, 'quiet_window_ms', '?')
    max_wait = getattr(config.live_reindex, 'max_wait_ms', '?')
    return DoctorFinding(
        'live-reindex',
        'OK',
        f'watchdog ready (quiet {quiet}ms, max-wait {max_wait}ms)',
    )


__all__ = ['_check_live_reindex', '_check_live_reindex_watcher']
