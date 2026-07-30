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
