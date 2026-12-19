"""What health reports of the watchers: coverage, backlog and any pause."""
from __future__ import annotations

from dataclasses import asdict

from daecore import exception_text
from daecore.server.watch.change_queue import QueueSnapshot
from daecore.server.watch.native_sync import NativeSync
from daecore.server.watch.observer_lifetime import ObserverStatus, WatcherAutomation

# Maximum number of skipped native items named in the health snapshot.
_SKIPPED_SHOWN = 20


def corpus(automation: WatcherAutomation, status: ObserverStatus, queue: QueueSnapshot | None,
           index_rebuild: dict[str, object] | None) -> dict[str, object]:
    """The workspaces' watcher. ``index_rebuild`` is any settings update in progress: start time and latest stage."""
    from daecore.corpus_pause import read_corpus_pauses

    pauses = read_corpus_pauses()
    # Only a wildcard pause is an installation-wide fact. Scoped pauses stop
    # one workspace's updates while every other workspace stays live, so they
    # must not flip the daemon-level state (nor mask a genuinely disabled or
    # never-started watcher); they surface through `pauses`/`paused_scopes`.
    wildcard_pause = next((item for item in pauses if item.scope == '*'), None)
    return {
        'enabled': automation.enabled,
        'state': automation.corpus(status, wildcard_pause),
        'index_rebuild': index_rebuild,
        'policy_error': automation.error,
        'watch_count': status.count,
        'requested_watch_count': status.requested,
        'pause': asdict(wildcard_pause) if wildcard_pause is not None else None,
        'pauses': [asdict(item) for item in pauses],
        'paused_scopes': len(pauses),
        **_queue_fields(queue),
    }


def native_memory(automation: WatcherAutomation, status: ObserverStatus, queue: QueueSnapshot | None,
                  native_sync: NativeSync) -> dict[str, object]:
    skipped = native_sync.skipped_items()
    failures, failure_count = native_sync.sync_failures()
    return {
        'state': automation.native(status),
        'watch_count': status.count,
        'requested_watch_count': status.requested,
        **_queue_fields(queue),
        # Files refused for their own content until they change: a warning, never a fault or retry.
        # Local probes read the health document whole, within 64 KiB.
        'skipped': skipped[:_SKIPPED_SHOWN],
        'skipped_count': len(skipped),
        # What the latest sync could not import, each with its file or source and why: the first few, and
        # how many.
        'failures': failures,
        'failure_count': failure_count,
    }


def configuration() -> dict[str, object]:
    try:
        from daecore.config import inspect_config_application

        return inspect_config_application(daemon_running=True).as_dict()
    except Exception as exc:  # noqa: BLE001 - health must stay serializable
        return {'valid': False, 'error': exception_text.reason(exc)}


def _queue_fields(queue: QueueSnapshot | None) -> dict[str, object]:
    if queue is None:
        return {
            'queue_depth': 0,
            'inflight': 0,
            'dirty_scopes': 0,
            'blocked_scopes': 0,
            'worker_running': False,
            'oldest_deferred_age_seconds': None,
        }
    return {
        'queue_depth': queue.pending_paths,
        'inflight': queue.inflight,
        'dirty_scopes': len(queue.dirty_scopes),
        'blocked_scopes': len(queue.blocked_scopes),
        'worker_running': queue.worker_running,
        'oldest_deferred_age_seconds': queue.oldest_deferred_age_seconds,
    }
