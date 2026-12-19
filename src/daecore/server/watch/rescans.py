"""Comparisons owed to workspaces whose files may have changed without an event."""
from __future__ import annotations

import threading
from collections.abc import Callable
from pathlib import Path

from daecore.config import Config
from daecore.relay_support.diagnostics import stderr_note
from daecore.server.watch import event_log, relevance, update_policy
from daecore.server.watch.workspaces import WatchedWorkspaces

# What asks for a workspace rescan, as its log line names it; the key is the
# `config_rebuild_queued` event's trigger.
_CAUSES = {
    'ignore-files': 'ignore files of workspace {scope} changed',
    'folder-changed': 'a folder in workspace {scope} changed',
    'events-lost': 'the system dropped file events in workspace {scope}',
    'queue-overflow': 'workspace {scope} had more changes than its queue holds',
}


class Rescans:
    """Owe a workspace one comparison in its ledger, which the timer's next walk answers.

    Only when the ledger cannot record it does the settings observer rescan the
    workspace instead, by an ordinary rebuild as after a configuration edit.
    """

    def __init__(self, serving, workspaces: WatchedWorkspaces, stopping: threading.Event) -> None:
        self._serving = serving
        self._workspaces = workspaces
        self._stopping = stopping
        # Workspaces the observer must rescan, each with what asked for it.
        self._unrecorded: dict[str, str] = {}
        self._lock = threading.Lock()

    def folder_changed(self, path) -> None:
        """A folder was created, deleted or moved: files below it came or went without events."""
        self._coverage_lost(path, 'folder-changed')

    def events_lost(self, path) -> None:
        """The system dropped events under a watched root."""
        self._coverage_lost(path, 'events-lost')

    def queue_overflowed(self, scope: str) -> None:
        """The change queue dropped the paths of ``scope``."""
        config = self._workspaces.configs().get(scope)
        if config is not None:
            self._coverage_lost(config.repo_root, 'queue-overflow')

    def _coverage_lost(self, path, trigger: str) -> None:
        """Record the lost coverage even when there is no following file event.

        A folder no walk enters, such as build output the ignore files exclude, loses nothing.
        """
        if not update_policy.automatic_sync_enabled() or self._stopping.is_set():
            return
        for config in self._workspaces.configs().values():
            if not _overlap(path, config.repo_root) or not relevance.folder_event_matters(config, path):
                continue
            # Ignore files may have come or gone unseen too: later events read the rules again.
            relevance.forget_ignore_rules(Path(config.repo_root))
            self._owe(config, 'watch coverage lost', trigger, str(path))

    def ignore_file_changed(self, path: Path) -> None:
        """Re-check a workspace after one of its ignore files changed.

        The cached rules are dropped so later events read the new file, and the
        workspace is owed a sweep unless the file sits in a folder discovery never
        enters, so tool caches full of `.gitignore` files cost nothing. The timer's
        next walk applies the new rules.
        """
        try:
            config = self._workspaces.config_for(path)
        except Exception:  # noqa: BLE001 - an unmatched path changes no workspace's rules
            return
        if config is None:
            return
        relevance.forget_ignore_rules(Path(config.repo_root))
        if not config.discovery.enabled:
            return
        try:
            matters = relevance.ignore_file_matters(config, path)
        except Exception:  # noqa: BLE001 - an unreadable answer rescans rather than misses
            matters = True
        if matters:
            self._owe(config, 'ignore files changed', 'ignore-files', str(path))

    def _owe(self, config: Config, reason: str, trigger: str, detail: str) -> None:
        from daecore.daemon.quiescence import background_mutation_unit

        with background_mutation_unit('live-reindex-watcher', trace_routine_lifecycle=False) as admitted:
            if admitted and self._serving.file_turns.request(config, reason) == 'owed':
                return
        # Hand the settings observer a walk the ledger could not record as owed.
        self._serving.file_turns.note_unrecorded(config)
        scope = str(config.workspace_id)
        with self._lock:
            new = scope not in self._unrecorded
            self._unrecorded[scope] = trigger
        if new:
            stderr_note(
                f'daecore live-reindex: {_CAUSES[trigger].format(scope=scope)}; '
                f'rescanning it in the background ({detail})'
            )

    def hand_over(self, rescan: Callable[[str], object]) -> None:
        """Give each workspace the ledger could not record to ``rescan``. One it refuses waits for the next tick."""
        with self._lock:
            unrecorded = sorted(self._unrecorded.items())
        for scope, trigger in unrecorded:
            try:
                rescan(scope)
            except Exception:  # noqa: BLE001 - the request stays pending; the next tick retries
                return
            with self._lock:
                self._unrecorded.pop(scope, None)
            event_log.append_reindex_event({
                'kind': 'config_rebuild_queued', 'scope': scope, 'trigger': trigger,
            })


def _overlap(path, root) -> bool:
    return relevance.lexically_within_or_equal(path, root) or relevance.lexically_within_or_equal(root, path)
