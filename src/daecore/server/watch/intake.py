"""Which file events count, and the queue of the workspace or memory source that owns each."""
from __future__ import annotations

from pathlib import Path

from daecore.config import Config
from daecore.relay_support.diagnostics import stderr_note
from daecore.server.watch import event_log, file_events, native_sources, relevance, update_policy
from daecore.server.watch.corpus_mutation import CorpusMutation
from daecore.server.watch.native_sources import NativeSources
from daecore.server.watch.queues import WatchQueues
from daecore.server.watch.rescans import Rescans
from daecore.server.watch.workspaces import WatchedWorkspaces


class EventIntake:
    """Route each file system event into a bounded domain-specific queue.

    An edit is recorded in its workspace's ledger before it waits out the quiet
    window, so a stop cannot lose it. An event that routing cannot place now,
    because the registry or a workspace's settings are unreadable, stays owed
    until a maintenance tick delivers it.
    """

    def __init__(self, serving, workspaces: WatchedWorkspaces, sources: NativeSources, *,
                 queues: WatchQueues, mutation: CorpusMutation, rescans: Rescans) -> None:
        self._serving = serving
        self._workspaces, self._sources = workspaces, sources
        self._queues, self._mutation, self._rescans = queues, mutation, rescans

    def workspace_handler(self):
        return file_events.make_handler(
            accept=self._accepts, enqueue=self._enqueue, folder_changed=self._rescans.folder_changed,
        )

    def memory_handler(self):
        return file_events.make_handler(
            accept=lambda path: self._sources.takes(Path(path)), enqueue=self._enqueue,
        )

    def deliver_owed(self, owed) -> None:
        """Route events that could not be placed before, until one fails again."""
        for path, token in owed:
            try:
                accepted = self._enqueue(str(path), replay=True)
            except Exception as exc:  # noqa: BLE001 - retain this and remaining delivery for the next tick
                event_log.queue_error('corpus-change', str(path), exc)
                return
            if accepted:
                self._queues.acknowledge_replay(path, token)

    def _accepts(self, path: str) -> bool:
        candidate = Path(path)
        if relevance.is_ignore_file_event(candidate):
            self._rescans.ignore_file_changed(candidate)
            return False
        if self._sources.takes(candidate):
            return False
        document = relevance.is_corpus_event_candidate(candidate)
        try:
            # A declaration takes files of any suffix; other paths need a document suffix.
            if not document and not self._declared_source_may_hold(candidate):
                return False
            if self._workspaces.unverified_owner(candidate) is not None:
                return True
            config = self._workspaces.config_for(candidate)
        except Exception:  # noqa: BLE001 - routing cannot read the registry or a workspace's settings now
            # A document event goes on to routing, which keeps it owed until it can.
            return document
        # A stored key may now be ignored, empty, or gone, and its turn decides. A file the rules
        # exclude is skipped only while the index agrees it walked under them, so it holds nothing.
        return config is not None and relevance.file_event_matters(config, candidate)

    def _declared_source_may_hold(self, candidate: Path) -> bool:
        config = self._workspaces.config_for(candidate)
        return config is not None and relevance.declared_source_may_hold(config, candidate)

    def _enqueue(self, path: str, *, replay: bool = False) -> bool:
        """Route one event; ``True`` only when the corpus queue accepted it.

        A path the startup sweep claimed as replay work reaches the delta worker
        only through the corpus queue. Every other outcome here is terminal for
        that claim, so it is released at once rather than left to tag a later
        live edit of the same path.
        """
        accepted = self._route(Path(path), replay=replay)
        if not accepted:
            self._queues.consume_replay_claim(path)
        return accepted

    def _route(self, path: Path, *, replay: bool) -> bool:
        config = self._serving.config()
        automatic, unreadable = update_policy.automatic_sync_state()
        if unreadable is not None:
            stderr_note(f'daecore: automatic sync policy unreadable: {unreadable}', bounded=True)
        if automatic is not True or self._taken_as_memory(path, config):
            return False
        try:
            unverified = self._workspaces.unverified_owner(path)
            if unverified is not None:
                queue = self._queues.corpus_queue(config)
                return bool(queue and queue.enqueue(str(path), scope=unverified.workspace_id, payload=None))
            owner = self._workspaces.config_for(path)
        except Exception:  # noqa: BLE001 - routing cannot read the registry or a workspace's settings now
            # Owed, so the maintenance tick delivers it once routing reads them again.
            self._queues.pending_replays((path,))
            return False
        return owner is not None and self._enqueue_edit(path, owner, config, replay=replay)

    def _taken_as_memory(self, path: Path, config: Config) -> bool:
        """Queue a file an agent-memory source imports. It never reaches a workspace."""
        source = self._sources.source_for(path)
        if source is None:
            return False
        try:
            if not native_sources.imports(source, path):
                return False
            queue = self._queues.native_queue(config)
            if queue is not None:
                # The route's files are read again before every attempt.
                queue.enqueue(str(path), scope=str(source.path), payload=(source,))
        except Exception:  # noqa: BLE001 - native routing is best-effort
            return True
        return True

    def _enqueue_edit(self, path: Path, owner: Config, config: Config, *, replay: bool) -> bool:
        """Record the edit in its workspace's ledger and queue it."""
        scope = str(owner.workspace_id or Path(owner.repo_root).resolve())
        queue = self._queues.corpus_queue(config)
        if queue is None:
            return False
        try:
            payload = self._mutation.record_edit(owner, path)
        except Exception as exc:  # noqa: BLE001 - keep the edit queued for another attempt
            event_log.queue_error('corpus-mark', str(path), exc)
            payload = owner
        if payload is None:
            return False
        self._queues.maybe_unblock_corpus_scope(queue, scope)
        if self._queues.corpus_scope_blocked(scope):
            # The queue absorbs the event into the blocked scope's recovery
            # payload; the path itself never reaches the worker.
            self._queues.consume_replay_claim(path)
        elif replay:
            # Overlapping roots can discover the same path. Stamp the actual
            # routing owner, so its pause, overflow, or shutdown can release it.
            self._queues.claim_replay(path, scope)
        return bool(queue.enqueue(str(path), scope=scope, payload=payload))
