"""Bring the served index under changed settings, one workspace at a time."""
from __future__ import annotations

import os
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path

from daecore import exception_text
from daecore.config import Config
from daecore.relay_support.diagnostics import stderr_note
from daecore.retrieval.file_turns import NextStep
from daecore.server.watch import event_log, update_policy
from daecore.server.watch.corpus_mutation import CorpusMutation
from daecore.server.watch.workspaces import WatchedWorkspaces


class SettingsUpdates:
    """Apply a workspace's policy in place, and say how far it got.

    Each answer is True when finished, False to try again after a growing delay and None when an expected fence
    deferred it. ``cover`` brings the watched roots up to date once a workspace can be served.
    """

    def __init__(self, serving, workspaces: WatchedWorkspaces, mutation: CorpusMutation, *,
                 cover: Callable[[], object]) -> None:
        self._serving = serving
        self._workspaces = workspaces
        self._mutation = mutation
        self._cover = cover
        # The update in progress, for health: when it started and what a terminal's live row would show now.
        self.progress: dict[str, object] | None = None

    def apply(self, scope: str) -> bool | None:
        with self._reporting_progress():
            return self._apply(scope)

    def apply_all(self) -> bool | None:
        """Apply installation policy to each enabled workspace through its own ledger."""
        with self._reporting_progress():
            enabled = self._workspaces.registry().enabled_workspaces()
            outcomes = [self._apply(entry.workspace_id, place=(position, len(enabled)))
                        for position, entry in enumerate(enabled, 1)]
        return False if False in outcomes else None if None in outcomes else True

    @contextmanager
    def _reporting_progress(self) -> Iterator[None]:
        """Keep in ``progress`` the workspace being worked on, the step with its count, and the folder or file it
        is on."""
        from daecore import term

        started = {'started_at': time.time(), 'stage': None, 'done': None, 'total': None, 'note': None,
                   'tally': None, 'place': None, 'heading': None}

        def observe(event):
            self.progress = {**started, 'stage': event.label, 'done': event.done, 'total': event.total,
                             'note': event.note or None, 'tally': event.tally, 'place': event.place or None,
                             'heading': list(event.heading) if event.heading else None}

        self.progress = started
        try:
            with term.observe_progress(observe):
                yield
        finally:
            self.progress = None

    def _apply(self, scope: str, *, place: tuple[int | None, int | None] = (None, None)) -> bool | None:
        """``place`` is the workspace's position and the count among those one pass applies."""
        from daecore.retrieval.build.vectors import BuildCancelled
        from daecore.storage.index.generations.lease import GenerationLeaseHeldError

        try:
            registry = self._workspaces.registry()
            entry = registry.get(scope) if registry is not None else None
            skipped = _why_skipped(entry)
            if skipped is not None:
                event_log.append_reindex_event({'kind': 'watcher_rebuild_skipped', 'scope': scope, 'reason': skipped})
                return True
            if self._serving.document_write_withheld(scope):
                return True
            config = update_policy.automatic_corpus_config(self._serving.config(), registry)
            if config is None:
                return False
            if entry.availability == 'available':
                return self._compare(entry, config, place)
            result = self._rebuild(scope, registry, config)
        except BuildCancelled as exc:
            # The build yielded to a manual refresh's priority fence at a durable
            # batch boundary. The queue retries it after the fence clears (new
            # admissions defer at the quiescence gate meanwhile).
            _report('watcher_rebuild_preempted', scope, str(exc),
                    f'workspace rebuild for {scope} yielded to a manual refresh; '
                    'it retries after the manual run completes')
            return None
        except GenerationLeaseHeldError:
            # Another process is publishing; ordinary writer backpressure.
            return None
        except Exception as exc:  # noqa: BLE001 - reported here; the queue stays alive
            reason = exception_text.reason(exc)
            _report('watcher_policy_rebuild_failed', scope, reason,
                    f'workspace policy rebuild failed for {scope} ({reason})')
            return False
        return self._returned(scope, result)

    def _compare(self, entry, config: Config, place: tuple[int | None, int | None]) -> bool | None:
        """Walk a workspace whose folder is there under its new policy. Its progress reaches health as the live row
        would show it."""
        from daecore.retrieval.build.workspace_progress import WorkspaceProgress

        self._workspaces.invalidate()
        config = replace(config, repo_root=Path(entry.root_path), workspace_id=entry.workspace_id)
        with WorkspaceProgress(entry.display_name, *place, entry.root_path, report=False) as watch:
            next_step = self._mutation.reconcile(config, trigger='policy', watch=watch).next_step
        # A walk that may succeed soon is tried again with a growing delay, and one put off waits for the
        # workspace or the index to be free. Any other next step is someone else's, so nothing is left for
        # the observer: the regular sweep for a folder that could not be listed, workspace availability for
        # a missing root, the timer for a walk cut short, the user for a held loss or an unusable index.
        if next_step is NextStep.RETRY_SOON:
            return False
        if next_step in {NextStep.LATER, NextStep.CALLER}:
            return None
        self._cover()
        return True

    def _rebuild(self, scope: str, registry, config: Config) -> dict:
        """Build a returning workspace. Its root stays hidden until this scoped publication succeeds."""
        from daecore.retrieval.rebuild import rebuild_index

        with self._serving.index_updates():
            return rebuild_index(
                config,
                registry,
                workspace_id=scope,
                embedder_factory=self._serving.index_rebuilds.build_embedder,
                # Automatic background work: steps aside for a live manual
                # refresh (the BuildCancelled handler above) instead of
                # holding the generation lease against it. Operator absorb
                # calls the same function WITHOUT this flag on purpose.
                yield_to_manual_priority=True,
            )

    def _returned(self, scope: str, result: dict) -> bool:
        """Watch a returning workspace again once its publication is complete."""
        withheld = result.get('publication_incomplete')
        if withheld:
            event_log.append_reindex_event({
                'kind': 'watcher_rebuild_withheld',
                'scope': scope,
                'detail': str(withheld),
                'recovery': 'workspace-policy-rebuild',
            })
            return False
        # Reload routing after a returning workspace was published. The
        # pre-publication sentinel may be `{}`, and filling only this scope
        # would strand every other workspace outside live routing.
        self._workspaces.invalidate()
        unavailable = result.get('unavailable_workspaces', {})
        event_log.append_reindex_event({
            'kind': 'watcher_rebuild_skipped', 'scope': scope,
            'reason': 'workspace-unavailable-after-publication',
            'detail': unavailable[scope],
        } if scope in unavailable else {
            'kind': 'watcher_recovered',
            'scope': scope,
            'recovery': 'workspace-policy-rebuild' if result.get('scoped') is True else 'global-policy-rebuild',
            'path_count': int(result.get('chunk_count', 0) or 0),
        })
        self._cover()
        return True


def _why_skipped(entry) -> str | None:
    """Why a workspace needs no update now. One whose folder is away gets its update when it returns."""
    if entry is None:
        return 'unregistered'
    if entry.disabled:
        return 'disabled'
    return None if entry.availability in {'available', 'catchup'} else entry.availability


def _report(kind: str, scope: str, detail: str, note: str) -> None:
    stderr_note(f'daecore live-reindex: {note}')
    event_log.append_reindex_event({'kind': kind, 'scope': scope, 'detail': detail, 'pid': os.getpid()})
