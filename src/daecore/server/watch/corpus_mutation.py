"""Apply watched file changes and workspace policy to the served ledger."""

from __future__ import annotations

import os
import time
from dataclasses import replace
from datetime import timedelta
from pathlib import Path
from typing import TYPE_CHECKING

from daecore import exception_text
from daecore.config import Config
from daecore.filesystem_walk import logical_path, logical_relative_path
from daecore.relay_support.diagnostics import stderr_note
from daecore.retrieval.file_turns import MarkedEdit, NextStep, Walked
from daecore.server.watch import events as watch_events
from daecore.server.watch import routing as watch_routing
from daecore.stage_timings import FILE_OPEN_DETAILS, FILE_UPDATE_STAGES, CallTimings, bind_timings

if TYPE_CHECKING:
    from daecore.server.watch.service import WatcherService


def _event_key(path, root):
    """Keep the old spelling of a rename hint. Other aliases route to their resolved ledger key."""
    resolved = logical_relative_path(path, root)
    try:
        spelling = logical_path(path).relative_to(logical_path(root)).as_posix()
    except ValueError:
        return resolved
    return spelling if spelling.casefold() == resolved.casefold() else resolved


def _walk_record(trigger, checked, started, *, replayed):
    """Log one walk: what started it, how it ended and what it cost. A walk that stopped before recording its
    comparison counts as degraded."""
    watch_events.append_reindex_event({
        'kind': 'watcher_sweep', 'pid': os.getpid(), 'workspace_count': 1, 'skipped': 0,
        'degraded': int(checked.kind.next_step is not NextStep.NOBODY), 'enumerated': checked.examined,
        'replay_count': replayed, 'substages': {'total_ms': (time.monotonic() - started) * 1000},
        'trigger': trigger, 'end': str(checked.kind),
    })


class CorpusMutation:
    """Apply watched-file turns and workspace policy to the served index.

    Routing stays with the watcher: this owner asks it which workspace owns a
    path and tells it when the routing view or the watch coverage must change.
    """

    def __init__(self, watcher: WatcherService, serving) -> None:
        self._watcher = watcher
        self._serving = serving
        self._next = {}

    def _embed(self, chunks):
        from daecore.retrieval.embedders import embed_passages

        return embed_passages(chunks, self._serving.delta_embedder)

    def record_edit(self, config, path):
        """Record the key before coalescing, if this process holds write authority."""
        from daecore.daemon.quiescence import background_mutation_unit

        try:
            key = _event_key(path, config.repo_root)
        except (OSError, ValueError):
            return None
        with background_mutation_unit('live-reindex-watcher', trace_routine_lifecycle=False) as admitted:
            if admitted:
                hint = self._serving.file_turns.mark_edit(config, key)
                if isinstance(hint, MarkedEdit):
                    return hint
                if hint in {'contract', 'index-fault'}:
                    return None
        return config

    def apply_delta_event(self, abs_path: Path, config: Config | MarkedEdit | None = None, *, replay: bool = False) -> bool | None:
        """Consume a coalesced edit and decide this file under the writer on the current serving generation."""
        marked = config if isinstance(config, MarkedEdit) else None
        if marked is not None:
            config = marked.config
        if config is None:
            if self._watcher._unverified_workspace(abs_path) is not None:
                return None
            config = self._watcher._config_for_event_path(abs_path)
        if config is None:
            return True
        try:
            key = _event_key(abs_path, config.repo_root)
        except (OSError, ValueError):
            return True
        timings = CallTimings(time.perf_counter(), FILE_UPDATE_STAGES + FILE_OPEN_DETAILS)
        with bind_timings(timings):
            action = self._serving.file_turns.observe(config, key, embed=self._embed, marked=marked)
        if action in {'policy', 'survey'}:
            # The turn left its need in the ledger, a sweep owed or a policy not yet applied. The event is tried again
            # only when the walk may succeed then. Any other next step belongs to someone else, such as the timer for
            # a walk under way or cut short, the regular sweep for a folder no walk can list, or the user.
            if self.reconcile(config, trigger='event').next_step in {NextStep.RETRY_SOON, NextStep.LATER}:
                return None
        if action in {'index-fault', 'contract'}:
            return True
        if action in {'deferred', 'no-index'}:
            return None
        ended = time.perf_counter()
        stages = {name.removesuffix('_ms'): spent for name, spent in timings.snapshot(ended).items()}
        opening = {'database': stages['open'], **{name: stages.pop(name) for name in FILE_OPEN_DETAILS}}
        stages['open'] = sum(opening.values())
        watch_events.append_reindex_event({
            'kind': 'file_turn', 'source_path': key, 'action': 'attempt' if action == 'retry_read' else action or 'waiting',
            'replay': replay,
            'duration_ms': int((ended - timings.started) * 1000),
            'stage_ms': {name: round(spent, 1) for name, spent in stages.items()},
            'open_detail_ms': {name: round(spent, 1) for name, spent in opening.items()},
        })
        return action not in {'retry_read', 'unexamined'}

    def settled(self, config) -> str | None:
        """A timer pass's answer when the pass would change nothing, else None.

        An unusable index waits for the operator, so its ticks neither open it nor repeat the warning.
        """
        if self._serving.index_fault() is not None:
            return 'index-fault'
        if time.monotonic() >= self._next.get(config.workspace_id, 0):
            return None
        return self._serving.file_turns.settled(config)

    def reconcile(self, config, *, trigger, survey_with=None, after_survey=None, watch=None) -> Walked:
        """Settle a workspace in place. The dispatcher takes and releases the writer for each operation.
        ``watch`` hears the look, the comparison and the reads, so health can report them.

        The answer is how the walk ended, which says who acts next; a walk that found nothing changed answers
        ``complete``. Reads left after it, such as files waiting for a retry, stay owed in the ledger for the timer.
        Only the settings observer waits while another walk of the workspace runs. Every other trigger answers
        ``busy`` at once, its request already owed: a new watch owes one here, so a walk begun after it looks."""
        from functools import cache

        from daecore.document_extraction.level import check_daemon_sweep
        from daecore.retrieval.file_ingest import FileRun
        from daecore.retrieval.sweep import next_sweep_after

        check_level = cache(after_survey or check_daemon_sweep)
        turns = self._serving.file_turns
        scheduled = time.monotonic() >= self._next.get(config.workspace_id, 0)
        first = None
        with FileRun(config.workspace_id) as run:
            if trigger in {'startup', 'timer'} and scheduled:
                first = turns.read_before_survey(config, embed=self._embed, run=run, before_read=check_level)
                if first:
                    run.next_pass()
            started = time.monotonic()
            checked = turns.check_workspace(config, trigger=trigger, survey_with=survey_with, scheduled=scheduled,
                                            watch=watch, when_busy='wait' if trigger == 'policy' else 'skip')
            if checked.kind is Walked.BUSY and trigger == 'startup':
                # Let the running walk record its comparison first. Going ahead of it would undo that record.
                owed = turns.request(config, 'watch started during a walk', foreground=False)
                return Walked.BUSY if owed == 'owed' else Walked(owed)
            # From when the walk took its turn, not from when it began to wait for one.
            started += checked.turn_wait
            if not checked.kind.compared:
                if checked.listed:
                    _walk_record(trigger, checked, started, replayed=int(first is not None))
                return checked.kind
            if checked.kind is not Walked.CURRENT:
                check_level()
                elapsed = timedelta(seconds=time.monotonic() - started)
                # Limit the share from start to start. Adding the full interval after the
                # finish would count this pass twice against the lost-event deadline.
                self._next[config.workspace_id] = started + next_sweep_after(elapsed).total_seconds()
            done = turns.drain_ready(config, embed=self._embed, run=run, watch=watch)
        if trigger == 'startup' or checked.kind is not Walked.CURRENT:
            _walk_record(trigger, checked, started, replayed=int(first is not None) + sum(done.counts.values()))
        return Walked.COMPLETE if checked.kind is Walked.CURRENT else checked.kind

    def apply_workspace_policy(self, scope: str, *, position: int | None = None,
                               count: int | None = None) -> bool | None:
        """Apply workspace policy in place. A returning root stays hidden until its scoped publication succeeds.
        Its progress reaches health as the live row would show it; ``position`` of ``count`` places it among the
        workspaces one catch-up applies."""
        from daecore.retrieval.build.vectors import BuildCancelled
        from daecore.retrieval.build.workspace_progress import WorkspaceProgress
        from daecore.retrieval.rebuild import rebuild_index
        from daecore.storage.index.generations import GenerationLeaseHeldError
        try:
            registry = self._watcher._cached_registry()
            entry = registry.get(scope) if registry is not None else None
            if entry is None or entry.disabled or entry.availability not in {'available', 'catchup'}:
                reason = 'unregistered' if entry is None else 'disabled' if entry.disabled else entry.availability
                watch_events.append_reindex_event({'kind': 'watcher_rebuild_skipped', 'scope': scope, 'reason': reason})
                return True
            if self._serving.document_write_withheld(scope):
                return True
            global_config = watch_routing.automatic_corpus_config(self._serving.config(), registry)
            if global_config is None:
                return False
            if entry.availability == 'available':
                self._watcher._invalidate_workspace_routing()
                config = replace(global_config, repo_root=Path(entry.root_path), workspace_id=scope)
                with WorkspaceProgress(entry.display_name, position, count, entry.root_path, report=False) as watch:
                    outcome = self.reconcile(config, trigger='policy', watch=watch)
                # A walk that may succeed soon is tried again with a growing delay, and one put off waits for the
                # workspace or the index to be free. Any other next step is someone else's, so nothing is left for
                # the observer: the regular sweep for a folder that could not be listed, workspace availability for
                # a missing root, the timer for a walk cut short, the user for a held loss or an unusable index.
                if outcome.next_step is NextStep.RETRY_SOON:
                    return False
                if outcome.next_step in {NextStep.LATER, NextStep.CALLER}:
                    return None
                self._watcher._ensure_corpus_watch_coverage()
                return True
            with self._serving.index_updates():
                result = rebuild_index(
                    global_config,
                    registry,
                    workspace_id=scope,
                    embedder_factory=self._serving.index_rebuilds.build_embedder,
                    # Automatic background work: steps aside for a live manual
                    # refresh (the BuildCancelled handler below) instead of
                    # holding the generation lease against it. Operator absorb
                    # calls the same function WITHOUT this flag on purpose.
                    yield_to_manual_priority=True,
                )
        except BuildCancelled as exc:
            # The build yielded to a manual refresh's priority fence at a durable
            # batch boundary. The queue retries it after the fence clears (new
            # admissions defer at the quiescence gate meanwhile).
            watch_events.append_reindex_event({
                'kind': 'watcher_rebuild_preempted',
                'scope': scope,
                'detail': str(exc),
                'pid': os.getpid(),
            })
            stderr_note(
                f'daecore live-reindex: workspace rebuild for {scope} yielded '
                'to a manual refresh; it retries after the manual run completes'
            )
            return None
        except GenerationLeaseHeldError:
            # Another process is publishing; ordinary writer backpressure.
            return None
        except Exception as exc:  # noqa: BLE001 - classify below; queue stays alive
            stderr_note(
                f'daecore live-reindex: workspace policy rebuild failed for '
                f'{scope} ({exception_text.reason(exc)})'
            )
            watch_events.append_reindex_event({
                'kind': 'watcher_policy_rebuild_failed',
                'scope': scope,
                'detail': exception_text.reason(exc),
                'pid': os.getpid(),
            })
            return False

        withheld = result.get('publication_incomplete')
        if withheld:
            watch_events.append_reindex_event({
                'kind': 'watcher_rebuild_withheld',
                'scope': scope,
                'detail': str(withheld),
                'recovery': 'workspace-policy-rebuild',
            })
            return False

        # Reload routing after a returning workspace was published. The
        # pre-publication sentinel may be `{}`, and filling only this scope
        # would strand every other workspace outside live routing.
        self._watcher._invalidate_workspace_routing()
        if scope in result.get('unavailable_workspaces', {}):
            watch_events.append_reindex_event({
                'kind': 'watcher_rebuild_skipped', 'scope': scope,
                'reason': 'workspace-unavailable-after-publication',
                'detail': result['unavailable_workspaces'][scope],
            })
            self._watcher._ensure_corpus_watch_coverage()
            return True
        recovery = (
            'workspace-policy-rebuild'
            if result.get('scoped') is True
            else 'global-policy-rebuild'
        )
        watch_events.append_reindex_event({
            'kind': 'watcher_recovered',
            'scope': scope,
            'recovery': recovery,
            'path_count': int(result.get('chunk_count', 0) or 0),
        })
        self._watcher._ensure_corpus_watch_coverage()
        return True

    def apply_all_workspace_policies(self) -> bool | None:
        """Apply installation policy to each enabled workspace through its own ledger."""
        registry = self._watcher._cached_registry()
        enabled = registry.enabled_workspaces()
        outcomes = [self.apply_workspace_policy(entry.workspace_id, position=position, count=len(enabled))
                    for position, entry in enumerate(enabled, 1)]
        return False if False in outcomes else None if None in outcomes else True
