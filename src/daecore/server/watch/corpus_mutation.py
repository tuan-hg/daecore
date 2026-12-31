"""Apply watched file changes to the served ledger, and compare workspaces with it."""

from __future__ import annotations

import os
import threading
import time
from datetime import timedelta
from pathlib import Path

from daecore.config import Config
from daecore.filesystem_walk import logical_path, logical_relative_path
from daecore.retrieval.file_turns import MarkedEdit, NextStep, Walked
from daecore.server import search_upkeep
from daecore.server.watch import event_log, relevance, update_policy
from daecore.server.watch.workspaces import WatchedWorkspaces
from daecore.stage_timings import FILE_OPEN_DETAILS, FILE_UPDATE_STAGES, CallTimings, bind_timings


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
    event_log.append_reindex_event({
        'kind': 'watcher_sweep', 'pid': os.getpid(), 'workspace_count': 1, 'skipped': 0,
        'degraded': int(checked.kind.next_step is not NextStep.NOBODY), 'enumerated': checked.examined,
        'replay_count': replayed, 'substages': {'total_ms': (time.monotonic() - started) * 1000},
        'trigger': trigger, 'end': str(checked.kind),
    })


def _turn_record(key, action, timings, *, replay):
    """Log one file's turn and where its time went, the opening of its index apart."""
    ended = time.perf_counter()
    stages = {name.removesuffix('_ms'): spent for name, spent in timings.snapshot(ended).items()}
    opening = {'database': stages['open'], **{name: stages.pop(name) for name in FILE_OPEN_DETAILS}}
    stages['open'] = sum(opening.values())
    event_log.append_reindex_event({
        'kind': 'file_turn', 'source_path': key, 'action': 'attempt' if action == 'retry_read' else action or 'waiting',
        'replay': replay,
        'duration_ms': int((ended - timings.started) * 1000),
        'stage_ms': {name: round(spent, 1) for name, spent in stages.items()},
        'open_detail_ms': {name: round(spent, 1) for name, spent in opening.items()},
    })


class CorpusMutation:
    """Give watched files their turns and workspaces their comparisons in the served index."""

    def __init__(self, workspaces: WatchedWorkspaces, serving, *, stopping: threading.Event) -> None:
        self._workspaces = workspaces
        self._serving = serving
        self._stopping = stopping
        # When each workspace's next regular sweep is due.
        self._next: dict[str | None, float] = {}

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

    def apply_delta_event(self, abs_path: Path, config: Config | MarkedEdit | None = None, *,
                          replay: bool = False) -> bool | None:
        """Consume a coalesced edit and decide this file under the writer on the current serving generation.

        True finishes the event, False retries it after a failed attempt and None puts it off."""
        marked = config if isinstance(config, MarkedEdit) else None
        if marked is not None:
            config = marked.config
        if config is None:
            if self._workspaces.unverified_owner(abs_path) is not None:
                return None
            config = self._workspaces.config_for(abs_path)
        if config is None:
            return True
        try:
            key = _event_key(abs_path, config.repo_root)
        except (OSError, ValueError):
            return True
        timings = CallTimings(time.perf_counter(), FILE_UPDATE_STAGES + FILE_OPEN_DETAILS)
        with bind_timings(timings):
            action = self._serving.file_turns.observe(config, key, embed=self._embed, marked=marked)
        if action in {'policy', 'survey'} and self._walk_comes_back(config):
            return None
        if action in {'index-fault', 'contract'}:
            return True
        if action in {'deferred', 'no-index'}:
            return None
        _turn_record(key, action, timings, replay=replay)
        search_upkeep.index_written()
        return action not in {'retry_read', 'unexamined'}

    def _walk_comes_back(self, config: Config) -> bool:
        """Walk the workspace of a file whose turn needs it. Whether the file is worth another try soon.

        The turn left its need in the ledger, a sweep owed or a policy not yet applied. The event is tried again only
        when the walk may succeed then. Any other next step belongs to someone else, such as the timer for a walk
        under way or cut short, the regular sweep for a folder no walk can list, or the user."""
        return self.reconcile(config, trigger='event').next_step in {NextStep.RETRY_SOON, NextStep.LATER}

    def reconcile_watched(self, trigger: str, *, roots=None) -> dict[str, Walked | str]:
        """Give each watched registration a survey when due and drain its durable file marks.

        Each workspace's answer is how its walk ended, ``failed`` when settling it raised, or, on a timer tick
        that found nothing owed, what that look found. ``roots`` limits the pass to the workspaces there."""
        from functools import cache

        from daecore.document_extraction.binding import check_daemon_sweep
        from daecore.workspace.identity import root_key

        after_survey = cache(check_daemon_sweep)  # All surveyed workspaces share this one check.
        return {scope: self._reconcile_one(scope, config, trigger, after_survey)
                for scope, config in self._workspaces.configs().items()
                if roots is None or root_key(config.repo_root) in roots}

    def _reconcile_one(self, scope: str, config: Config, trigger: str, after_survey) -> Walked | str:
        from daecore.daemon.quiescence import background_mutation_unit

        if self._stopping.is_set() or not update_policy.automatic_sync_enabled():
            return Walked.DEFERRED
        if trigger == 'timer' and (settled := self._settled(config)) is not None:
            return settled
        with background_mutation_unit('live-reindex-watcher', trace_routine_lifecycle=False) as admitted:
            if not admitted:
                return Walked.DEFERRED
            try:
                end = self.reconcile(config, trigger=trigger, after_survey=after_survey)
            except Exception as exc:  # noqa: BLE001 - a workspace cannot prevent its neighbors running
                end = 'failed'
                event_log.queue_error('corpus-sweep', scope, exc)
            # The comparison may have applied other rules: the next skip asks the index again.
            relevance.forget_index_answer(Path(config.repo_root))
            return end

    def _settled(self, config: Config) -> str | None:
        """A timer pass's answer when the pass would change nothing, else None.

        An unusable index waits for the operator, so its ticks neither open it nor repeat the warning.
        """
        if self._serving.index_fault() is not None:
            return 'index-fault'
        return None if self._sweep_due(config) else self._serving.file_turns.settled(config)

    def _sweep_due(self, config: Config) -> bool:
        return time.monotonic() >= self._next.get(config.workspace_id, 0)

    def reconcile(self, config: Config, *, trigger: str, after_survey=None, watch=None) -> Walked:
        """Settle a workspace in place. The dispatcher takes and releases the writer for each operation.
        ``watch`` hears the look, the comparison and the reads, so health can report them.

        The answer is how the walk ended, which says who acts next; a walk that found nothing changed answers
        ``complete``. Reads left after it, such as files waiting for a retry, stay owed in the ledger for the timer.
        Only the settings observer waits while another walk of the workspace runs. Every other trigger answers
        ``busy`` at once, its request already owed: a new watch owes one here, so a walk begun after it looks."""
        from functools import cache

        from daecore.document_extraction.binding import check_daemon_sweep
        from daecore.retrieval.file_ingest import FileRun

        check_level = cache(after_survey or check_daemon_sweep)
        turns = self._serving.file_turns
        scheduled = self._sweep_due(config)
        replayed = 0
        with FileRun(config.workspace_id) as run:
            if trigger in {'startup', 'timer'} and scheduled:
                first = turns.read_before_survey(config, embed=self._embed, run=run, before_read=check_level)
                replayed += first is not None
                if first:
                    run.next_pass()
            started = time.monotonic()
            checked = turns.check_workspace(config, trigger=trigger, scheduled=scheduled, watch=watch,
                                            when_busy='wait' if trigger == 'policy' else 'skip')
            if checked.kind is Walked.BUSY and trigger == 'startup':
                # Let the running walk record its comparison first. Going ahead of it would undo that record.
                owed = turns.request(config, 'watch started during a walk', foreground=False)
                return Walked.BUSY if owed == 'owed' else Walked(owed)
            # From when the walk took its turn, not from when it began to wait for one.
            started += checked.turn_wait
            if checked.kind.compared:
                if checked.kind is not Walked.CURRENT:
                    check_level()
                    self._put_off_sweep(config, started)
                done = turns.drain_ready(config, embed=self._embed, run=run, watch=watch)
                replayed += sum(done.counts.values())
        if replayed:
            search_upkeep.index_written()
        if checked.listed or (trigger == 'startup' and checked.kind.compared):
            _walk_record(trigger, checked, started, replayed=replayed)
        return Walked.COMPLETE if checked.kind is Walked.CURRENT else checked.kind

    def _put_off_sweep(self, config: Config, started: float) -> None:
        """Limit the share from start to start. Adding the full interval after the finish would count this pass twice
        against the lost-event deadline."""
        from daecore.retrieval.sweep import next_sweep_after

        elapsed = timedelta(seconds=time.monotonic() - started)
        self._next[config.workspace_id] = started + next_sweep_after(elapsed).total_seconds()
