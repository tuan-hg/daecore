"""Dispatch served ledger work, yielding the writer to waiting edits between files.

One deep module, whose parts are private: ``index_turns`` decides who has the index next, ``walk`` runs one walk of a
workspace, ``drain`` reads what is due, ``comparisons`` answers a quiet tick and ``outcomes`` names how work ended.
"""
from __future__ import annotations

import time
from collections import Counter
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, replace
from datetime import datetime
from threading import Condition, get_ident

from daecore.config import Config
from daecore.retrieval import file_ingest, observed_edits, sweep
from daecore.retrieval.build.ledger_rows import ledger_time
from daecore.retrieval.file_turns.comparisons import LastComparisons
from daecore.retrieval.file_turns.drain import Drain, FileReads
from daecore.retrieval.file_turns.index_turns import (
    IndexTurns,
    TurnRefused,
    defer_when_held,
    raise_when_held,
)
from daecore.retrieval.file_turns.outcomes import NO_TURN, NextStep, PassResult, Walked, WalkResult
from daecore.retrieval.file_turns.walk import WalkOrder, WorkspaceWalk
from daecore.retrieval.ledger_comparison import SettleWatch
from daecore.retrieval.survey_storage import runtime_survey_storage
from daecore.storage.index import file_ledger, generations
from daecore.time_utils import utc_now


@dataclass(frozen=True)
class MarkedEdit:
    """The serving generation that accepted this edit before its quiet window."""
    config: Config
    key: str
    generation: tuple
    action: str | None

    def still_holds(self, config, key: str) -> bool:
        return self.key == key and self.generation == generations.generation_token(config.index_path)


class _WalkTurn:
    """One walk's turn at a workspace: whether and how long it waited for another walk, how many requests the
    ledger refused to record before it began, which it answers if it compares the whole workspace, and whether it
    has listed the workspace."""

    def __init__(self, gate: _WalkGate, scope: str, *, turn_wait: float | None):
        self._gate, self._scope = gate, scope
        self.waited, self.turn_wait = turn_wait is not None, turn_wait or 0.0
        self.refused = gate.refused[scope]
        self.answered = self.listed = False

    def has_unrecorded_requests(self) -> bool:
        """Whether the ledger refused a request that no complete walk begun after it has answered."""
        return self._gate.owes(self._scope)


class _WalkGate:
    """One walk of a workspace at a time, and the requests for a walk that the ledger refused to record."""

    def __init__(self):
        self._changed = Condition()
        self._walking: dict[str, int] = {}  # The thread walking each workspace.
        self.refused: Counter[str] = Counter()
        self._answered: Counter[str] = Counter()  # How many of them a walk that compared everything answered.

    def note_refused(self, scope: str) -> None:
        with self._changed:
            self.refused[scope] += 1

    def owes(self, scope: str) -> bool:
        with self._changed:
            return self.refused[scope] > self._answered[scope]

    @contextmanager
    def turn(self, scope: str, *, wait: bool):
        """Give one walk of ``scope`` at a time its turn, or yield None at once if another runs and ``wait`` is
        False. Edits never take it, and it is taken before the writer, so nothing that holds the writer waits."""
        turn = self._enter(scope, wait=wait)
        if turn is None:
            yield None
            return
        try:
            yield turn
        finally:
            with self._changed:
                del self._walking[scope]
                if turn.answered:
                    self._answered[scope] = max(self._answered[scope], turn.refused)
                self._changed.notify_all()

    def _enter(self, scope: str, *, wait: bool) -> _WalkTurn | None:
        me, turn_wait = get_ident(), None
        with self._changed:
            if me in self._walking.values():
                raise RuntimeError('a walk of a workspace started another walk')
            if scope in self._walking:
                if not wait:
                    return None
                asked = time.monotonic()
                self._changed.wait_for(lambda: scope not in self._walking)
                turn_wait = time.monotonic() - asked
            self._walking[scope] = me
            return _WalkTurn(self, scope, turn_wait=turn_wait)


class FileTurnDispatcher:
    """One per serving lifetime. Each caller runs its own turn under the serving writer and generation lease."""

    def __init__(self, index_updates, *, withheld, contract_fault, stopping=lambda: False):
        self._turns = IndexTurns(index_updates, withheld=withheld, contract_fault=contract_fault)
        self._gate = _WalkGate()
        self._comparisons = LastComparisons()
        self._stopping = stopping

    def settled(self, config) -> str | None:
        """What a timer pass would answer while this workspace owes nothing; None when it must run. This takes
        neither the writer nor the lease, so it can run every second."""
        return self._comparisons.settled(config, utc_now())

    def close(self) -> None:
        """Let the index go while no timer runs, so its file can be replaced or removed. A later tick opens it again."""
        self._comparisons.close()

    def drain_index(self):
        """Share an index only across consecutive work on this drain's thread, including its final page."""
        return self._turns.keep_index()

    def mark_edit(self, config, key: str) -> MarkedEdit | str:
        """Record an edit before its quiet window ends, or say why this index cannot take it."""
        try:
            with self._turns.workspace_turn(config, foreground=True) as (index, policy):
                action = observed_edits.mark_observed(index.conn, config, key, policy, utc_now())
                return MarkedEdit(config, key, generations.generation_token(config.index_path), action)
        except TurnRefused as refused:
            return refused.reason

    def foreground(self, config, key: str, *, embed, now: datetime | None = None) -> str | None:
        """Run this workspace-relative key. Return None if its workspace, generation lease or due mark is unavailable."""
        action = FileReads(config, embed, _clock(now)).take_turn(self._turns, key, foreground=True)
        return None if action in NO_TURN else action

    def observe(self, config, key: str, *, embed, now: datetime | None = None, marked: MarkedEdit | None = None):
        """Persist the edit and give it the next turn, under the current workspace policy."""
        reads = FileReads(config, embed, _clock(now))
        try:
            with self._turns.workspace_turn(config, foreground=True) as (index, policy):
                at = reads.clock()
                if marked is not None and marked.still_holds(config, key):
                    signal = marked.action
                else:
                    signal = observed_edits.mark_observed(index.conn, config, key, policy, at)
                return signal or reads.read(index, policy, key, at, watched_edit=True)
        except TurnRefused as refused:
            return refused.reason

    def request(self, config, reason: str, *, foreground=True) -> str:
        """Record a lost-event request in the generation that will have to answer it. Like an edit, it goes ahead
        of background work, so a walk recording its comparison can give way and record nothing. A caller that owes
        a sweep because a walk is running passes ``foreground=False`` and waits for that walk's record instead."""
        try:
            with self._turns.workspace_turn(config, foreground=foreground) as (index, _policy):
                sweep.owe_sweep(index.conn, config.workspace_id, reason, utc_now())
        except TurnRefused as refused:
            return refused.reason
        return 'owed'

    def note_unrecorded(self, config) -> None:
        """Remember a request for a walk that :meth:`request` could not record, so that a walk which waited for
        another still answers it. Only a walk that begins after this note and compares everything answers it."""
        self._gate.note_refused(config.workspace_id)

    @runtime_survey_storage()
    def check_workspace(self, config, *, trigger, survey_with=None, scheduled=True,
                        watch: SettleWatch | None = None, wait_turn=False, when_busy='wait') -> WalkResult:
        """Apply policy and compare this workspace. Only an explicit sync releases a proven mass loss.
        ``watch`` hears the files the look finds and the comparison's progress. With ``wait_turn``, an
        index another holder has raises ``GenerationLeaseHeldError`` instead of deferring, so a caller
        holding operator priority can wait for it.

        One walk of a workspace runs at a time in this process, and a walk never starts another. While one
        runs, ``when_busy='skip'`` answers ``busy`` at once and ``'wait'`` waits for it. A walk that waited
        then walks only if something is still owed, unless it is a sync's full check or brings its own
        traversal (``survey_with``). A stop or maintenance waits for the walks already admitted, so a walk
        that waited while background work was asked to stop answers ``deferred`` and does not begin."""
        if when_busy not in {'wait', 'skip'}:
            raise ValueError(f'unknown busy policy {when_busy!r}')
        order = WalkOrder(trigger, survey_with, scheduled, watch, raise_when_held if wait_turn else defer_when_held)
        with self._gate.turn(config.workspace_id, wait=when_busy == 'wait') as turn:
            if turn is None:
                return WalkResult(Walked.BUSY)
            if turn.waited and self._stopping():
                result = WalkResult(Walked.DEFERRED)
            else:
                result = WorkspaceWalk(self._turns, self._comparisons, config, order, turn=turn, clock=utc_now).run()
            return replace(result, turn_wait=turn.turn_wait, listed=turn.listed)

    def read_before_survey(self, config, *, embed, run, before_read) -> str | None:
        """Give durable read work one turn before a possibly cold walk on the same thread."""
        now = utc_now()
        try:
            with self._turns.turn(config, foreground=False) as index:
                key = file_ledger.first_queued_read(index.conn, config.workspace_id, ledger_time(now))
        except TurnRefused:
            return None
        if key is None:
            return None
        before_read()
        action = FileReads(config, embed, _clock(now), run).take_turn(self._turns, key)
        return None if action in NO_TURN else action

    def drain_pass(self, config, *, embed, now=None, on_turn=None) -> PassResult:
        """Read due files before withdrawals, reporting contention separately from exhaustion. The pass
        shares one run of file reads (``file_ingest.FileRun``)."""
        with self.drain_index(), file_ingest.FileRun(config.workspace_id) as run:
            return Drain(self._turns, FileReads(config, embed, _clock(now), run), on_turn=on_turn).one_pass()

    def drain_ready(self, config, *, embed, now=None, on_turn=None, run=None, watch: SettleWatch | None = None,
                    wait_for_lease=None) -> PassResult:
        """Restart at the first key after a productive pass. A blocked or unreadable file waits for a later tick.
        ``watch`` hears each pass's due files and turns. A manual sync shares its ``wait_for_lease`` with
        the workspace comparison, every page and every file so a wait never repeats completed work."""
        with self.drain_index(), (nullcontext(run) if run is not None else file_ingest.FileRun(config.workspace_id)) as run:
            reads = FileReads(config, embed, _clock(now), run, wait_for_lease or defer_when_held)
            return Drain(self._turns, reads, watch=watch, on_turn=on_turn).until_quiet()

    def drain(self, config, *, embed, now=None, on_turn=None) -> dict[str, int]:
        """Counts for one pass of the pending keys."""
        return self.drain_pass(config, embed=embed, now=now, on_turn=on_turn).counts


def _clock(now: datetime | None):
    """The time each turn reads at: the caller's, or the moment the turn has the index."""
    return utc_now if now is None else lambda: now


__all__ = ['FileTurnDispatcher', 'MarkedEdit', 'NextStep', 'PassResult', 'WalkResult', 'Walked']
