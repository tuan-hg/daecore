"""Give a workspace's due files their turns: read each as it is now, or withdraw what is proven gone.

``retrieval.sweep`` marks the files. A turn reads the file, not the mark that queued it, and changes one file's rows
in its own transaction, so a stop between turns loses nothing.
"""
from __future__ import annotations

from collections import Counter
from collections.abc import Callable
from contextlib import nullcontext
from dataclasses import dataclass, replace
from datetime import datetime
from itertools import pairwise
from pathlib import Path

from daecore.config import Config
from daecore.retrieval import file_ingest
from daecore.retrieval.build import ledger_rows
from daecore.retrieval.build.vectors import BuildCancelled
from daecore.retrieval.file_owners import FileOwners, root_available
from daecore.retrieval.ledger_comparison import UNWATCHED, SettleWatch
from daecore.retrieval.sweep import commit, record_sweep_owed
from daecore.retrieval.workspace_rules import WorkspaceRules
from daecore.storage.index import file_ledger
from daecore.storage.index.file_ledger import LedgerFile


@dataclass(frozen=True)
class Reading:
    """How due files are read: the workspace's configuration, the model, and the time the work belongs to.

    ``history`` is the generation before the one being written, for a file that one holds no history of. A private
    build may stop at ``checkpoint``, ``watch`` shows the work, and ``can_prepare`` says whether there is memory to read
    the next file ahead. A single file's turn can pass the passage geometry its index was already checked for, as
    ``checked_geometry``; ``watched_edit`` says the watcher reported the edit, so a file still being written gets a quick
    retry."""

    config: Config
    embed: file_ingest.Embed
    now: datetime
    history: object | None = None
    checkpoint: Callable[[], None] = lambda: None
    watch: SettleWatch = UNWATCHED
    can_prepare: Callable[[], bool] | None = None
    checked_geometry: object | None = None
    watched_edit: bool = False


def drain(conn, rules: WorkspaceRules, ignore_rules, reading: Reading, *, run: file_ingest.FileRun | None = None,
          on_turn: Callable[[str, str], None] | None = None, first_file: str | None = None) -> dict[str, int]:
    """Give due reads, then withdrawals, their turns in path order, returning a count per action.

    Read the pending keys one page at a time and recheck each key before its turn. A mark behind the
    cursor waits for the next drain. A file read for storage is written once the next file's model work has
    started, or before any other write, so the two overlap; the drain ends with every file written. A caller
    that needs individual outcomes receives (path, action) through ``on_turn`` as the files are written. A
    private build may stop at the reading's ``checkpoint`` before the first turn or after a file's turn, and a stop or an
    error writes the file waiting to be written first. With ``first_file``, try that path first and stop at
    the first searchable file, writing each file at once.

    A turn reads the file as it is now, not the mark that queued it. A file that is there and that its owner still
    takes, by the path its owner's walk reached it by or by discovery's rules, is read under that owner. One
    proven gone, replaced by a folder, or left out by discovery's own rules is withdrawn, as is a loss a complete
    look proved when the present agrees. A loss no turn can prove is marked ``confirm`` and waits for a complete
    look, which the workspace is owed. Nothing runs while the workspace's root is missing or its policy waits for
    its pass; a changed ignore file stops the turns and owes that pass. ``ignore_rules`` are the workspace's. The
    drain is one run of file reads (``file_ingest.FileRun``).
    """
    reading.checkpoint()
    with (nullcontext(run) if run is not None else file_ingest.FileRun(rules.workspace_id)) as run:
        turns = workspace_turns(conn, rules, ignore_rules, reading, run=run)
        if turns is None:
            return {}
        # A file's write waits until the next file's model work has started, so the two overlap. The first file of
        # an initial add is written at once, since it decides when the add is first searchable.
        deferring, run.defer_writes = run.defer_writes, first_file is None
        draining = _Drain(conn, rules.workspace_id, reading, turns, on_turn, first_file)
        try:
            draining.take_turns()
            run.write_pending()
        except BaseException as stopping:
            # A cooperative stop or an error commits the complete pending file before it ends the turns. An
            # interrupt drops it, and it is read again.
            run.end_pending(stopping, write=isinstance(stopping, (Exception, BuildCancelled)))
            raise
        finally:
            run.defer_writes = deferring
        return dict(draining.done)


class _Drain:
    """One pass over a workspace's due files, counting what became of each."""

    def __init__(self, conn, workspace_id: str, reading: Reading, turns: Turns, on_turn, first_file: str | None):
        self._conn, self._workspace_id, self._reading, self._turns = conn, workspace_id, reading, turns
        self._on_turn, self._first_file = on_turn, first_file
        self.done: Counter[str] = Counter()

    def take_turns(self) -> None:
        for keys in self._batches():
            for key, following in pairwise((*keys, None)):
                if not self._take(key, following):
                    return

    def _batches(self):
        watch, at = self._reading.watch, ledger_rows.ledger_time(self._reading.now)
        if self._first_file:
            watch.reads(1)
            yield (self._first_file,)
        if watch is not UNWATCHED:
            watch.reads(sum(len(keys) for keys in file_ledger.due_files(self._conn, self._workspace_id, at)))
        pages = file_ledger.TurnPages()
        while pages.after is not None:
            yield pages.next_page(self._conn, self._workspace_id, at) or ()

    def _take(self, key: str, following: str | None) -> bool:
        """Give ``key`` its turn and say whether the drain goes on."""
        reading = self._reading
        reading.watch.turn(key)
        outcome = self._turns.take(key, following=following if reading.can_prepare else None)
        if isinstance(outcome, PendingTurn):
            outcome.when_written(lambda written: self._finished(key, written))
            reading.checkpoint()  # A stop here commits the file first.
            return True
        self._finished(key, outcome)
        if outcome == 'policy':
            return False
        if outcome is None:
            return True
        reading.checkpoint()
        return not (self._first_file and outcome == 'indexed' and has_passages(self._conn, self._workspace_id))

    def _finished(self, key: str, outcome: str | None) -> None:
        self._reading.watch.turned(key, outcome)
        if outcome is not None and outcome != 'policy':
            self.done[outcome] += 1
            if self._on_turn is not None:
                self._on_turn(key, outcome)


def workspace_turns(conn, rules: WorkspaceRules, ignore_rules, reading: Reading, *,
                    run: file_ingest.FileRun | None = None) -> Turns | None:
    """Prepare keyed turns while the caller owns the writer. An unavailable root or an unapplied policy waits.

    A caller giving several files their turns shares ``run`` across them."""
    recorded = file_ledger.read_workspace(conn, rules.workspace_id)
    if recorded is None or not recorded.has_applied(rules.policy_sha256):
        return None
    if not root_available(Path(rules.root)):
        return None
    owners = FileOwners(conn, rules, ignore_rules, recorded, now=reading.now,
                        write_pending=None if run is None else run.write_pending)
    return Turns(conn, rules, ignore_rules, reading, owners, run=run)


class Turns:
    """The turns of one workspace's due files: each is read for the owner ``owners`` finds, withdrawn or left to wait."""

    def __init__(self, conn, rules: WorkspaceRules, ignore_rules, reading: Reading, owners: FileOwners, *,
                 run: file_ingest.FileRun | None = None):
        self.conn, self.workspace_id, self.root = conn, rules.workspace_id, Path(rules.root)
        self.policy_sha256 = rules.policy_sha256
        self.ignore_rules, self.reading, self.owners, self.run = ignore_rules, reading, owners, run
        self.confirmation_owed = False

    def take(self, key: str, *, following: str | None = None) -> str | PendingTurn | None:
        """Run just this file if its mark is runnable now, and read ``following`` ahead while it does. A changed
        ignore policy stops this workspace. In a run that defers writes, a file read for storage returns its
        ``PendingTurn``."""
        choice = self.owners.choose(key)
        if choice == 'policy':
            self._commit_now(lambda: file_ledger.write_workspace(self.conn, replace(
                file_ledger.read_workspace(self.conn, self.workspace_id), policy_owed=self.policy_sha256)))
        if choice == 'confirm':
            return self._confirm(key)
        if not isinstance(choice, tuple):
            return choice
        if following is None:
            return self._apply(*choice, prepare_next=None)

        failure = None

        def prepare(geometry):
            nonlocal failure
            try:
                self._prepare(following, choice[0], geometry)
            except Exception as exc:  # noqa: BLE001 - raise outside the current file's failure handler
                failure = exc

        result = self._apply(*choice, prepare_next=prepare)
        if failure is not None:
            raise failure
        return result

    def _prepare(self, key: str, current: LedgerFile, geometry) -> None:
        """Read the text of the next file ahead, when its own turn would read it and there is memory for it."""
        if not self.reading.can_prepare():
            return
        upcoming = self.owners.choose(key, preparing_after=current)
        if isinstance(upcoming, tuple) and upcoming[1] is not None:
            row, source = upcoming
            self.run.prepare_text(self.reading.config, source, self.root / row.source_path, row.source_path, geometry,
                                  self.ignore_rules)

    def _confirm(self, key: str) -> str:
        def mark_and_request():
            file_ledger.mark(self.conn, self.workspace_id, {key: 'confirm'}, ledger_rows.ledger_time(self.reading.now))
            if not self.confirmation_owed:
                record_sweep_owed(self.conn, self.workspace_id, 'losses that need a complete look',
                                  self.reading.now)

        self._commit_now(mark_and_request)
        self.confirmation_owed = True
        return 'confirm'

    def _commit_now(self, write: Callable[[], None]) -> None:
        """Commit ``write`` after the run's pending file, so writes keep the turns' order."""
        if self.run is not None:
            self.run.write_pending()
        commit(self.conn, write)

    def _apply(self, row: LedgerFile, source, *, prepare_next) -> str | PendingTurn | None:
        """Read the file under ``source``, or withdraw it when there is none."""
        reading = self.reading
        result = file_ingest.ingest_file(reading.config, source, self.root / row.source_path, conn=self.conn,
                                         embed=reading.embed, now=reading.now, history=reading.history, run=self.run,
                                         checked_geometry=reading.checked_geometry, watched_edit=reading.watched_edit,
                                         ignore_rules=self.ignore_rules, prepare_next=prepare_next)
        pending = self.run.pending_write(result) if self.run is not None else None
        if pending is not None:
            return PendingTurn(pending, self._outcome)
        return self._outcome(result)

    def _outcome(self, result: file_ingest.IngestResult) -> str | None:
        if result.action == 'waiting':
            return None  # Leave this read queued without making the drain take another pass.
        if self.reading.watched_edit and result.action == 'attempt' and result.row.next_attempt_at == result.row.attempted_at:
            return 'retry_read'
        return result.action


@dataclass(frozen=True)
class PendingTurn:
    """A file's turn whose write waits for the next file's model work. Its outcome is known once it is written."""

    pending: file_ingest.PendingWrite
    outcome: Callable[[file_ingest.IngestResult], str | None]

    def when_written(self, report: Callable[[str | None], None]) -> None:
        self.pending.when_written(lambda result: report(self.outcome(result)))


def has_passages(conn, workspace_id: str) -> bool:
    return conn.execute('SELECT 1 FROM chunks WHERE workspace_id=? AND memory_id IS NULL LIMIT 1',
                        (workspace_id,)).fetchone() is not None


__all__ = ['PendingTurn', 'Reading', 'Turns', 'drain', 'has_passages', 'workspace_turns']
