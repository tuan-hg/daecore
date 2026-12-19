"""Read what is due: one file's turn, and passes over every due file of a workspace."""
from __future__ import annotations

from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime

from daecore.config import Config
from daecore.ignore_policy import WorkspaceIgnore
from daecore.retrieval import due_files, file_ingest
from daecore.retrieval.build.ledger_rows import ledger_time
from daecore.retrieval.due_files import Reading
from daecore.retrieval.file_turns.index_turns import IndexTurns, TurnRefused, defer_when_held
from daecore.retrieval.file_turns.outcomes import NO_TURN, PassResult
from daecore.retrieval.ledger_comparison import UNWATCHED, SettleWatch
from daecore.retrieval.workspace_rules import WorkspaceRules
from daecore.storage.index import file_ledger


@dataclass(frozen=True)
class FileReads:
    """How files of one workspace are read: the model, the clock, the run of reads they share, and what a turn does
    while another holder has the index."""
    config: Config
    embed: file_ingest.Embed
    clock: Callable[[], datetime]
    run: file_ingest.FileRun | None = None
    take_lease: Callable = defer_when_held

    def read(self, index, policy, key: str, now: datetime, *, watched_edit: bool = False) -> str | None:
        """Read ``key`` in a turn the caller holds. Answers ``policy`` while the workspace's policy is not applied."""
        config = self.config
        turns = due_files.workspace_turns(
            index.conn, WorkspaceRules.under(config.workspace_id, config.repo_root, policy),
            WorkspaceIgnore(config.repo_root, policy.ignore_patterns),
            Reading(config, self.embed, now, checked_geometry=index.geometry, watched_edit=watched_edit), run=self.run)
        return turns.take(key) if turns is not None else 'policy'

    def take_turn(self, turns: IndexTurns, key: str, *, foreground: bool = False) -> str | None:
        """Give ``key`` its own turn. The answer is in ``NO_TURN`` when it got none."""
        try:
            with turns.workspace_turn(self.config, foreground=foreground, take_lease=self.take_lease) as (index, policy):
                return self.read(index, policy, key, self.clock())
        except TurnRefused as refused:
            return refused.reason


class Drain:
    """Give a workspace's due files their turns, reads before withdrawals, letting edits go between files."""

    def __init__(self, turns: IndexTurns, reads: FileReads, *, watch: SettleWatch | None = None,
                 on_turn: Callable[[str, str], None] | None = None):
        self._turns, self._reads = turns, reads
        self._watch, self._on_turn = watch or UNWATCHED, on_turn

    def until_quiet(self) -> PassResult:
        """Start again at the first key after each productive pass."""
        total: Counter[str] = Counter()
        while True:
            result = self.one_pass()
            total.update(result.counts)
            if result.end != 'visited':
                return PassResult(result.end, dict(total))
            self._reads.run.next_pass()

    def one_pass(self) -> PassResult:
        """Visit the due keys once, reporting contention separately from exhaustion."""
        done: Counter[str] = Counter()
        pending = False
        try:
            for keys in self._pages():
                pending = True
                for key in keys:
                    action = self._take(key)
                    if action in NO_TURN:
                        return PassResult(action, dict(done))
                    if action is not None:
                        done[action] += 1
                        self._tell(key, action)
        except TurnRefused as refused:
            return PassResult(refused.reason, dict(done))
        return PassResult(_pass_end(done, pending=pending), dict(done))

    def _pages(self):
        pages, reads = file_ledger.TurnPages(), self._reads
        scope = reads.config.workspace_id
        while pages.after is not None:
            with self._turns.turn(reads.config, foreground=False, take_lease=reads.take_lease) as index:
                at = ledger_time(reads.clock())
                if self._watch is not UNWATCHED and pages.after == '':
                    self._watch.reads(sum(len(due) for due in file_ledger.due_files(index.conn, scope, at)))
                keys = pages.next_page(index.conn, scope, at)
            if keys is not None:
                yield keys

    def _take(self, key: str) -> str | None:
        self._watch.turn(key)
        action = self._reads.take_turn(self._turns, key)
        self._watch.turned(key, action)
        return action

    def _tell(self, key: str, action: str) -> None:
        if self._on_turn is not None:
            self._on_turn(key, action)


def _pass_end(done: Counter[str], *, pending: bool) -> str:
    if done['unexamined']:
        return 'unexamined'
    if done:
        return 'visited'
    return 'waiting' if pending else 'empty'
