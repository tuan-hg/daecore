"""One walk of a workspace: list it, compare the listing with its ledger and record the difference.

The listing and the comparison hold no writer, so edits go on meanwhile. Before anything is recorded the walk looks for
what changed since its snapshot, first in a new one and then under the writer.
"""
from __future__ import annotations

from collections.abc import Callable
from contextlib import ExitStack, closing, contextmanager
from dataclasses import dataclass
from pathlib import Path

from daecore.eligibility import survey_walk
from daecore.ignore_policy import WorkspaceIgnore, ignore_file_digest
from daecore.retrieval import applied_rules, sweep, workspace_resolution
from daecore.retrieval.file_turns.comparisons import Compared, LastComparisons
from daecore.retrieval.file_turns.index_turns import (
    EditWaiting,
    IndexTurns,
    TurnRefused,
    defer_when_held,
    serving_generation,
)
from daecore.retrieval.file_turns.outcomes import Walked, WalkResult
from daecore.retrieval.ledger_comparison import SettleWatch
from daecore.retrieval.workspace_rules import WorkspaceRules
from daecore.storage.index import connections, file_ledger

# How many times one listing is compared with a fresh snapshot when a turn changed a row the pass would change.
_COMPARISONS = 3


class _Stopped(Exception):
    """The walk cannot record its comparison. ``kind`` says why, and so who acts next."""

    def __init__(self, kind: Walked):
        super().__init__(kind)
        self.kind = kind


@dataclass(frozen=True)
class WalkOrder:
    """What a caller asks of a walk: what started it, a traversal of its own, whether the regular sweep is due, who
    hears its progress, and what it does while another holder has the index."""
    trigger: str
    survey_with: Callable | None = None
    scheduled: bool = True
    watch: SettleWatch | None = None
    take_lease: Callable = defer_when_held

    @property
    def full(self) -> bool:
        """Only an explicit sync reads every file again and releases a proven mass loss."""
        return self.trigger == 'sync'

    @property
    def skips_unchanged(self) -> bool:
        """Whether a workspace that owes nothing since its last comparison needs no listing."""
        return self.trigger == 'timer' and not self.scheduled

    @property
    def answered_by_another(self) -> bool:
        """Whether the walk this one waited for may have done its work."""
        return not self.full and self.survey_with is None


class _Snapshot:
    """One reader's unchanging view of a workspace's ledger, and whether anything was committed since."""

    def __init__(self, conn, scope: str):
        self.conn, self._scope = conn, scope
        self.take()

    def take(self) -> None:
        self._version = self._committed()
        self.conn.execute('BEGIN')
        self.workspace = file_ledger.read_workspace(self.conn, self._scope)

    @property
    def standing(self) -> bool:
        return self.conn.in_transaction

    def rows(self, keys) -> dict:
        return {key: file_ledger.read_file(self.conn, self._scope, key) for key in keys}

    def release(self) -> bool:
        """End this view. Returns whether anything was committed while it stood."""
        self.conn.rollback()
        return self.committed_since()

    def committed_since(self) -> bool:
        """Whether anything was committed since the view was taken or this was last asked."""
        before, self._version = self._version, self._committed()
        return self._version != before

    def _committed(self) -> int:
        return self.conn.execute('PRAGMA data_version').fetchone()[0]


class WorkspaceWalk:
    """One walk, in its ``turn`` at the workspace. It keeps no writer between its steps."""

    def __init__(self, turns: IndexTurns, comparisons: LastComparisons, config, order: WalkOrder, *, turn, clock):
        self._turns, self._comparisons = turns, comparisons
        self._config, self._order, self._turn, self._clock = config, order, turn, clock
        self._scope, self._root = config.workspace_id, Path(config.repo_root)
        self._watch = order.watch or SettleWatch()
        self._expected: dict = {}  # The rows the present comparison would change, as it saw them.

    def run(self) -> WalkResult:
        # Close the snapshot before the last writable descriptor so SQLite can checkpoint the WAL.
        # keep_index retains a descriptor, while each turn releases the lease and the writer.
        with self._turns.keep_index(), ExitStack() as held:
            unneeded = self._begin(held) or self._answered_while_waiting()
            if unneeded:
                return WalkResult(unneeded)
            self._list()
            try:
                result = self._compare_until_still()
            except (_Stopped, TurnRefused, EditWaiting) as stop:
                self._comparisons.forget(self._scope)
                return WalkResult(_why(stop))
            self._comparisons.remember(self._scope, self._basis)
            return result

    def _begin(self, held: ExitStack) -> Walked | None:
        """Read the rules and take a snapshot, or say why no walk is needed or possible."""
        config = self._config
        try:
            with self._turns.turn(config, foreground=False, take_lease=self._order.take_lease) as index:
                # Before the policy, so an edit made during this read is seen next time.
                settings = workspace_resolution.policy_inputs(config)
                self._policy = workspace_resolution.available_workspace_policy(config)
                if self._policy is None:
                    return Walked.DEFERRED
                self._basis = Compared.now(config, self._policy, settings, file_ledger.read_workspace(index.conn, self._scope))
                if self._order.skips_unchanged and self._comparisons.is_last(self._scope, self._basis):
                    self._comparisons.remember(self._scope, self._basis)
                    return Walked.CURRENT
                reader = held.enter_context(closing(connections.open_db_readonly(
                    config.index_path, allow_wal=True, metadata_only=True)))
                self._snapshot = _Snapshot(reader, self._scope)
                self._start = self._snapshot.workspace
        except TurnRefused as refused:
            return Walked(refused.reason)
        return None

    def _answered_while_waiting(self) -> Walked | None:
        """The walk this one waited for may have answered all it was asked to. The snapshot shows what the writer did,
        so the ignore files are read without holding it."""
        if not self._turn.waited or not self._order.answered_by_another:
            return None
        owed = (applied_rules.needs_policy_pass(self._snapshot.conn, self._scope, self._policy.policy_hash)
                or self._start.sweep_requested > self._start.sweep_covered
                or self._turn.has_unrecorded_requests())
        return None if owed else Walked.CURRENT

    def _list(self) -> None:
        policy, survey_with = self._policy, self._order.survey_with
        options = dict(found=self._watch.found, declarations=policy.sources, discovers=policy.discovery.enabled,
                       ignore_rules=WorkspaceIgnore(self._root, policy.ignore_patterns))
        if survey_with is not None:
            self._survey = survey_with(survey_walk.SurveyWalk(self._root, **options))
        else:
            self._survey = survey_walk.survey_workspace(self._root, **options)
        self._turn.listed = True
        self._listed_at = self._clock()

    def _compare_until_still(self) -> WalkResult:
        """A turn may change a row this walk would change while it lists, as when the watcher withdraws a file that a
        new ignore line names. Compare the same listing with a fresh snapshot rather than defer."""
        for _ in range(_COMPARISONS):
            try:
                return self._compare()
            except sweep.RowsMoved:
                self._snapshot.take()
        raise _Stopped(Walked.ROWS_CHANGED)

    def _compare(self) -> WalkResult:
        """Apply a policy that is not yet applied, then sweep unless that pass compared all this walk must."""
        conn, full, found = self._snapshot.conn, self._order.full, None
        rules = WorkspaceRules.under(self._scope, self._root, self._policy)
        options = dict(now=self._listed_at, release_held=full, publish=self._publishing,
                       checkpoint=self._turns.give_way, watch=self._watch)
        if applied_rules.needs_policy_pass(conn, self._scope, self._policy.policy_hash, survey=self._survey):
            applied = sweep.apply_policy(conn, rules, lambda: self._survey, **options)
            if not applied.applied:
                return WalkResult(self._ending(applied.sweep))
            found = applied.sweep
        if full or found is None:
            found = sweep.sweep_workspace(conn, rules, lambda: self._survey, fingerprint_all=full,
                                          requested_before=self._start.sweep_requested if self._start else 0, **options)
        self._watch.looked(found)
        self._turn.answered = found.complete
        return WalkResult(self._ending(found), examined=found.examined)

    def _ending(self, found) -> Walked:
        if found.discarded:
            return Walked(found.discarded)
        if found.held:
            return Walked.HELD
        if found.complete:
            return Walked.COMPLETE
        return Walked.ROOT_UNLISTED if '.' in self._survey.inaccessible else Walked.FOLDERS_UNLISTED

    @contextmanager
    def _publishing(self, compared, *, more: bool = False):
        """Give the comparison the writer once nothing it rests on has changed. With ``more`` it writes a part that
        ``compared`` leaves out, and asks again for the rest.

        Name observation commits on this same database during a shared walk, and edits to other workspaces can commit
        too. Only the rows this comparison would change are looked at again, as its own snapshot showed them."""
        if self._snapshot.standing:
            self._leave_snapshot(compared)
        ignore_files_changed = any(ignore_file_digest(Path(path), in_tree=in_tree) != digest
                                   for path, in_tree, digest in self._survey.ignore_files)
        with self._turns.turn(self._config, foreground=False, take_lease=self._order.take_lease) as index:
            self._check_basis(index, ignore_files_changed=ignore_files_changed)
            if more:
                yield index.conn
                return
            self._check_rows(index.conn)
            yield index.conn
            # A sync may make a second comparison after applying policy. Take its snapshot here, before
            # releasing the writer that applied the first.
            self._snapshot.take()

    def _leave_snapshot(self, compared) -> None:
        """Keep the rows the comparison would change as its snapshot shows them, and let the snapshot go."""
        self._expected = self._snapshot.rows(compared.affected_keys())
        if self._snapshot.release() and self._moved(self._snapshot.conn, self._expected):
            raise sweep.RowsMoved

    def _check_rows(self, conn) -> None:
        if self._expected and self._snapshot.committed_since() and self._moved(
                conn, self._expected, each=self._turns.give_way):
            raise sweep.RowsMoved

    def _check_basis(self, index, *, ignore_files_changed: bool) -> None:
        """Stop unless the index and the rules the workspace was listed under still serve."""
        if serving_generation(self._config) != self._basis.generation:
            raise _Stopped(Walked.NEW_INDEX)
        present = workspace_resolution.available_workspace_policy(self._config)
        if present is None:
            raise _Stopped(Walked.DEFERRED)
        if ignore_files_changed or present.policy_hash != self._policy.policy_hash:
            sweep.owe_sweep(index.conn, self._scope, 'policy changed during the survey', self._listed_at)
            raise _Stopped(Walked.RULES_CHANGED)

    def _moved(self, conn, expected: dict, *, each: Callable[[], None] = lambda: None) -> bool:
        for key, row in expected.items():
            each()
            if file_ledger.read_file(conn, self._scope, key) != row:
                return True
        return False


def _why(stop: Exception) -> Walked:
    if isinstance(stop, EditWaiting):
        return Walked.EDIT_WAITING
    return stop.kind if isinstance(stop, _Stopped) else Walked(stop.reason)
