"""Bring one workspace's rows in a candidate under its policy and up to its files.

A build ends in one of three ways. An ordinary build settles its candidate against the workspace a bounded
number of times and leaves what is still due as a sweep owed in the candidate. A setup or ``add`` build reads
exactly its approved files and owes a sweep for the rest. A restore publishes the candidate whose evidence its
proof sealed and owes a sweep for what changed after the seal. A transfer builds no document candidate and
changes no row.
"""
from __future__ import annotations

from collections.abc import Callable, Collection
from dataclasses import dataclass, replace
from datetime import datetime
from functools import partial
from pathlib import Path

from daecore import file_probe
from daecore.document_extraction.binding import reading_paused
from daecore.retrieval import applied_rules, due_files, file_ingest, sweep
from daecore.retrieval.build import ledger_rows
from daecore.retrieval.build.workspaces import CandidateWorkspace
from daecore.retrieval.due_files import Reading
from daecore.retrieval.ledger_comparison import (
    UNWATCHED,
    Predecessor,
    SettleWatch,
    SweepResult,
)
from daecore.retrieval.workspace_rules import WorkspaceRules
from daecore.storage.index import file_ledger

# How many times an ordinary build reads again what changed while it ran, before it leaves the rest owed.
SETTLE_ROUNDS = 3
# Favor a short overview so one large file need not delay the first useful result.
_FIRST_SEARCH_BYTES = 64 * 1024
# Why a workspace built from an approval owes a sweep.
NOT_LISTED = 'files the approval did not list'


def _available(workspace: CandidateWorkspace) -> bool:
    if workspace.config is None:
        return False
    try:
        return file_probe.path_is_dir(workspace.root)
    except OSError:
        return False


@dataclass(frozen=True)
class Look:
    """How a build left one workspace: the last comparison it wrote and the survey it compared, what the rows are
    checked against before the seal. Both are None when none was written. ``policy_owed`` says a look or a file's turn
    met rules the workspace's policy was not applied with, so it owes its policy pass and no later comparison was
    written."""

    survey: object | None
    result: SweepResult | None
    policy_owed: bool


def policy_pass(conn, workspace: CandidateWorkspace, *, now: datetime, release_held: bool, predecessor,
                found=None):
    """Bring one workspace's rows under its policy, reading no file, and say whether its files can be brought up
    to date (``ready``) or why its rows are carried as the candidate holds them: ``unavailable`` or
    ``root unlisted``. ``found`` receives each eligible file the look finds."""
    if not _available(workspace):
        return 'unavailable', None, False
    # Compare this root's current listing. Checking only the old absolute ignore paths misses a moved root.
    first = workspace.survey(found=found)
    if '.' in first.inaccessible or applied_rules.needs_policy_pass(
            conn, workspace.workspace_id, workspace.policy.policy_hash, survey=first):
        passed = sweep.apply_policy(conn, workspace.rules, lambda: first, now=now, release_held=release_held,
                                    predecessor=predecessor)
        if not passed.applied:
            # No concurrent writer operates on this private candidate.
            return 'root unlisted', first, False
        return 'ready', first, True
    return 'ready', first, False


def settle_candidate(conn, rules: WorkspaceRules, reading: Reading, *, survey_for: Callable[[], object],
                     ignore_rules_for: Callable[[], object], release_held: bool = False,
                     predecessor: Predecessor | None = None) -> Look:
    """End an ordinary build: look at the workspace again and bring the candidate up to it, a bounded number of
    times.

    Each round compares the candidate's rows with a fresh survey, then reads or withdraws what differs and what
    was already waiting, such as an edit only a full check could see. A file that keeps changing never holds the
    build: what is still due after the last round is left to a sweep the candidate records as owed, so it
    survives the generation switch, an interrupted publication and a publisher that exits before any worker runs.
    A failed read keeps its own retry time and needs no mark. Each round reads the ignore files again
    (``ignore_rules_for``), so a look or a file's turn that meets rules other than those the workspace's policy was
    applied with stops the workspace there, owing its policy pass: no further file is read and no further
    comparison is taken.
    """
    looks = _Looks(conn, rules, reading, survey_for, partial(sweep.sweep_workspace, release_held=release_held,
                                                             predecessor=predecessor))
    result = looks.take()
    at = ledger_rows.ledger_time(reading.now)
    with file_ingest.FileRun(rules.workspace_id) as run:
        for turn in range(SETTLE_ROUNDS):
            if not looks.leave_work(result, at):
                break
            if turn:
                run.next_pass()
            completed = due_files.drain(conn, rules, ignore_rules_for(), reading, run=run)
            if not completed and reading_paused():
                break  # Remaining native reads stay queued until the installation recovers.
            if looks.owe_policy():
                break
            result = looks.take()
    return looks.ended(result)


class _Looks:
    """The looks an ordinary build takes at one workspace while it settles. ``written`` is the last one whose comparison
    the candidate holds."""

    def __init__(self, conn, rules: WorkspaceRules, reading: Reading, survey_for: Callable[[], object],
                 compare: Callable[..., SweepResult]):
        self._conn, self._rules, self._reading = conn, rules, reading
        self._survey_for, self._compare = survey_for, compare
        self.written = Look(None, None, policy_owed=False)

    def owe_policy(self) -> bool:
        return file_ledger.read_workspace(self._conn, self._rules.workspace_id).policy_owed is not None

    def leave_work(self, result: SweepResult, at: str) -> bool:
        """Whether files can be read now: what the last look found due, or what was already waiting."""
        if self.owe_policy():
            return False
        return bool(result.due) or any(file_ledger.due_files(self._conn, self._rules.workspace_id, at))

    def ended(self, result: SweepResult) -> Look:
        """How the build leaves the workspace after its last look: what is still due becomes an owed sweep."""
        if self.owe_policy():
            return replace(self.written, policy_owed=True)
        if result.due:
            sweep.owe_sweep(self._conn, self._rules.workspace_id, 'files still due at publication', self._reading.now)
        return self.written

    def take(self) -> SweepResult:
        """Survey the workspace and compare the candidate with it."""
        reading, taken = self._reading, []
        reading.checkpoint()

        def surveyed():
            taken.append(self._survey_for())
            return taken[0]

        result = self._compare(self._conn, self._rules, surveyed, now=reading.now, watch=reading.watch)
        reading.watch.looked(result)
        # A look under rules the policy was not applied with writes nothing: the rows stay as the last one left them.
        if not self.owe_policy():
            self.written = Look(taken[0], result, policy_owed=False)
        return result


def first_file(survey) -> str | None:
    """Pick one local file to start with. A single-file workspace already publishes as soon as it is ready."""
    files = survey.files
    if len(files) < 2:
        return None

    def priority(key):
        path = Path(key)
        seen = files[key]
        return (seen.size > _FIRST_SEARCH_BYTES, path.stem.casefold() != 'readme',
                path.suffix.lower() not in {'.md', '.rst', '.txt', '.adoc', '.org'}, len(path.parts), seen.size, key)

    local = (key for key, seen in files.items() if seen.locality == 'local' and seen.size)
    return min(local, key=priority, default=None)


def settle_approved(conn, rules: WorkspaceRules, ignore_rules, reading: Reading, survey, roster: Collection[str], *,
                    predecessor: Predecessor | None = None, initial_add: bool = False) -> SweepResult | None:
    """End a setup or ``add`` build: bring the candidate to exactly the approved files, under the approved rules.

    ``survey`` is a fresh look at the workspace under the rules the approval was made with, and ``roster`` the files
    the approval listed. The policy pass takes the workspace's membership from the look restricted to the roster,
    with the approval's leave to withdraw: a file that appeared after the approval, or one the candidate holds that
    the approval did not list, is left out, and an approved file proven gone is withdrawn. An approval binds which
    files, not their bytes, so every approved file is then compared by its content and read when it differs. The
    candidate owes a sweep, so a file the approval did not list arrives once it is published. What lies in a folder
    that cannot be listed stays as the candidate holds it. Returns the last comparison, or None when the policy pass
    could not apply.
    """
    workspace_id, now = rules.workspace_id, reading.now
    reading.checkpoint()
    approved = survey.restricted_to(roster)
    resuming = initial_add and file_ledger.initial_indexing(conn, (workspace_id,))
    result = enroll_approved(conn, rules, approved, now=now, predecessor=predecessor, watch=reading.watch,
                             checkpoint=reading.checkpoint)
    if result is None:
        return None
    if resuming and _owes_only_first_reads(conn, workspace_id):
        # The rechecked membership already carries its original sweep request.
        # Publish the copy before giving another new file its turn.
        return result
    first = first_file(approved) if initial_add and not resuming else None
    due_files.drain(conn, rules, ignore_rules, reading, first_file=first)
    waiting = first is not None and _publishes_before_the_rest(conn, workspace_id, now)
    sweep.owe_sweep(conn, workspace_id, file_ledger.INITIAL_INDEXING if waiting else NOT_LISTED, now)
    return result


def enroll_approved(conn, rules: WorkspaceRules, approved, *, now: datetime, predecessor: Predecessor | None = None,
                    watch: SettleWatch = UNWATCHED, checkpoint: Callable[[], None] = lambda: None) -> SweepResult | None:
    """Give the workspace exactly the approved files, marking each one that must be read. Returns the comparison, or
    None when the policy pass could not apply."""
    passed = sweep.apply_policy(conn, rules, lambda: approved, now=now, release_held=True, predecessor=predecessor)
    if not passed.applied:
        return None
    checkpoint()
    result = sweep.sweep_workspace(conn, rules, lambda: approved, now=now, fingerprint_all=True,
                                   predecessor=predecessor, watch=watch)
    watch.looked(result)
    return result


def _owes_only_first_reads(conn, workspace_id: str) -> bool:
    """Whether an interrupted first indexing can go on one file at a time in the copy."""
    return due_files.has_passages(conn, workspace_id) and file_ledger.initial_indexing(
        conn, (workspace_id,), only_initial_reads=True)


def _publishes_before_the_rest(conn, workspace_id: str, now: datetime) -> bool:
    """Whether the first files of an added workspace can be searched while others still wait for their first read."""
    return due_files.has_passages(conn, workspace_id) and file_ledger.first_queued_read(
        conn, workspace_id, ledger_rows.ledger_time(now)) is not None


__all__ = ['NOT_LISTED', 'SETTLE_ROUNDS', 'Look', 'enroll_approved', 'first_file', 'policy_pass', 'settle_approved',
           'settle_candidate']
