"""The sweep: compare a workspace's survey with its ledger rows and mark the files that must be read again.

A sweep reads names and metadata, never a document, except to fingerprint a file whose row carries a recheck
mark or, for ``daecore sync``, every file. It marks a file due when it is new, when its size, modified time,
identity or locality differs from the stamp its verdict rests on, when its owner or reader changed, when a
failed attempt's wait has run out, or when it is proven gone or no longer eligible. A due file keeps its row and
passages until the ingestion step reads it. A file the survey could not examine keeps its row untouched.

``retrieval.ledger_comparison`` finds what changed and which withdrawals a guard holds. This module records it, under
one write transaction that gives way to another sweep. ``retrieval.due_files`` then reads the files it marked.
"""
from __future__ import annotations

import json
import os
from collections.abc import Callable, Mapping
from contextlib import nullcontext
from dataclasses import dataclass, replace
from datetime import datetime, timedelta
from itertools import batched
from pathlib import Path

from daecore.retrieval import file_ingest
from daecore.retrieval.build import ledger_rows
from daecore.retrieval.ledger_comparison import (
    UNWATCHED,
    Comparison,
    Predecessor,
    SettleWatch,
    SweepResult,
    compare,
    within,
)
from daecore.retrieval.survey_storage import runtime_survey_storage
from daecore.retrieval.workspace_rules import WorkspaceRules
from daecore.storage.index import file_ledger
from daecore.storage.index.file_ledger import LedgerFile, LedgerWorkspace

# Sweeps run at most this often, and never more often than a hundred times the last warm sweep's duration.
SWEEP_INTERVAL = timedelta(minutes=15)
# Why a comparison was not recorded: another sweep, policy pass or the workspace's removal wrote first, or the
# policy the workspace was applied with changed before it could write.
OVERTAKEN = 'overtaken'
RULES_CHANGED = 'rules-changed'


def next_sweep_after(last_duration: timedelta) -> timedelta:
    """The start-to-start interval: fifteen minutes, or a hundred times the sweep, if longer."""
    return max(SWEEP_INTERVAL, last_duration * 100)


def sweep_workspace(conn, rules: WorkspaceRules, survey_for: Callable[[], object], *, now: datetime,
                    fingerprint_all: bool = False, release_held: bool = False, predecessor: Predecessor | None = None,
                    publish=None, checkpoint=None, requested_before=None,
                    watch: SettleWatch = UNWATCHED) -> SweepResult:
    """Survey one workspace, compare the survey with its ledger and mark what is due, in one transaction.

    ``survey_for`` takes the survey under ``rules``; the requests for a sweep made before it is called are answered
    when the comparison is complete, and one made while it walks stays owed. ``fingerprint_all`` is
    ``daecore sync``: every local file with a fingerprint is hashed and compared. ``release_held`` lets sync apply a
    withdrawal a guard held, but never one resting on a root or declaration that could not be listed. A sweep that
    another sweep, a policy pass or the workspace's removal overtook while it walked marks nothing and reports itself
    incomplete. So does one whose survey ran under rules other than those the workspace's policy was applied with,
    another policy or an ignore file that changed: changing membership under new rules is the policy pass's work, so
    the sweep records that pass as owed and leaves its requests owed.
    """
    start = _started(conn, rules.workspace_id)
    if requested_before is not None:
        # A sync can reuse the same listing after a policy pass advanced the epoch.
        # Its second comparison still answers only requests preceding that listing.
        start = replace(start, covers=min(start.covers, requested_before))
    with runtime_survey_storage():
        survey = survey_for()
    compared = compare(conn, rules, survey, now=now, fingerprint_all=fingerprint_all, release_held=release_held,
                       predecessor=predecessor, watch=watch)
    found = compared.result
    # A full comparison can leave reads due. A new file has no stored fingerprint to compare.
    with (publish(compared) if publish else nullcontext(conn)) as writer:
        if writer is None:
            return SweepResult({}, {}, {}, False)
        discarded = _write(writer, rules, survey, compared, start, now, full_check=fingerprint_all and found.complete,
                           checkpoint=checkpoint)
        if discarded is not None:
            return SweepResult({}, {}, {}, False, discarded=discarded)
    return found


@dataclass(frozen=True)
class _Start:
    """What a sweep or a policy pass reads before it walks: the latest request for a sweep, which it may answer,
    and the membership epoch, which must not have moved when it writes."""

    covers: int
    epoch: int


def _started(conn, workspace_id: str) -> _Start:
    current = file_ledger.read_workspace(conn, workspace_id)
    return _Start(current.sweep_requested, current.membership_epoch) if current is not None else _Start(0, 0)


def _commit_unless_overtaken(conn, workspace_id: str, epoch: int,
                             write: Callable[[LedgerWorkspace | None], object]) -> bool:
    """Run ``write`` with the workspace's record in one transaction, unless another sweep or policy pass wrote, or
    the workspace was removed, since ``epoch`` was read. Returns whether it ran."""
    ran = []

    def guarded() -> None:
        current = file_ledger.read_workspace(conn, workspace_id)
        if (current.membership_epoch if current is not None else 0) == epoch:
            write(current)
            ran.append(True)

    commit(conn, guarded)
    return bool(ran)


def _unlisted_folders(record: LedgerWorkspace, survey, at: str, waiting: Mapping[str, LedgerFile | None]) -> str:
    """Carry a folder's first failure through a walk that could not see it behind another failure."""
    previous = record.listing
    since = {folder: previous.since.get(folder, at) for folder in survey.unlisted}
    inaccessible = set(survey.inaccessible)
    for folder in previous.since.keys() - since.keys():
        if within(folder, survey.inaccessible) or within(folder, survey.unexamined):
            since[folder] = previous.since[folder]
            if folder in previous.inaccessible:
                inaccessible.add(folder)
    # The subtree already protects its members. Only other unresolved names need individual records.
    unresolved = frozenset(key for key in waiting if not within(key, inaccessible))
    return file_ledger.ListingHistory(since, frozenset(inaccessible), unresolved,
                                      _waiting_paths(record, survey, waiting)).dump()


def _waiting_paths(record: LedgerWorkspace, survey, waiting: Mapping[str, LedgerFile | None]) -> dict[str, str]:
    """The path each waiting file was selected by, while its declaration's anchor no longer gives it."""
    was, now, known = record.anchors, survey.anchor_evidence(record.anchors), record.listing.selected_paths
    paths = {}
    for key, row in waiting.items():
        if row is None or row.selected_as is None:
            continue
        moved = now.get(row.source_name, (None,))[0] != was.get(row.source_name, (None,))[0]
        if (key in known or moved) and (path := record.selection_path(row)) is not None:
            paths[key] = path
    return paths


def _swept(conn, current: LedgerWorkspace | None, workspace_id: str, survey, found: SweepResult, start: _Start,
           now: datetime, *, full_check: bool) -> LedgerWorkspace:
    """The workspace's record after a sweep: what the walk could not list and since when, and what it pruned.

    A folder keeps the time it was first found unlisted until a walk lists it again. A sweep that compared the
    whole workspace, every fingerprint it needed included, answers the requests made before
    it began. The membership epoch advances.
    """
    at = ledger_rows.ledger_time(now)
    record = current or LedgerWorkspace(workspace_id, None, '[]', survey.complete)
    # A restart can list the workspace before it drains the initial reads. Keep
    # their cause until they run. Readers check the queue too, so the last turn
    # restores normal coverage immediately, even before the next comparison.
    reading = record.sweep_owed_reason == file_ledger.INITIAL_INDEXING and file_ledger.initial_indexing(
        conn, (workspace_id,))
    covered = max(record.sweep_covered, start.covers) if found.complete and not reading else record.sweep_covered
    return replace(
        record,
        walk_complete=survey.complete, walk_error=survey.error,
        declared_anchors=json.dumps(survey.anchor_evidence(json.loads(record.declared_anchors)),
                                    separators=(',', ':'), sort_keys=True),
        pruned_folders=(record.pruned_folders if '.' in survey.inaccessible else
                        json.dumps(list(survey.pruned), separators=(',', ':'))),
        unlisted_folders=_unlisted_folders(record, survey, at, found.membership_wait), last_sweep_at=at,
        last_full_check_at=at if full_check else record.last_full_check_at, sweep_covered=covered,
        membership_epoch=record.membership_epoch + 1,
        **({'sweep_owed_since': None, 'sweep_owed_reason': None} if covered == record.sweep_requested else {}),
    )


def owe_sweep(conn, workspace_id: str, reason: str, now: datetime) -> None:
    """Record durably that a workspace needs a sweep, for instance because events under it were lost.

    Each request advances the workspace's request number, and a sweep answers only those made before it began: a
    loss reported while it walks may have changed a folder it already passed, so it stays owed. While any request
    is owed, the cause and time that began the wait are kept.
    """
    commit(conn, lambda: record_sweep_owed(conn, workspace_id, reason, now))


def record_sweep_owed(conn, workspace_id: str, reason: str, now: datetime) -> None:
    """``owe_sweep`` inside the caller's transaction."""
    current = file_ledger.read_workspace(conn, workspace_id) or LedgerWorkspace(workspace_id, None, '[]', False)
    first = {} if current.sweep_covered < current.sweep_requested else {
        'sweep_owed_since': ledger_rows.ledger_time(now), 'sweep_owed_reason': reason}
    file_ledger.write_workspace(conn, replace(current, sweep_requested=current.sweep_requested + 1, **first))


def _write(conn, rules: WorkspaceRules, survey, compared: Comparison, start: _Start, now: datetime, *,
           full_check: bool, checkpoint=None) -> str | None:
    """Add the new rows, give rows their owner as the walk found it, record what each file is owed and clear
    settled recheck marks, touching no other field: a row the ingestion step wrote since the comparison keeps what
    it wrote. A survey taken under rules the workspace's policy was not applied with records only that the policy
    pass is owed. Returns None when the comparison was written, else why it was not: ``OVERTAKEN`` or
    ``RULES_CHANGED``."""
    at = ledger_rows.ledger_time(now)
    written = []

    def write(current: LedgerWorkspace | None) -> None:
        if _under_other_rules(current, survey, rules.policy_sha256):
            if current is None or current.policy_owed is None:
                file_ledger.write_workspace(conn, replace(
                    current or LedgerWorkspace(rules.workspace_id, None, '[]', survey.complete), policy_owed=rules.policy_sha256))
            return
        _record(conn, rules.workspace_id, compared, at, compared.marks, checkpoint)
        for batch in _batches(compared.settled, checkpoint):
            for key, fingerprint in batch:
                file_ledger.settle_recheck(conn, rules.workspace_id, key, fingerprint)
        file_ledger.write_workspace(conn, _swept(conn, current, rules.workspace_id, survey, compared.result, start, now,
                                                 full_check=full_check))
        written.append(True)

    if not _commit_unless_overtaken(conn, rules.workspace_id, start.epoch, write):
        return OVERTAKEN
    return None if written else RULES_CHANGED


def _under_other_rules(current: LedgerWorkspace | None, survey, policy_sha256: str) -> bool:
    """Whether a survey ran under rules other than those the workspace's policy was applied with: another policy,
    one still owed, or an ignore file that is new, changed or gone."""
    return (current is None or current.policy_owed is not None or current.policy_sha256 != policy_sha256
            or ('.' not in survey.inaccessible and current.ignore_files != ledger_rows.ignore_files_json(survey.ignore_files)))


def _batches(items, checkpoint):
    """Give a queued edit the writer before the next window. An interrupted publication rolls back."""
    for window in batched(items, 128):
        if checkpoint is not None:
            checkpoint()
        yield window


def _record(conn, workspace_id: str, compared: Comparison, at: str, marks: Mapping[str, str | None],
            checkpoint) -> None:
    """Write the changes in bounded batches within the membership transaction."""
    for batch in _batches(compared.new, checkpoint):
        file_ledger.add_files(conn, batch)
    for batch in _batches(compared.owned.items(), checkpoint):
        file_ledger.move_files(conn, workspace_id, dict(batch))
    for batch in _batches(marks.items(), checkpoint):
        file_ledger.mark(conn, workspace_id, dict(batch), at)
    for batch in _batches(compared.woken, checkpoint):
        file_ledger.wake(conn, workspace_id, batch, at)


def commit(conn, write: Callable[[], object]) -> None:
    """Run ``write`` in one transaction that holds the index's write lock from its first read."""
    conn.execute('BEGIN IMMEDIATE')
    try:
        write()
        conn.commit()
    except BaseException:
        conn.rollback()
        raise


@dataclass(frozen=True)
class PolicyResult:
    """Whether a new policy was applied, the files left due for the ingestion step, and those withdrawn."""

    applied: bool
    sweep: SweepResult
    withdrawn: tuple[str, ...]


def matches_survey(conn, rules: WorkspaceRules, survey, now: datetime) -> bool:
    """Read-only setup proof: every local fingerprint agrees and no recorded or unproven work remains."""
    if needs_policy_pass(conn, rules.workspace_id, rules.policy_sha256, survey=survey):
        return False
    found = compare(conn, rules, survey, now=now, fingerprint_all=True).result
    if not found.complete or found.due or found.held or found.unexamined:
        return False
    return conn.execute('SELECT 1 FROM ledger_files WHERE workspace_id = ? AND pending IS NOT NULL LIMIT 1',
                        (rules.workspace_id,)).fetchone() is None


def needs_policy_pass(conn, workspace_id: str, policy_sha256: str, *, survey=None) -> bool:
    """Whether the workspace's recorded policy, or an ignore file its last walk read, differs from now."""
    from daecore.ignore_policy import ignore_file_digest

    current = file_ledger.read_workspace(conn, workspace_id)
    if survey is not None:
        return _under_other_rules(current, survey, policy_sha256)
    if current is None or current.policy_sha256 != policy_sha256 or current.policy_owed is not None:
        return True
    return any(ignore_file_digest(Path(path), in_tree=in_tree) != digest
               for path, in_tree, digest in json.loads(current.ignore_files))


def walked_under(conn, workspace_id: str, policy_sha256: str, ignore_files) -> bool:
    """Whether the workspace's last walk was made under this policy and read these ignore files as given, and it
    owes neither a policy pass nor any loss. A guard can hold the removal of files a new rule excludes while the
    walk records that rule, so only a workspace that owes no loss holds nothing its rules exclude.
    ``ignore_files`` holds the path, in-tree flag and digest of each file a set of rules consulted; a file the
    walk did not record was absent to it."""
    current = file_ledger.read_workspace(conn, workspace_id)
    if current is None or current.policy_owed is not None or current.policy_sha256 != policy_sha256:
        return False
    recorded = {os.path.normcase(path): digest for path, _in_tree, digest in json.loads(current.ignore_files)}
    if any(recorded.get(os.path.normcase(path)) != digest for path, _in_tree, digest in ignore_files):
        return False
    losses = sorted(file_ledger.LOSS_PENDING)
    return conn.execute(
        f"SELECT 1 FROM ledger_files WHERE workspace_id = ? AND pending IN ({', '.join('?' * len(losses))}) LIMIT 1",
        (workspace_id, *losses),
    ).fetchone() is None


def index_walked_under(config, ignore_files) -> bool:
    """Whether the served index's last walk of ``config``'s workspace was made under its current policy and these
    ignore files. Reads only that workspace's record; a workspace or index that cannot answer has not."""
    from contextlib import closing

    from daecore.retrieval import workspace_resolution
    from daecore.storage.index import connections, generations

    policy = workspace_resolution.available_workspace_policy(config)
    if policy is None or not generations.index_exists(config.index_path):
        return False
    with closing(connections.open_db_readonly(config.index_path, allow_wal=True, metadata_only=True)) as conn:
        return walked_under(conn, config.workspace_id, policy.policy_hash, ignore_files)


def apply_policy(conn, rules: WorkspaceRules, survey_for: Callable[[], object], *, now: datetime,
                 release_held: bool = False, predecessor: Predecessor | None = None, publish=None, checkpoint=None,
                 watch: SettleWatch = UNWATCHED) -> PolicyResult:
    """Apply a changed policy, ignore file, declaration or parser option: the first of two steps.

    ``survey_for`` takes the survey under the new policy. One transaction records that policy with its
    membership: it withdraws each row no longer eligible, gives a row whose owner changed to its new owner, and
    adds a row for each newly eligible file. A moved or new file is marked due and keeps its last good passages
    until the ingestion step reads it, the second step. Each unlisted folder keeps its files and each guarded
    withdrawal stays held. Only a root the walk could not list leaves the entire policy unapplied. A complete pass
    answers the requests for a sweep made before it began, as a sweep does; one that another sweep, policy pass or the
    workspace's removal overtook while it walked changes nothing and does not apply. ``release_held`` is an
    approval's leave to withdraw what a guard would hold, never what rests on a folder that could not be listed.
    """
    start = _started(conn, rules.workspace_id)
    with runtime_survey_storage():
        survey = survey_for()
    compared = compare(conn, rules, survey, now=now, release_held=release_held, predecessor=predecessor, watch=watch)
    with (publish(compared) if publish else nullcontext(conn)) as writer:
        if writer is None:
            return PolicyResult(False, SweepResult({}, {}, {}, False), ())
        # A root that is missing or could not be listed is recorded as '.'.
        if '.' in survey.inaccessible:
            return _owe_policy(writer, rules, survey, compared.result, start, now)
        return _apply_compared(writer, rules, survey, compared, start, now, checkpoint)


def _owe_policy(conn, rules: WorkspaceRules, survey, found: SweepResult, start: _Start, now: datetime) -> PolicyResult:
    """Record only that the root could not be listed, so the whole policy stays owed."""
    def owe(current: LedgerWorkspace | None) -> None:
        record = current or LedgerWorkspace(rules.workspace_id, None, '[]', survey.complete)
        at = ledger_rows.ledger_time(now)
        owed = rules.policy_sha256 if record.policy_sha256 != rules.policy_sha256 or record.policy_owed else None
        file_ledger.write_workspace(conn, replace(
            record, policy_owed=owed, walk_complete=survey.complete, walk_error=survey.error,
            unlisted_folders=_unlisted_folders(record, survey, at, found.membership_wait), last_sweep_at=at,
            membership_epoch=record.membership_epoch + 1))

    _commit_unless_overtaken(conn, rules.workspace_id, start.epoch, owe)
    return PolicyResult(False, found, ())


def _apply_compared(conn, rules: WorkspaceRules, survey, compared: Comparison, start: _Start, now: datetime,
                    checkpoint) -> PolicyResult:
    """Withdraw what left, record the rest of the comparison and the policy in one transaction."""
    found, workspace_id = compared.result, rules.workspace_id
    leaving = {key for key, reason in found.due.items() if reason in {'gone', 'ineligible'}}
    due = {key: reason for key, reason in found.due.items() if key not in leaving}
    marks = {key: pending for key, pending in compared.marks.items() if key not in leaving}
    withdrawn = tuple(sorted(leaving))
    at = ledger_rows.ledger_time(now)

    def write(current: LedgerWorkspace | None) -> None:
        for key in withdrawn:
            if checkpoint is not None:
                checkpoint()
            file_ingest.withdraw_file(conn, workspace_id, key)
        _record(conn, workspace_id, compared, at, marks, checkpoint)
        file_ledger.write_workspace(conn, replace(
            _swept(conn, current, workspace_id, survey, found, start, now, full_check=False),
            policy_sha256=rules.policy_sha256,
            ignore_files=ledger_rows.ignore_files_json(survey.ignore_files), policy_owed=None))

    if not _commit_unless_overtaken(conn, workspace_id, start.epoch, write):
        return PolicyResult(False, SweepResult({}, {}, {}, False, discarded=OVERTAKEN), ())
    return PolicyResult(True, replace(found, due=due), withdrawn)


__all__ = ['OVERTAKEN', 'RULES_CHANGED', 'SWEEP_INTERVAL', 'PolicyResult', 'apply_policy', 'commit', 'index_walked_under',
           'matches_survey', 'needs_policy_pass', 'next_sweep_after', 'owe_sweep', 'record_sweep_owed', 'sweep_workspace',
           'walked_under']
