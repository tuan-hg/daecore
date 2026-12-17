"""The sweep: compare a workspace's survey with its ledger rows and mark the files that must be read again.

A sweep reads names and metadata, never a document, except to fingerprint a file whose row carries a recheck
mark or, for ``daecore sync``, every file. It marks a file due when it is new, when its size, modified time,
identity or locality differs from the stamp its verdict rests on, when its owner or reader changed, when a
failed attempt's wait has run out, or when it is proven gone or no longer eligible. A due file keeps its row and
passages until the ingestion step reads it. A file the survey could not examine keeps its row untouched.

Withdrawals are guarded against data loss: nothing is withdrawn on the strength of a root that is missing or
cannot be listed; a root or declaration that held more than ten files and lost them all at once, and a
declaration that held passages and now matches nothing, are held and reported until ``daecore sync`` applies
them.

A build ends in one of three ways. An ordinary build settles its candidate against the workspace a bounded
number of times and leaves what is still due as a sweep owed in the candidate. A setup or ``add`` build reads
exactly its approved files and owes a sweep for the rest. A restore publishes the candidate whose evidence its
proof sealed and owes a sweep for what changed after the seal. A transfer builds no document candidate and
changes no row.
"""
from __future__ import annotations

import json
import os
import stat
from collections import Counter
from collections.abc import Callable, Collection, Mapping
from contextlib import nullcontext
from dataclasses import dataclass, field, replace
from datetime import datetime, timedelta
from functools import lru_cache
from itertools import batched
from pathlib import Path

from daecore import eligibility, file_probe
from daecore.config import SourceConfig
from daecore.document_extraction.level import reading_paused
from daecore.filesystem_walk import logical_relative_path, renamed_by_case
from daecore.retrieval import file_ingest
from daecore.retrieval.build import ledger_rows
from daecore.retrieval.build.vectors import BuildCancelled
from daecore.retrieval.survey_storage import runtime_survey_storage
from daecore.source_capture import SourceTooLarge, capture_source
from daecore.storage.index import file_ledger
from daecore.storage.index.file_ledger import LedgerFile, LedgerWorkspace, RecordedMembership

Predecessor = Callable[[eligibility.Survey], RecordedMembership | None]

# A root or declaration that held more than this many files and lost all of them at once is held for sync.
MASS_LOSS_FILES = 10
# How many of a gone file's siblings owed nothing its turn looks at for one still there, before it asks for a look.
_WITNESSES = 8
# Sweeps run at most this often, and never more often than a hundred times the last warm sweep's duration.
SWEEP_INTERVAL = timedelta(minutes=15)
# How many times an ordinary build reads again what changed while it ran, before it leaves the rest owed.
SETTLE_ROUNDS = 3
# Why a comparison was not recorded: another sweep, policy pass or the workspace's removal wrote first, or the
# policy the workspace was applied with changed before it could write.
OVERTAKEN = 'overtaken'
RULES_CHANGED = 'rules-changed'
# Favor a short overview so one large file need not delay the first useful result.
_FIRST_SEARCH_BYTES = 64 * 1024


@dataclass(frozen=True)
class SweepResult:
    """What a sweep found: the files due and why, the withdrawals held, and what it could not see."""

    due: dict[str, str]
    held: dict[str, str]
    unexamined: dict[str, str]
    complete: bool
    # Rows (or absent rows) the comparison could not authorize changing.
    membership_wait: dict[str, LedgerFile | None] = field(default_factory=dict)
    examined: int = 0
    # Why the comparison was thrown away rather than recorded, ``OVERTAKEN`` or ``RULES_CHANGED``; None otherwise.
    discarded: str | None = None


class SettleWatch:
    """What a build shows while one workspace settles. Each hook does nothing here; a build's display
    overrides them, and none may fail the work."""

    def found(self, path: str) -> None:
        """A look found an eligible file at ``path``."""

    def compare(self, done: int, total: int, key: str) -> None:
        """The comparison reached ``key``, the ``done``-th of the survey's ``total`` files."""

    def looked(self, result: SweepResult) -> None:
        """A comparison finished; ``result.due`` says why each file is due."""

    def reads(self, total: int) -> None:
        """A drain begins with ``total`` files due."""

    def turn(self, key: str) -> None:
        """A file's turn begins."""

    def turned(self, key: str, outcome: str | None) -> None:
        """A file's turn ended with ``outcome``: an ingest action, ``withdrawn``, or None for no turn."""


_UNWATCHED = SettleWatch()


def next_sweep_after(last_duration: timedelta) -> timedelta:
    """The start-to-start interval: fifteen minutes, or a hundred times the sweep, if longer."""
    return max(SWEEP_INTERVAL, last_duration * 100)


def workspace_sources(policy) -> dict[str | None, SourceConfig]:
    """The source each lane reads a workspace's files under: each declaration by its name, discovery under None."""
    sources = {source.name: source for source in policy.sources}
    if policy.discovery.enabled:
        sources[None] = SourceConfig('discovered', '.', origin='discovered', origin_subtype='convention')
    return sources


def sweep_workspace(conn, workspace_id: str, root: Path, survey_for: Callable[[], object], *, sources: Mapping,
                    policy_sha256: str, now: datetime, fingerprint_all: bool = False,
                    release_held: bool = False, predecessor: Predecessor | None = None,
                    publish=None, checkpoint=None, requested_before=None,
                    watch: SettleWatch = _UNWATCHED) -> SweepResult:
    """Survey one workspace, compare the survey with its ledger and mark what is due, in one transaction.

    ``survey_for`` takes the survey under the policy ``policy_sha256``; the requests for a sweep made before it is
    called are answered when the comparison is complete, and one made while it walks stays owed. ``sources`` maps
    each declaration's name, and None for discovery, to the source that reads its files. ``fingerprint_all`` is
    ``daecore sync``: every local file with a fingerprint is hashed and compared. ``release_held`` lets sync apply a
    withdrawal a guard held, but never one resting on a root or declaration that could not be listed. A sweep that
    another sweep, a policy pass or the workspace's removal overtook while it walked marks nothing and reports itself
    incomplete. So does one whose survey ran under rules other than those the workspace's policy was applied with,
    another policy or an ignore file that changed: changing membership under new rules is the policy pass's work, so
    the sweep records that pass as owed and leaves its requests owed.
    """
    start = _started(conn, workspace_id)
    if requested_before is not None:
        # A sync can reuse the same listing after a policy pass advanced the epoch.
        # Its second comparison still answers only requests preceding that listing.
        start = replace(start, covers=min(start.covers, requested_before))
    with runtime_survey_storage():
        survey = survey_for()
    compared = _compare(conn, workspace_id, root, survey, sources=sources, now=now,
                        fingerprint_all=fingerprint_all, release_held=release_held, predecessor=predecessor,
                        watch=watch)
    found = compared.result
    # A full comparison can leave reads due. A new file has no stored fingerprint to compare.
    with (publish(compared) if publish else nullcontext(conn)) as writer:
        if writer is None:
            return SweepResult({}, {}, {}, False)
        discarded = _write(writer, workspace_id, survey, now, compared, policy_sha256=policy_sha256,
                           full_check=fingerprint_all and found.complete, complete=found.complete, start=start,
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

    _commit(conn, guarded)
    return bool(ran)



@dataclass(frozen=True)
class _Comparison:
    """What a survey shows against the ledger, and the writes that record it.

    ``marks`` is what each file is owed now, None for nothing; ``woken`` the failed reads whose files changed, due
    at once; ``owned`` the rows whose owner, or the path their owner's walk reached them by, changed.
    """

    result: SweepResult
    new: list[LedgerFile]
    marks: dict[str, str | None]
    woken: list[str]
    settled: list[tuple[str, str | None]]
    owned: dict[str, tuple[str, str | None, str | None, str]]

    def affected_keys(self):
        """Rows whose newer evidence must win over this comparison at publication."""
        return (self.result.due.keys() | self.result.held.keys() | self.result.membership_wait.keys()
                | self.marks.keys() | self.owned.keys() | set(self.woken) | {key for key, _ in self.settled})


def _paired(entries, rows):
    """Join two binary path orders; directory encounter order is insufficient (a-c precedes a/b)."""
    seen = iter(entries)
    entry = next(seen, None)
    for row in rows:
        key = row.source_path
        while entry and entry[0] < key:
            yield *entry, None
            entry = next(seen, None)
        if entry and entry[0] == key:
            yield *entry, row
            entry = next(seen, None)
        else:
            yield key, (), (), row
    while entry:
        yield *entry, None
        entry = next(seen, None)


def _compare(conn, workspace_id: str, root: Path, survey, *, sources: Mapping, now: datetime,
             fingerprint_all: bool = False, release_held: bool = False, predecessor: Predecessor | None = None,
             watch: SettleWatch = _UNWATCHED) -> _Comparison:
    """Compare a survey with the ledger.

    A later look decides what a file is owed: a loss an earlier sweep proved is held when a guard now holds it,
    waits for a complete look when this one cannot prove it again, and is dropped when the file is seen eligible.
    """
    root = Path(root)
    due: dict[str, str] = {}
    unexamined = dict(survey.unexamined)
    new: list[LedgerFile] = []
    marks: dict[str, str | None] = {}
    woken: list[str] = []
    settled: list[tuple[str, str | None]] = []
    owned: dict[str, tuple[str, str | None, str | None, str]] = {}
    membership_wait: dict[str, LedgerFile | None] = {}
    record = file_ledger.read_workspace(conn, workspace_id)
    prior = predecessor(survey) if predecessor else None
    held_files = Counter()
    examined = 0
    leaving: dict[str, LedgerFile] = {}
    gone: dict[str, str] = {}
    seen_files, survey_files = 0, len(survey.observations)

    @lru_cache(maxsize=128)
    def built_under(name, suffix, operator_included):
        return ledger_rows.built_under(sources[name], 'file' + suffix, operator_included=operator_included)

    for key, facts, names, row in _paired(survey.entries(), file_ledger.iter_files(conn, workspace_id)):
        if not facts and row is None:
            continue
        if facts:
            seen_files += 1
            watch.compare(seen_files, survey_files, key)
        if row is not None:
            held_files[''] += 1
            if row.lane == 'declared':
                held_files[row.source_name] += 1
        previous = prior if prior and key in prior.rows else None
        if previous is None and not survey.complete and row is not None:
            previous = RecordedMembership({key: row}, record)
        decision = survey.choose(key, facts, names, previous)
        if decision.undecided:
            if previous is not None and facts and survey.choose(key, facts, names).file is not None:
                examined += 1
            unexamined[key] = decision.undecided
            membership_wait[key] = file_ledger.file_record(row) if row is not None else None
            continue
        seen = decision.file
        if seen is None:
            if row is not None:
                proven, loss = _loss(root, key, decision)
                if proven:
                    leaving[key], gone[key] = row, loss
                else:
                    unexamined[key] = loss
                    membership_wait[key] = file_ledger.file_record(row)
            continue
        examined += 1
        unexamined.pop(key, None)  # A later failed claim does not invalidate the established owner's observation.
        selectors = json.dumps(names, separators=(',', ':')) if names else '[]'
        selection = (seen.lane, seen.source_name, seen.spelling, selectors)
        if row is not None and (row.lane, row.source_name, row.selected_as, row.selectors) != selection:
            owned[key] = selection
        if row is None:
            reason = 'new'
        else:
            included = seen.source_name is None and survey.ignore_rules is not None and survey.ignore_rules.operator_includes(key)
            built = built_under(seen.source_name, eligibility.discovery_suffix(key), included)
            reason = _changed(row, seen, built, now)
        if reason is None and row is not None and (row.recheck or fingerprint_all):
            reason = _fingerprinted(root, key, file_ledger.file_record(row), seen)
            if reason == 'unreadable':
                unexamined[key] = 'could not be fingerprinted'
                reason = None
            elif reason is None and row.recheck:
                settled.append((key, row.verdict_fingerprint))
        if reason is not None:
            due[key] = reason
            if row is None:
                new.append(replace(_new_row(workspace_id, key, seen, now), selectors=selectors))
            else:
                if row.pending != 'read' or not file_ingest.decoder_wait(sources[seen.source_name], key):
                    marks[key] = 'read'
                if reason != 'retry' and row.next_attempt_at is not None and _time(row.next_attempt_at) > now:
                    woken.append(key)  # It changed since its failed read, so it need not wait for the retry.
        elif row is not None and row.pending in file_ledger.LOSS_PENDING:
            # Seen eligible: no loss is owed, though a failed read still waits for its retry.
            marks[key] = 'read' if row.attempt_cause is not None else None
        if key in unexamined and row is not None and row.pending == 'withdraw':
            marks[key] = 'confirm'

    anchors = record.anchors if record else {}
    held = _guarded(conn, workspace_id, held_files, leaving, survey, release_held, anchors=anchors)
    for key, reason in gone.items():
        if key in held:
            marks[key] = 'held'
        else:
            due[key] = reason
            marks[key] = 'withdraw'
        if key in unexamined and leaving[key].pending == 'withdraw':
            marks[key] = 'confirm'
    result = SweepResult(due, held, unexamined, survey.complete and not unexamined, membership_wait, examined)
    return _Comparison(result, new, marks, woken, settled, owned)


def _changed(row: LedgerFile, seen, built, now: datetime) -> str | None:
    """Why a file the survey saw must be read again, from metadata alone; None when its row still holds."""
    if (row.lane, row.source_name) != (seen.lane, seen.source_name):
        return 'owner'
    stamp = (seen.size, seen.mtime_ns, seen.identity)
    if row.attempt_cause is not None:
        # A failed read waits out its delay unless the file or its reader changed since that attempt.
        if stamp != (row.observed_size, row.observed_mtime_ns, row.observed_identity):
            return 'changed'
        if row.attempt_reader != built['stored_reader']:
            return 'reader'
        return 'retry' if row.next_attempt_at is None or _time(row.next_attempt_at) <= now else None
    if row.verdict is None:
        # Not read yet: due until the ingestion step reads it, so a sweep after a restart finds it again.
        return 'new'
    if stamp != (row.verdict_size, row.verdict_mtime_ns, row.verdict_identity):
        return 'changed'
    if seen.locality != row.observed_locality and 'nonlocal' in {seen.locality, row.observed_locality}:
        return 'local' if seen.locality == 'local' else 'changed'
    if row.verdict == 'indexed':
        if any(getattr(row, name) != value for name, value in built.items()):
            return 'reader'
    elif row.verdict_reader != built['stored_reader']:
        return 'reader'
    return None


def _fingerprinted(root: Path, key: str, row: LedgerFile, seen) -> str | None:
    """Fingerprint a file whose stamp held: ``changed`` when its bytes differ, ``unreadable`` when they could not
    be read, and None when they are the same or cannot be fingerprinted without downloading or reading nothing."""
    fingerprint = row.latest_fingerprint
    if seen.locality != 'local' or fingerprint is None:
        return None
    try:
        capture = capture_source(root / key, root=root)
    except SourceTooLarge:
        return 'changed'  # Its stored fingerprint came from a complete read. Give the new size its own turn.
    except OSError:
        return 'unreadable'
    return 'changed' if capture.sha256 != fingerprint else None


def within(key: str, folders) -> bool:
    """Whether the file ``key`` lies in one of ``folders``, as a survey names the folders it could not list (the
    root as '.')."""
    return any(folder == '.' or key == folder or key.startswith(f'{folder}/') for folder in folders)


def _loss(root: Path, key: str, decision) -> tuple[bool, str]:
    """Classify a missing selection after applying ownership and listing guards."""
    if decision.undecided:
        return False, decision.undecided
    if decision.file:
        return False, 'could not be read'
    try:
        info = file_probe.path_stat(root / key)
    except OSError:
        return False, 'could not be examined'
    return True, 'gone' if info is None else 'ineligible'


def unproven_losses(conn, workspace_id: str, root: Path, survey, previous: RecordedMembership,
                    kept: Collection[str], *, anchors: dict) -> dict[str, str]:
    """What a build that keeps only ``kept`` of ``rows``, the files an earlier index ``conn`` serves, would lose
    without proof, each with why: a file the look selected but the build could not read, one the look could not
    examine, and a loss a data-loss guard holds, as a sweep would hold it."""
    lost = {}
    leaving = {}
    held_files = Counter()
    for key, row in previous.rows.items():
        held_files[''] += 1
        if row.lane == 'declared':
            held_files[row.source_name] += 1
        if key not in kept:
            proven, loss = _loss(root, key, survey.ownership(key, previous))
            if proven:
                leaving[key] = row
            else:
                lost[key] = loss
    lost.update(_guarded(conn, workspace_id, held_files, leaving, survey, release_held=False, anchors=anchors))
    return lost


def _guarded(conn, workspace_id: str, held_files: Counter, leaving: Mapping[str, LedgerFile], survey,
             release_held: bool, *, anchors: dict) -> dict[str, str]:
    """The withdrawals a data-loss guard holds. Only proven losses reach the guards."""
    held: dict[str, str] = {}
    if release_held:
        return held
    lost = Counter(row.source_name for row in leaving.values() if row.lane == 'declared')
    lost[''] = len(leaving)
    for key, row in leaving.items():
        name = row.source_name if row.lane == 'declared' else None
        if held_files[''] > MASS_LOSS_FILES and lost[''] == held_files['']:
            held[key] = f'the workspace lost all of its {held_files[""]} files at once'
        elif name is not None and held_files[name] > MASS_LOSS_FILES and lost[name] == held_files[name]:
            held[key] = f'declaration {name!r} lost all of its {held_files[name]} files at once'
        elif name is not None and not survey.declared_matches.get(name) and _held_passages(conn, workspace_id, name) and not (
                survey.missing_file_anchor(name, anchors)):
            held[key] = f'declaration {name!r} held passages and now matches nothing'
        elif row.pending == 'held':
            held[key] = 'removal is on hold until the next explicit sync'
    return held


def _held_passages(conn, workspace_id: str, source_name: str) -> bool:
    return conn.execute("SELECT 1 FROM chunks WHERE source = ? AND workspace_id = ? AND origin = 'declared' "
                        'AND memory_id IS NULL LIMIT 1',
                        (source_name, workspace_id)).fetchone() is not None


def _new_row(workspace_id: str, key: str, seen, now: datetime) -> LedgerFile:
    """A row for a file the ledger does not hold: not indexed yet, waiting since now."""
    at = ledger_rows.ledger_time(now)
    return LedgerFile(workspace_id, key, seen.lane, seen.source_name, observed_size=seen.size,
                      observed_mtime_ns=seen.mtime_ns, observed_identity=seen.identity,
                      observed_locality=seen.locality, observed_at=at, queued_at=at, selected_as=seen.spelling,
                      pending='read')


def _unlisted_folders(record: LedgerWorkspace, survey, at: str, membership_wait: Mapping[str, LedgerFile | None]) -> str:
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
    unresolved = frozenset(key for key in membership_wait if not within(key, inaccessible))
    selected_paths = {}
    anchors = survey.anchor_evidence(record.anchors)
    for key, row in membership_wait.items():
        if row and row.selected_as is not None and (key in previous.selected_paths or
                anchors.get(row.source_name, (None,))[0] != record.anchors.get(row.source_name, (None,))[0]):
            if (path := record.selection_path(row)) is not None:
                selected_paths[key] = path
    return file_ledger.ListingHistory(since, frozenset(inaccessible), unresolved, selected_paths).dump()


def _swept(conn, current: LedgerWorkspace | None, workspace_id: str, survey, now: datetime, *,
           full_check: bool, complete: bool, covers: int, membership_wait: Mapping[str, LedgerFile | None]) -> LedgerWorkspace:
    """The workspace's record after a sweep: what the walk could not list and since when, and what it pruned.

    A folder keeps the time it was first found unlisted until a walk lists it again. A sweep that compared the
    whole workspace, every fingerprint it needed included, answers the requests up to ``covers``, the latest made
    before it began. The membership epoch advances.
    """
    at = ledger_rows.ledger_time(now)
    record = current or LedgerWorkspace(workspace_id, None, '[]', survey.complete)
    # A restart can list the workspace before it drains the initial reads. Keep
    # their cause until they run. Readers check the queue too, so the last turn
    # restores normal coverage immediately, even before the next comparison.
    reading = record.sweep_owed_reason == file_ledger.INITIAL_INDEXING and file_ledger.initial_indexing(
        conn, (workspace_id,))
    covered = max(record.sweep_covered, covers) if complete and not reading else record.sweep_covered
    return replace(
        record,
        walk_complete=survey.complete, walk_error=survey.error,
        declared_anchors=json.dumps(survey.anchor_evidence(json.loads(record.declared_anchors)),
                                    separators=(',', ':'), sort_keys=True),
        pruned_folders=(record.pruned_folders if '.' in survey.inaccessible else
                        json.dumps(list(survey.pruned), separators=(',', ':'))),
        unlisted_folders=_unlisted_folders(record, survey, at, membership_wait), last_sweep_at=at,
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
    _commit(conn, lambda: record_sweep_owed(conn, workspace_id, reason, now))


def record_sweep_owed(conn, workspace_id: str, reason: str, now: datetime) -> None:
    """``owe_sweep`` inside the caller's transaction."""
    current = file_ledger.read_workspace(conn, workspace_id) or LedgerWorkspace(workspace_id, None, '[]', False)
    first = {} if current.sweep_covered < current.sweep_requested else {
        'sweep_owed_since': ledger_rows.ledger_time(now), 'sweep_owed_reason': reason}
    file_ledger.write_workspace(conn, replace(current, sweep_requested=current.sweep_requested + 1, **first))


def _write(conn, workspace_id: str, survey, now: datetime, compared: _Comparison, *, policy_sha256: str,
           full_check: bool, complete: bool, start: _Start, checkpoint=None) -> str | None:
    """Add the new rows, give rows their owner as the walk found it, record what each file is owed and clear
    settled recheck marks, touching no other field: a row the ingestion step wrote since the comparison keeps what
    it wrote. A survey taken under rules the workspace's policy was not applied with records only that the policy
    pass is owed. Returns None when the comparison was written, else why it was not: ``OVERTAKEN`` or
    ``RULES_CHANGED``."""
    at = ledger_rows.ledger_time(now)
    written = []

    def write(current: LedgerWorkspace | None) -> None:
        if _under_other_rules(current, survey, policy_sha256):
            if current is None or current.policy_owed is None:
                file_ledger.write_workspace(conn, replace(
                    current or LedgerWorkspace(workspace_id, None, '[]', survey.complete), policy_owed=policy_sha256))
            return
        _record(conn, workspace_id, compared, at, compared.marks, checkpoint)
        for batch in _batches(compared.settled, checkpoint):
            for key, fingerprint in batch:
                file_ledger.settle_recheck(conn, workspace_id, key, fingerprint)
        file_ledger.write_workspace(conn, _swept(conn, current, workspace_id, survey, now, full_check=full_check,
                                                 complete=complete, covers=start.covers,
                                                 membership_wait=compared.result.membership_wait))
        written.append(True)

    if not _commit_unless_overtaken(conn, workspace_id, start.epoch, write):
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


def _record(conn, workspace_id: str, compared: _Comparison, at: str, marks: Mapping[str, str | None],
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


def _commit(conn, write: Callable[[], object]) -> None:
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


def matches_survey(conn, workspace_id, root, policy, survey, now):
    """Read-only setup proof: every local fingerprint agrees and no recorded or unproven work remains."""
    if needs_policy_pass(conn, workspace_id, policy.policy_hash, survey=survey):
        return False
    comparison = _compare(conn, workspace_id, root, survey, sources=workspace_sources(policy), now=now,
                          fingerprint_all=True)
    found = comparison.result
    if not found.complete or found.due or found.held or found.unexamined:
        return False
    return conn.execute('SELECT 1 FROM ledger_files WHERE workspace_id = ? AND pending IS NOT NULL LIMIT 1',
                        (workspace_id,)).fetchone() is None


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


def apply_policy(conn, workspace_id: str, root: Path, survey_for: Callable[[], object], *, policy_sha256: str,
                 sources: Mapping, now: datetime, release_held: bool = False, predecessor: Predecessor | None = None,
                 publish=None, checkpoint=None, watch: SettleWatch = _UNWATCHED) -> PolicyResult:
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
    start = _started(conn, workspace_id)
    with runtime_survey_storage():
        survey = survey_for()
    compared = _compare(conn, workspace_id, root, survey, sources=sources, now=now, release_held=release_held,
                        predecessor=predecessor, watch=watch)
    withdrawn = {key for key, reason in compared.result.due.items() if reason in {'gone', 'ineligible'}}
    due = {key: reason for key, reason in compared.result.due.items() if key not in withdrawn}
    marks = {key: pending for key, pending in compared.marks.items() if key not in withdrawn}
    withdrawn = tuple(sorted(withdrawn))
    with (publish(compared) if publish else nullcontext(conn)) as writer:
        if writer is None:
            return PolicyResult(False, SweepResult({}, {}, {}, False), ())
        return _apply_compared(writer, workspace_id, survey, compared, start, policy_sha256, now,
                               withdrawn, due, marks, checkpoint)


def _apply_compared(conn, workspace_id, survey, compared, start, policy_sha256, now, withdrawn, due, marks, checkpoint):
    found = compared.result
    # A root that is missing or could not be listed is recorded as '.'.
    if '.' in survey.inaccessible:
        def owe(current: LedgerWorkspace | None) -> None:
            record = current or LedgerWorkspace(workspace_id, None, '[]', survey.complete)
            at = ledger_rows.ledger_time(now)
            file_ledger.write_workspace(conn, replace(
                record, policy_owed=(policy_sha256 if record.policy_sha256 != policy_sha256 or record.policy_owed
                                     else None), walk_complete=survey.complete, walk_error=survey.error,
                unlisted_folders=_unlisted_folders(record, survey, at, found.membership_wait), last_sweep_at=at,
                membership_epoch=record.membership_epoch + 1))

        _commit_unless_overtaken(conn, workspace_id, start.epoch, owe)
        return PolicyResult(False, found, ())
    at = ledger_rows.ledger_time(now)

    def write(current: LedgerWorkspace | None) -> None:
        for key in withdrawn:
            if checkpoint is not None:
                checkpoint()
            file_ingest.withdraw_file(conn, workspace_id, key)
        _record(conn, workspace_id, compared, at, marks, checkpoint)
        file_ledger.write_workspace(conn, replace(
            _swept(conn, current, workspace_id, survey, now, full_check=False, complete=found.complete,
                   covers=start.covers, membership_wait=found.membership_wait),
            policy_sha256=policy_sha256,
            ignore_files=ledger_rows.ignore_files_json(survey.ignore_files), policy_owed=None))

    if not _commit_unless_overtaken(conn, workspace_id, start.epoch, write):
        return PolicyResult(False, SweepResult({}, {}, {}, False, discarded=OVERTAKEN), ())
    return PolicyResult(True, replace(found, due=due), withdrawn)


def drain(config, conn, workspace_id: str, root: Path, *, sources: Mapping, policy_sha256: str, ignore_rules,
          embed: file_ingest.Embed, now: datetime, history=None,
          on_turn: Callable[[str, str], None] | None = None,
          checkpoint: Callable[[], None] = lambda: None, run: file_ingest.FileRun | None = None,
          watch: SettleWatch = _UNWATCHED, first_file: str | None = None,
          can_prepare: Callable[[], bool] | None = None) -> dict[str, int]:
    """Give due reads, then withdrawals, their turns in path order, returning a count per action.

    Read the pending keys one page at a time and recheck each key before its turn. A mark behind the
    cursor waits for the next drain. A file read for storage is written once the next file's model work has
    started, or before any other write, so the two overlap; the drain ends with every file written. A caller
    that needs individual outcomes receives (path, action) through ``on_turn`` as the files are written. A
    private build may stop at ``checkpoint`` before the first turn or after a file's turn, and a stop or an
    error writes the file waiting to be written first. With ``first_file``, try that path first and stop at
    the first searchable file, writing each file at once.

    A turn reads the file as it is now, not the mark that queued it. A file that is there and that its owner still
    takes, by the path its owner's walk reached it by or by discovery's rules, is read under that owner. One
    proven gone, replaced by a folder, or left out by discovery's own rules is withdrawn, as is a loss a complete
    look proved when the present agrees. A loss no turn can prove is marked ``confirm`` and waits for a complete
    look, which the workspace is owed. Nothing runs while the workspace's root is missing or its policy waits for
    its pass; a changed ignore file stops the turns and owes that pass. ``sources`` maps each declaration's name,
    and None for discovery, to the source that reads its files; ``ignore_rules`` are the workspace's.
    ``history`` is the generation before the one ``conn`` writes, for a file ``conn`` holds no history of. The
    drain is one run of file reads (``file_ingest.FileRun``).
    """
    checkpoint()
    with (nullcontext(run) if run is not None else file_ingest.FileRun(workspace_id)) as run:
        turns = workspace_turns(config, conn, workspace_id, root, sources=sources, policy_sha256=policy_sha256,
                                ignore_rules=ignore_rules, embed=embed, now=now, history=history, run=run)
        if turns is None:
            return {}
        done: Counter[str] = Counter()
        at = ledger_rows.ledger_time(now)

        def finished(key: str, outcome: str | None) -> None:
            watch.turned(key, outcome)
            if outcome is not None and outcome != 'policy':
                done[outcome] += 1
                if on_turn is not None:
                    on_turn(key, outcome)

        def batches():
            if first_file:
                watch.reads(1)
                yield (first_file,)
            if watch is not _UNWATCHED:
                watch.reads(sum(len(keys) for keys in file_ledger.due_files(conn, workspace_id, at)))
            pages = file_ledger.TurnPages()
            while pages.after is not None:
                yield pages.next_page(conn, workspace_id, at) or ()

        def take_turns() -> None:
            for keys in batches():
                for position, key in enumerate(keys):
                    watch.turn(key)
                    following = keys[position + 1] if can_prepare and position + 1 < len(keys) else None
                    outcome = turns.take(key, following=following, can_prepare=can_prepare)
                    if isinstance(outcome, PendingTurn):
                        outcome.when_written(lambda written, key=key: finished(key, written))
                        checkpoint()  # A stop here commits the file first.
                        continue
                    finished(key, outcome)
                    if outcome == 'policy':
                        return
                    if outcome is None:
                        continue
                    checkpoint()
                    if first_file and outcome == 'indexed' and _has_passages(conn, workspace_id):
                        return

        # A file's write waits until the next file's model work has started, so the two overlap. The first file of
        # an initial add is written at once, since it decides when the add is first searchable.
        deferring, run.defer_writes = run.defer_writes, first_file is None
        try:
            take_turns()
            run.write_pending()
        except BaseException as stopping:
            # A cooperative stop or an error commits the complete pending file before it ends the turns. An
            # interrupt drops it, and it is read again.
            run.end_pending(stopping, write=isinstance(stopping, (Exception, BuildCancelled)))
            raise
        finally:
            run.defer_writes = deferring
        return dict(done)


def _awaits_membership(key: str, row: LedgerFile | None, workspace: LedgerWorkspace) -> bool:
    """A watched turn uses the last membership decision, including the spelling the ledger actually recorded."""
    listing = workspace.listing
    if key in listing.unresolved:
        return True
    if not listing.inaccessible:
        return False
    path = workspace.selection_path(row) if row else None
    if path is None and row and row.source_name in workspace.anchors:
        path = workspace.anchors[row.source_name][0]
    return eligibility.below_failed_listing(key, listing.inaccessible, path)


def _root_available(root: Path) -> bool:
    try:
        return file_probe.path_is_dir(root)
    except OSError:
        return False


def mark_observed(conn, config, key: str, policy, now: datetime) -> str | None:
    """Mark one edit. A renamed key or a new key that needs declared selection owes a survey."""
    from daecore.ignore_policy import WorkspaceIgnore

    root, scope = Path(config.repo_root), config.workspace_id
    if not _root_available(root):
        return 'deferred'
    path = root / key
    try:
        reported = logical_relative_path(path, root)
        if reported.casefold() != key.casefold():
            return 'ignored'
    except (ValueError, OSError):
        return 'ignored'
    workspace = file_ledger.read_workspace(conn, scope)
    row = file_ledger.read_file(conn, scope, key)
    if workspace and _awaits_membership(key, row, workspace):
        owe_sweep(conn, scope, 'folder needs a new listing', now)
        return 'survey'
    if workspace is None or workspace.policy_sha256 != policy.policy_hash or workspace.policy_owed is not None:
        def wait_for_policy():
            if row is not None and row.pending not in {'held', 'confirm'}:
                file_ledger.mark(conn, scope, {key: 'read'}, ledger_rows.ledger_time(now))
            record_sweep_owed(conn, scope, 'workspace policy changed', now)

        _commit(conn, wait_for_policy)
        return 'policy'
    try:
        moved = renamed_by_case(path, root, reported=reported, deletion_hint=row is not None)
    except OSError:
        owe_sweep(conn, scope, 'file could not be examined', now)
        return 'survey'
    if moved:
        # The hint named an old key. Survey both spellings before giving either a turn.
        owe_sweep(conn, scope, 'file renamed by case', now)
        return 'survey'
    if row is None:
        # A declaration can reach this key through a different spelling. Only expansion can choose its owner.
        if policy.sources:
            owe_sweep(conn, scope, 'new path under workspace declarations', now)
            return 'survey'
        if not policy.discovery.enabled:
            return 'ignored'
        decision = eligibility.consider_discovered(root, path, ignore_rules=WorkspaceIgnore(root, policy.ignore_patterns))
        if not isinstance(decision, eligibility.DiscoveredFile):
            if not decision.examined:
                owe_sweep(conn, scope, 'file could not be examined', now)
                return 'survey'
            return 'ignored'
        at = ledger_rows.ledger_time(now)
        _commit(conn, lambda: file_ledger.add_files(conn, [LedgerFile(scope, key, 'discovered', queued_at=at,
                                                                      pending='read')]))
    else:
        at = ledger_rows.ledger_time(now)
        if row.pending in {'held', 'confirm'}:
            owe_sweep(conn, scope, 'held file changed', now)
            return 'survey'

        def mark():
            file_ledger.mark(conn, scope, {key: 'read'}, at)
            if row.next_attempt_at is not None:
                info = file_probe.path_stat(path)
                if info is None or (info.st_mtime_ns, info.st_size) != (row.observed_mtime_ns, row.observed_size):
                    file_ledger.wake(conn, scope, [key], at)

        _commit(conn, mark)
    return None


def workspace_turns(config, conn, workspace_id: str, root: Path, *, sources: Mapping, policy_sha256: str,
                    ignore_rules, embed: file_ingest.Embed, now: datetime, history=None,
                    run: file_ingest.FileRun | None = None, checked_geometry=None, watched_edit=False) -> _Turns | None:
    """Prepare keyed turns while the caller owns the writer. An unavailable root or an unapplied policy waits.

    A caller giving several files their turns shares ``run`` across them."""
    recorded = file_ledger.read_workspace(conn, workspace_id)
    if recorded is None or recorded.policy_sha256 != policy_sha256 or recorded.policy_owed is not None:
        return None
    if not _root_available(Path(root)):
        return None
    return _Turns(config, conn, workspace_id, Path(root), recorded, sources=sources, ignore_rules=ignore_rules,
                  embed=embed, now=now, history=history, run=run, checked_geometry=checked_geometry, watched_edit=watched_edit)


_UNRECORDED = object()


class _Turns:
    """The turns of one workspace's due files."""

    def __init__(self, config, conn, workspace_id: str, root: Path, recorded: LedgerWorkspace, *, sources: Mapping,
                 ignore_rules, embed: file_ingest.Embed, now: datetime, history=None,
                 run: file_ingest.FileRun | None = None, checked_geometry=None, watched_edit=False):
        self.watched_edit = watched_edit
        self.config, self.conn, self.workspace_id, self.root = config, conn, workspace_id, root
        self.sources, self.ignore_rules, self.embed, self.now = sources, ignore_rules, embed, now
        self.history, self.run = history, run
        self.checked_geometry = checked_geometry
        self.policy_sha256 = recorded.policy_sha256
        self.workspace = recorded
        self.confirmation_owed = False
        self.recorded_ignore = {path: digest for path, _in_tree, digest in json.loads(recorded.ignore_files)}

    def take(self, key: str, *, following=None, can_prepare=None) -> str | PendingTurn | None:
        """Run just this file if its mark is runnable now. A changed ignore policy stops this workspace. In a run
        that defers writes, a file read for storage returns its ``PendingTurn``."""
        choice = self._select(key)
        if choice == 'policy':
            self._commit_now(lambda: file_ledger.write_workspace(self.conn, replace(
                file_ledger.read_workspace(self.conn, self.workspace_id), policy_owed=self.policy_sha256)))
        if choice == 'confirm':
            return self._confirm(key)
        if not isinstance(choice, tuple):
            return choice

        failure = None

        def prepare(geometry):
            nonlocal failure
            try:
                if can_prepare():
                    upcoming = self._select(following, preparing_after=choice[0])
                    if isinstance(upcoming, tuple) and upcoming[1] is not None:
                        row, source = upcoming
                        self.run.prepare_text(self.config, source, self.root / row.source_path, row.source_path,
                                              geometry, self.ignore_rules)
            except Exception as exc:  # noqa: BLE001 - raise outside the current file's failure handler
                failure = exc

        result = self._apply(*choice, prepare_next=prepare if following is not None else None)
        if failure is not None:
            raise failure
        return result

    def _select(
        self, key: str, *, preparing_after: LedgerFile | None = None,
    ) -> tuple[LedgerFile, SourceConfig | None] | str | None:
        """Decide ownership without advancing the ledger. A prepared file is selected again at its turn."""
        row = file_ledger.read_file(self.conn, self.workspace_id, key, due_at=ledger_rows.ledger_time(self.now))
        if row is None:
            return None
        if preparing_after is not None:
            if row.pending != 'read' or row.verdict is not None:
                return None
            # Discovery caches a folder's ignore files on first use. Leave that first look
            # to the actual turn so an edit during the preceding read is still observed.
            if row.lane == 'discovered' and (
                    preparing_after.lane != 'discovered'
                    or key.rpartition('/')[0] != preparing_after.source_path.rpartition('/')[0]):
                return None
        if _awaits_membership(key, row, self.workspace):
            return 'unexamined'
        path = self.root / row.source_path
        try:
            info = file_probe.path_stat(path)
            if info is None and preparing_after is not None:
                return None  # Nothing to read ahead. Its own turn decides what the absence proves.
            if info is None and not _root_available(self.root):
                return 'unexamined'
            proven_loss = row.pending == 'withdraw'
            renamed = (info is not None or not proven_loss) and renamed_by_case(
                path, self.root, deletion_hint=info is None)
        except OSError:
            return 'unexamined'
        if renamed:
            # A rename after the read was marked still needs a look to enroll the new spelling.
            return (row, None) if proven_loss else 'confirm'
        if info is None:
            # A loss a look proved, with its guards, leaves; one only this turn saw leaves when it is isolated.
            return (row, None) if row.pending == 'withdraw' or self._isolated(row) else 'confirm'
        if row.lane == 'discovered':
            if None not in self.sources or not stat.S_ISREG(info.st_mode):
                return row, None
            return self._discovered(row, path)
        if eligibility.file_exclusion(info):
            return row, None
        declaration = self.sources.get(row.source_name)
        if row.selected_as is not None and declaration is not None and eligibility.selected_by(
                declaration.path, declaration.files, self.root, row.selected_as, path):
            return row, declaration
        # Its owner no longer reaches it by the path recorded for it: only a complete look proves it lost.
        return (row, None) if row.pending == 'withdraw' else 'confirm'

    def _discovered(self, row: LedgerFile, path: Path) -> tuple[LedgerFile, SourceConfig | None] | str:
        decision = eligibility.consider_discovered(self.root, path, ignore_rules=self.ignore_rules)
        if any(self.recorded_ignore.get(read, _UNRECORDED) != digest
               for read, _in_tree, digest in self.ignore_rules.ignore_files()):
            return 'policy'
        if isinstance(decision, eligibility.DiscoveredFile):
            return row, self.sources[None]
        return (row, None) if decision.examined else 'unexamined'

    def _anchored(self, row: LedgerFile) -> bool:
        """Whether a file's absence proves it gone: the folder its owner takes it from is there now. The workspace's
        root is, or no turn runs. A file a declaration names is its own anchor, so its absence proves nothing."""
        if row.lane == 'discovered':
            return True
        declaration = self.sources.get(row.source_name)
        return declaration is not None and eligibility.DeclaredWalk(
            declaration.path, declaration.files, self.root).kind == 'folder'

    def _isolated(self, row: LedgerFile) -> bool:
        """Whether a file its turn found gone is an isolated delete, which leaves on its turn: its absence proves it
        gone, the folder it lay in is still there, and each guard that could hold its loss has a witness that the
        loss is not whole, a sibling the guard counts that is owed nothing and still there. Any other loss is
        suspected to be part of a larger one, which only a complete look can decide."""
        if not self._anchored(row):
            return False
        if self.run is not None:
            self.run.write_pending()  # Its guards count the rows and passages the pending write settles.
        try:
            if not file_probe.path_is_dir((self.root / row.source_path).parent):
                return False  # Its folder went with it: moved, removed, or on a drive no longer there.
        except OSError:
            return False
        name = row.source_name if row.lane == 'declared' else None
        if name is not None and self._guarded(name):
            # A sibling under its declaration witnesses the workspace's guard too.
            return self._witnessed(name)
        return not self._guarded(None) or self._witnessed(None)

    def _guarded(self, name: str | None) -> bool:
        """Whether a guard could hold a loss in the workspace (``name`` None) or in one declaration: it holds more
        files than a whole loss may take unheld, or it is a declaration that holds passages."""
        if file_ledger.count_files(self.conn, self.workspace_id, name) > MASS_LOSS_FILES:
            return True
        return name is not None and _held_passages(self.conn, self.workspace_id, name)

    def _witnessed(self, name: str | None) -> bool:
        for key in file_ledger.unmarked_files(self.conn, self.workspace_id, name, limit=_WITNESSES):
            try:
                info = file_probe.path_stat(self.root / key)
            except OSError:
                continue
            if info is not None and stat.S_ISREG(info.st_mode):
                return True
        return False

    def _confirm(self, key: str) -> str:
        def mark_and_request():
            file_ledger.mark(self.conn, self.workspace_id, {key: 'confirm'}, ledger_rows.ledger_time(self.now))
            if not self.confirmation_owed:
                record_sweep_owed(self.conn, self.workspace_id, 'losses that need a complete look', self.now)

        self._commit_now(mark_and_request)
        self.confirmation_owed = True
        return 'confirm'

    def _commit_now(self, write: Callable[[], None]) -> None:
        """Commit ``write`` after the run's pending file, so writes keep the turns' order."""
        if self.run is not None:
            self.run.write_pending()
        _commit(self.conn, write)

    def _apply(self, row: LedgerFile, source, *, prepare_next) -> str | PendingTurn | None:
        """Read the file under ``source``, or withdraw it when there is none."""
        result = file_ingest.ingest_file(self.config, source, self.root / row.source_path, conn=self.conn,
                                         embed=self.embed, now=self.now, history=self.history, run=self.run,
                                         checked_geometry=self.checked_geometry, watched_edit=self.watched_edit,
                                         ignore_rules=self.ignore_rules, prepare_next=prepare_next)
        pending = self.run.pending_write(result) if self.run is not None else None
        if pending is not None:
            return PendingTurn(pending, self._outcome)
        return self._outcome(result)

    def _outcome(self, result: file_ingest.IngestResult) -> str | None:
        if result.action == 'waiting':
            return None  # Leave this read queued without making the drain take another pass.
        if self.watched_edit and result.action == 'attempt' and result.row.next_attempt_at == result.row.attempted_at:
            return 'retry_read'
        return result.action


@dataclass(frozen=True)
class PendingTurn:
    """A file's turn whose write waits for the next file's model work. Its outcome is known once it is written."""

    pending: file_ingest.PendingWrite
    outcome: Callable[[file_ingest.IngestResult], str | None]

    def when_written(self, report: Callable[[str | None], None]) -> None:
        self.pending.when_written(lambda result: report(self.outcome(result)))


@dataclass(frozen=True)
class SettleResult:
    """How an ordinary build left one workspace: the last comparison it wrote and the survey it compared, None when
    none was written, and whether a look or a file's turn met rules the workspace's policy was not applied with, so
    it owes its policy pass and no later comparison was written."""

    last: SweepResult | None
    survey: object | None
    policy_owed: bool


def settle_candidate(config, conn, workspace_id: str, root: Path, *, survey_for: Callable[[], object],
                     sources: Mapping, policy_sha256: str, ignore_rules_for: Callable[[], object],
                     embed: file_ingest.Embed, now: datetime, rounds: int = SETTLE_ROUNDS,
                     history=None, checkpoint: Callable[[], None] = lambda: None, release_held: bool = False,
                     predecessor: Predecessor | None = None, watch: SettleWatch = _UNWATCHED,
                     can_prepare: Callable[[], bool] | None = None) -> SettleResult:
    """End an ordinary build: look at the workspace again and bring the candidate up to it, a bounded number of
    times.

    Each round compares the candidate's rows with a fresh survey, then reads or withdraws what differs and what
    was already waiting, such as an edit only a full check could see. A file that keeps changing never holds the
    build: what is still due after the last round is left to a sweep the candidate records as owed, so it
    survives the generation switch, an interrupted publication and a publisher that exits before any worker runs.
    A failed read keeps its own retry time and needs no mark. Each round reads the ignore files again
    (``ignore_rules_for``), so a look or a file's turn that meets rules other than those the workspace's policy was
    applied with stops the workspace there, owing its policy pass: no further file is read and no further
    comparison is taken. ``history`` is the generation before the candidate, for a file the candidate holds no history of.
    """
    written: tuple[SweepResult, object] | None = None

    def owes_policy() -> bool:
        return file_ledger.read_workspace(conn, workspace_id).policy_owed is not None

    def look() -> SweepResult:
        nonlocal written
        checkpoint()
        taken = []

        def surveyed():
            taken.append(survey_for())
            return taken[0]

        result = sweep_workspace(conn, workspace_id, root, surveyed, sources=sources, policy_sha256=policy_sha256,
                                 now=now, release_held=release_held, predecessor=predecessor, watch=watch)
        watch.looked(result)
        # A look under rules the policy was not applied with writes nothing: the rows stay as the last one left them.
        if not owes_policy():
            written = (result, taken[0])
        return result

    result = look()
    at = ledger_rows.ledger_time(now)
    with file_ingest.FileRun(workspace_id) as run:
        for turn in range(rounds):
            if owes_policy() or not result.due and not any(file_ledger.due_files(conn, workspace_id, at)):
                break
            if turn:
                run.next_pass()
            completed = drain(config, conn, workspace_id, root, sources=sources, policy_sha256=policy_sha256,
                              ignore_rules=ignore_rules_for(), embed=embed, now=now, history=history,
                              checkpoint=checkpoint, run=run, watch=watch, can_prepare=can_prepare)
            if not completed and reading_paused():
                break  # Remaining native reads stay queued until the installation recovers.
            if owes_policy():
                break
            result = look()
    last, survey = written or (None, None)
    if owes_policy():
        return SettleResult(last, survey, policy_owed=True)
    if result.due:
        owe_sweep(conn, workspace_id, 'files still due at publication', now)
    return SettleResult(last, survey, policy_owed=False)


def _has_passages(conn, workspace_id):
    return conn.execute('SELECT 1 FROM chunks WHERE workspace_id=? AND memory_id IS NULL LIMIT 1',
                        (workspace_id,)).fetchone() is not None


def _first_file(survey) -> str | None:
    """Pick one local file to start with. A single-file workspace already publishes as soon as it is ready."""
    files = survey.files
    if not survey.complete or len(files) < 2:
        return None

    def priority(key):
        path = Path(key)
        seen = files[key]
        return (seen.size > _FIRST_SEARCH_BYTES, path.stem.casefold() != 'readme',
                path.suffix.lower() not in {'.md', '.rst', '.txt', '.adoc', '.org'}, len(path.parts), seen.size, key)

    local = (key for key, seen in files.items() if seen.locality == 'local' and seen.size)
    return min(local, key=priority, default=None)


def settle_approved(config, conn, workspace_id: str, root: Path, survey, roster: Collection[str], *,
                    sources: Mapping, policy_sha256: str, ignore_rules, embed: file_ingest.Embed, now: datetime,
                    history=None, checkpoint: Callable[[], None] = lambda: None,
                    predecessor: Predecessor | None = None, watch: SettleWatch = _UNWATCHED,
                    initial_add: bool = False, can_prepare: Callable[[], bool] | None = None) -> SweepResult | None:
    """End a setup or ``add`` build: bring the candidate to exactly the approved files, under the approved rules.

    ``survey`` is a fresh look at the workspace under the rules the approval was made with, and ``roster`` the files
    the approval listed. The policy pass takes the workspace's membership from the look restricted to the roster,
    with the approval's leave to withdraw: a file that appeared after the approval, or one the candidate holds that
    the approval did not list, is left out, and an approved file proven gone is withdrawn. An approval binds which
    files, not their bytes, so every approved file is then compared by its content and read when it differs. The
    candidate owes a sweep, so a file the approval did not list arrives once it is published. Returns the last
    comparison, or None when the policy pass could not apply, as when part of the workspace could not be listed.
    """
    checkpoint()
    approved = survey.restricted_to(roster)
    resuming = initial_add and file_ledger.initial_indexing(conn, (workspace_id,))
    # Approval covers an exact roster. Ordinary policy passes can apply a visible subset.
    if not approved.complete and file_ledger.holds_files(conn, workspace_id):
        return None
    passed = apply_policy(conn, workspace_id, root, lambda: approved, policy_sha256=policy_sha256, sources=sources,
                          now=now, release_held=True, predecessor=predecessor)
    if not passed.applied:
        return None
    checkpoint()
    result = sweep_workspace(conn, workspace_id, root, lambda: approved, sources=sources, policy_sha256=policy_sha256,
                             now=now, fingerprint_all=True, predecessor=predecessor, watch=watch)
    watch.looked(result)
    if (resuming and _has_passages(conn, workspace_id)
            and file_ledger.initial_indexing(conn, (workspace_id,), only_initial_reads=True)):
        # The rechecked membership already carries its original sweep request.
        # Publish the copy before giving another new file its turn.
        return result
    first = _first_file(approved) if initial_add and not resuming else None
    drain(config, conn, workspace_id, root, sources=sources, policy_sha256=policy_sha256, ignore_rules=ignore_rules,
          embed=embed, now=now, history=history, checkpoint=checkpoint, watch=watch, first_file=first,
          can_prepare=can_prepare)
    partial = first and _has_passages(conn, workspace_id) and file_ledger.first_queued_read(
        conn, workspace_id, ledger_rows.ledger_time(now))
    owe_sweep(conn, workspace_id, file_ledger.INITIAL_INDEXING if partial else 'files the approval did not list', now)
    return result


def _time(text: str) -> datetime:
    return datetime.fromisoformat(text)


__all__ = ['MASS_LOSS_FILES', 'SETTLE_ROUNDS', 'SWEEP_INTERVAL', 'PendingTurn', 'PolicyResult', 'SettleResult',
           'SettleWatch', 'SweepResult',
           'apply_policy', 'drain', 'index_walked_under', 'needs_policy_pass', 'next_sweep_after', 'owe_sweep',
           'record_sweep_owed', 'settle_approved', 'settle_candidate', 'sweep_workspace', 'unproven_losses',
           'walked_under', 'within', 'workspace_sources', 'workspace_turns']
