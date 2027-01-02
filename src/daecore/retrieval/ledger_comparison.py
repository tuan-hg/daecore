"""Compare a workspace's survey with its ledger rows: what must be read again, what is gone, and what is held.

This reads names and metadata, never a document, except to fingerprint a file whose row carries a recheck mark or,
for ``daecore sync``, every file. It writes nothing. ``retrieval.sweep`` records what it finds.

Withdrawals are guarded against data loss: nothing is withdrawn on the strength of a root that is missing or
cannot be listed; a root or declaration that held more than ten files and lost them all at once, and a
declaration that held passages and now matches nothing, are held and reported until ``daecore sync`` applies
them.
"""
from __future__ import annotations

import json
from collections import Counter
from collections.abc import Callable, Collection, Mapping
from dataclasses import dataclass, field, replace
from datetime import datetime
from functools import lru_cache
from pathlib import Path

from daecore import file_probe
from daecore.eligibility.discovery import discovery_suffix
from daecore.eligibility.survey import Survey
from daecore.retrieval import file_ingest
from daecore.retrieval.build import ledger_rows
from daecore.retrieval.workspace_rules import WorkspaceRules
from daecore.source_capture import SourceTooLarge, capture_source
from daecore.storage.index import file_ledger
from daecore.storage.index.file_ledger import LedgerFile, RecordedMembership

Predecessor = Callable[[Survey], RecordedMembership | None]

# A root or declaration that held more than this many files and lost all of them at once is held for sync.
MASS_LOSS_FILES = 10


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


UNWATCHED = SettleWatch()


@dataclass(frozen=True)
class Comparison:
    """What ``survey``, taken under ``rules``, shows against the ledger, and the writes that record it.

    ``marks`` is what each file is owed now, None for nothing; ``woken`` the failed reads whose files changed, due
    at once; ``owned`` the rows whose owner, or the path their owner's walk reached them by, changed; ``leaving`` the
    rows, as compared, of the files whose loss is proven and no guard holds.
    """

    rules: WorkspaceRules
    survey: object
    result: SweepResult
    new: list[LedgerFile]
    marks: dict[str, str | None]
    woken: list[str]
    settled: list[tuple[str, str | None]]
    owned: dict[str, tuple[str, str | None, str | None, str]]
    leaving: Mapping[str, LedgerFile]

    def of_staying_files(self) -> Comparison:
        """What is left to record once the files that leave are withdrawn."""
        due = {key: reason for key, reason in self.result.due.items() if key not in self.leaving}
        marks = {key: pending for key, pending in self.marks.items() if key not in self.leaving}
        return replace(self, result=replace(self.result, due=due), marks=marks, leaving={})

    def affected_keys(self):
        """Rows whose newer evidence must win over this comparison at publication."""
        return (self.result.due.keys() | self.result.held.keys() | self.result.membership_wait.keys()
                | self.marks.keys() | self.owned.keys() | set(self.woken) | {key for key, _ in self.settled})


def compare(conn, rules: WorkspaceRules, survey, *, now: datetime, fingerprint_all: bool = False,
            release_held: bool = False, predecessor: Predecessor | None = None,
            watch: SettleWatch = UNWATCHED) -> Comparison:
    """Compare a survey with the ledger.

    A later look decides what a file is owed: a loss an earlier sweep proved is held when a guard now holds it,
    waits for a complete look when this one cannot prove it again, and is dropped when the file is seen eligible.
    """
    record = file_ledger.read_workspace(conn, rules.workspace_id)
    prior = predecessor(survey) if predecessor else None
    looking = _Comparing(rules, survey, now, record, prior, fingerprint_all=fingerprint_all)
    seen_files, survey_files = 0, len(survey.observations)
    for key, facts, names, row in _paired(survey.entries(), file_ledger.iter_files(conn, rules.workspace_id)):
        if not facts and row is None:
            continue
        if facts:
            seen_files += 1
            watch.compare(seen_files, survey_files, key)
        looking.take(key, facts, names, row)
    return looking.finish(conn, release_held=release_held)


class _Comparing:
    """A comparison under way: what each file seen so far is owed, and the losses its guards decide at the end."""

    def __init__(self, rules: WorkspaceRules, survey, now: datetime, record, prior: RecordedMembership | None, *,
                 fingerprint_all: bool):
        self._rules, self._root, self._survey, self._now = rules, Path(rules.root), survey, now
        self._record, self._prior, self._fingerprint_all = record, prior, fingerprint_all
        self._due: dict[str, str] = {}
        self._unexamined = dict(survey.unexamined)
        self._new: list[LedgerFile] = []
        self._marks: dict[str, str | None] = {}
        self._woken: list[str] = []
        self._settled: list[tuple[str, str | None]] = []
        self._owned: dict[str, tuple[str, str | None, str | None, str]] = {}
        self._waiting: dict[str, LedgerFile | None] = {}
        self._examined = 0
        self._held_files = Counter()
        self._leaving: dict[str, LedgerFile] = {}
        self._gone: dict[str, str] = {}
        sources = rules.sources

        @lru_cache(maxsize=128)
        def built_under(name, suffix, operator_included):
            return ledger_rows.built_under(sources[name], 'file' + suffix, operator_included=operator_included)

        self._built_under = built_under

    def take(self, key: str, facts, names, row) -> None:
        """Decide what one file is owed, from what the survey saw of it and its row."""
        if row is not None:
            _count_held(self._held_files, row)
        previous = self._previous(key, row)
        decision = self._survey.choose(key, facts, names, previous)
        if decision.undecided:
            if previous is not None and self._seen_eligible(key, facts, names):
                self._examined += 1
            self._wait(key, row, decision.undecided)
        elif decision.file is not None:
            self._selected(key, names, row, decision.file)
        elif row is not None:
            self._missing(key, row, decision)

    def _seen_eligible(self, key: str, facts, names) -> bool:
        """Whether this look alone, without an earlier index, selects the file."""
        return bool(facts) and self._survey.choose(key, facts, names).file is not None

    def _missing(self, key: str, row, decision) -> None:
        """Keep a proven loss for the guards to judge. One this look cannot prove waits."""
        proven, loss = _loss(self._root, key, decision)
        if proven:
            self._leaving[key], self._gone[key] = row, loss
        else:
            self._wait(key, row, loss)

    def _previous(self, key: str, row) -> RecordedMembership | None:
        """What an earlier index, or after an incomplete look this one, recorded of the file's membership."""
        if self._prior and key in self._prior.rows:
            return self._prior
        if row is None or self._survey.complete:
            return None
        return RecordedMembership({key: row}, self._record)

    def _wait(self, key: str, row, why: str) -> None:
        self._unexamined[key] = why
        self._waiting[key] = file_ledger.file_record(row) if row is not None else None

    def _selected(self, key: str, names, row, seen) -> None:
        self._examined += 1
        self._unexamined.pop(key, None)  # A later failed claim does not invalidate the established owner's observation.
        selectors = json.dumps(names, separators=(',', ':')) if names else '[]'
        if row is None:
            self._due[key] = 'new'
            self._new.append(replace(_new_row(self._rules.workspace_id, key, seen, self._now), selectors=selectors))
            return
        selection = (seen.lane, seen.source_name, seen.spelling, selectors)
        if (row.lane, row.source_name, row.selected_as, row.selectors) != selection:
            self._owned[key] = selection
        reason = self._read_again(key, row, seen)
        if reason is not None:
            self._owe_read(key, row, seen, reason)
        elif row.pending in file_ledger.LOSS_PENDING:
            # Seen eligible: no loss is owed, though a failed read still waits for its retry.
            self._marks[key] = 'read' if row.attempt_cause is not None else None
        self._confirm_unexamined(key, row)

    def _owe_read(self, key: str, row, seen, reason: str) -> None:
        self._due[key] = reason
        if row.pending != 'read' or not file_ingest.decoder_wait(self._rules.sources[seen.source_name], key):
            self._marks[key] = 'read'
        if reason != 'retry' and row.next_attempt_at is not None and _time(row.next_attempt_at) > self._now:
            self._woken.append(key)  # It changed since its failed read, so it need not wait for the retry.

    def _read_again(self, key: str, row, seen) -> str | None:
        """Why a selected file must be read again, or None when its row holds."""
        ignore_rules = self._survey.ignore_rules
        included = seen.source_name is None and ignore_rules is not None and ignore_rules.operator_includes(key)
        built = self._built_under(seen.source_name, discovery_suffix(key), included)
        reason = _changed(row, seen, built, self._now)
        if reason is not None or not (row.recheck or self._fingerprint_all):
            return reason
        reason = _fingerprinted(self._root, key, file_ledger.file_record(row), seen)
        if reason == 'unreadable':
            self._unexamined[key] = 'could not be fingerprinted'
            return None
        if reason is None and row.recheck:
            self._settled.append((key, row.verdict_fingerprint))
        return reason

    def _confirm_unexamined(self, key: str, row) -> None:
        if key in self._unexamined and row.pending == 'withdraw':
            self._marks[key] = 'confirm'

    def finish(self, conn, *, release_held: bool) -> Comparison:
        """Put the proven losses before the guards, then state the whole comparison."""
        survey = self._survey
        anchors = self._record.anchors if self._record else {}
        held = {} if release_held else _guarded(conn, self._rules.workspace_id, self._held_files, self._leaving, survey,
                                                anchors=anchors)
        for key, reason in self._gone.items():
            if key in held:
                self._marks[key] = 'held'
            else:
                self._due[key] = reason
                self._marks[key] = 'withdraw'
            self._confirm_unexamined(key, self._leaving[key])
        result = SweepResult(self._due, held, self._unexamined, survey.complete and not self._unexamined, self._waiting,
                             self._examined)
        return Comparison(self._rules, survey, result, self._new, self._marks, self._woken, self._settled, self._owned,
                          leaving={key: row for key, row in self._leaving.items() if key not in held})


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


def _changed(row: LedgerFile, seen, built, now: datetime) -> str | None:
    """Why a file the survey saw must be read again, from metadata alone; None when its row still holds."""
    if (row.lane, row.source_name) != (seen.lane, seen.source_name):
        return 'owner'
    stamp = (seen.size, seen.mtime_ns, seen.identity)
    if row.attempt_cause is not None:
        return _failed_read_due(row, stamp, built, now)
    if row.verdict is None:
        # Not read yet: due until the ingestion step reads it, so a sweep after a restart finds it again.
        return 'new'
    if stamp != (row.verdict_size, row.verdict_mtime_ns, row.verdict_identity):
        return 'changed'
    if seen.locality != row.observed_locality and 'nonlocal' in {seen.locality, row.observed_locality}:
        return 'local' if seen.locality == 'local' else 'changed'
    if row.verdict == 'indexed':
        current = all(getattr(row, name) == value for name, value in built.items())
    else:
        current = row.verdict_reader == built['stored_reader']
    return None if current else 'reader'


def _failed_read_due(row: LedgerFile, stamp: tuple, built, now: datetime) -> str | None:
    """A failed read waits out its delay unless the file or its reader changed since that attempt."""
    if stamp != (row.observed_size, row.observed_mtime_ns, row.observed_identity):
        return 'changed'
    if row.attempt_reader != built['stored_reader']:
        return 'reader'
    return 'retry' if row.next_attempt_at is None or _time(row.next_attempt_at) <= now else None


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


def unproven_losses(conn, rules: WorkspaceRules, survey, previous: RecordedMembership, kept: Collection[str], *,
                    anchors: dict) -> dict[str, str]:
    """What a build that keeps only ``kept`` of the files an earlier index ``conn`` serves would lose without proof, each with why: a file the look selected but the build could not read, one the look could not
    examine, and a loss a data-loss guard holds, as a sweep would hold it."""
    lost = {}
    leaving = {}
    held_files = Counter()
    for key, row in previous.rows.items():
        _count_held(held_files, row)
        if key not in kept:
            proven, loss = _loss(rules.root, key, survey.ownership(key, previous))
            if proven:
                leaving[key] = row
            else:
                lost[key] = loss
    lost.update(_guarded(conn, rules.workspace_id, held_files, leaving, survey, anchors=anchors))
    return lost


def _count_held(held_files: Counter, row: LedgerFile) -> None:
    """Count a file the workspace holds, and again under the declaration that takes it."""
    held_files[''] += 1
    if row.lane == 'declared':
        held_files[row.source_name] += 1


def _guarded(conn, workspace_id: str, held_files: Counter, leaving: Mapping[str, LedgerFile], survey, *,
             anchors: dict) -> dict[str, str]:
    """The withdrawals a data-loss guard holds, each with why. Only proven losses reach the guards."""
    guards = _LossGuards(conn, workspace_id, held_files, leaving, survey, anchors)
    return {key: why for key, row in leaving.items() if (why := guards.hold(row)) is not None}


class _LossGuards:
    """The guards over one workspace's proven losses: each holds a loss that looks more like a fault than an edit."""

    def __init__(self, conn, workspace_id: str, held_files: Counter, leaving: Mapping[str, LedgerFile], survey,
                 anchors: dict):
        self._conn, self._workspace_id, self._survey, self._anchors = conn, workspace_id, survey, anchors
        self._held = held_files
        self._lost = Counter(row.source_name for row in leaving.values() if row.lane == 'declared')
        self._lost[''] = len(leaving)

    def hold(self, row: LedgerFile) -> str | None:
        """Why this file's withdrawal is held, or None when it may leave."""
        if self._lost_all(''):
            return f'the workspace lost all of its {self._held[""]} files at once'
        if row.lane == 'declared' and row.source_name is not None:
            if self._lost_all(row.source_name):
                return f'declaration {row.source_name!r} lost all of its {self._held[row.source_name]} files at once'
            if self._emptied(row.source_name):
                return f'declaration {row.source_name!r} held passages and now matches nothing'
        return 'removal is on hold until the next explicit sync' if row.pending == 'held' else None

    def _lost_all(self, name: str) -> bool:
        return self._held[name] > MASS_LOSS_FILES and self._lost[name] == self._held[name]

    def _emptied(self, name: str) -> bool:
        return (not self._survey.declared_matches.get(name) and held_passages(self._conn, self._workspace_id, name)
                and not self._survey.missing_file_anchor(name, self._anchors))


def held_passages(conn, workspace_id: str, source_name: str) -> bool:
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


def _time(text: str) -> datetime:
    return datetime.fromisoformat(text)


__all__ = ['MASS_LOSS_FILES', 'UNWATCHED', 'Comparison', 'Predecessor', 'SettleWatch', 'SweepResult', 'compare',
           'held_passages', 'unproven_losses', 'within']
