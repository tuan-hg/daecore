"""What a check concludes about each written file name, without storage or I/O."""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, replace

from daecore.name_coverage import NameCoverage
from daecore.named_references import NamedReference

ABSENCE_SECONDS = 24 * 60 * 60


@dataclass(frozen=True, slots=True)
class NameObservation:
    workspace_id: str
    scan_id: str
    boot_id: str
    started_at: float
    finished_at: float
    coverage_hash: str | None
    present: bool | None
    witness_path: str | None = None
    git_witness: str | None = None
    moved_to: str | None = None
    coverage: NameCoverage | None = None
    file_paths: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class NameHistory:
    workspace_id: str
    state: str
    coverage_hash: str | None
    first_seen: float | None
    last_seen: float | None
    missing_since: float | None
    checked_start: float
    checked_finish: float
    scan_id: str
    boot_id: str
    witness_path: str | None = None
    git_witness: str | None = None
    moved_to: str | None = None
    checked_coverage_hash: str | None = None
    coverage: NameCoverage | None = None


# How a round's own check treated one name in one project (``decide_name``).
CONCLUDED = 'concluded'
UNSTABLE = 'unstable'  # a file being written during the scan could hold the name
HELD_BACK = 'held_back'  # present before, missing now, under a scope that changed in a way that could hide it
AWAITING = 'awaiting'  # the scan started before the memory's text was asserted


def _hidden_by(previous: NameHistory, observation: NameObservation, reference: NamedReference) -> str | None:
    """The first change since the last check that concluded about the row that could hide ``reference`` (one of
    ``HIDING_REASONS``), or None when this check sees, for it, what that check saw.

    Equal scopes need no description; a scope without one proves nothing.
    """
    if previous.coverage_hash is not None and previous.coverage_hash == observation.coverage_hash:
        return None
    if previous.coverage is None or observation.coverage is None:
        return 'scope_unknown'
    return observation.coverage.hidden_by(previous.coverage, reference)


@dataclass(frozen=True, slots=True)
class NameDecision:
    """What one check concluded about one name in one workspace."""

    outcome: str  # CONCLUDED, UNSTABLE, HELD_BACK or AWAITING
    row: NameHistory | None = None  # the row after a CONCLUDED check; otherwise the earlier row stands
    hidden_by: str | None = None  # for HELD_BACK, the first change that could hide the name (HIDING_REASONS)


def decide_name(previous: NameHistory | None, observation: NameObservation, *, asserted_at: float,
                reference: NamedReference) -> NameDecision:
    """What a finished check concludes about one name in one workspace, its earlier row being ``previous``.

    A finished check concludes about every name it can. Found, a name is present.
    Missing, it is absent under the current scope; a name already missing keeps
    the date it went missing whatever changed in what the check can see, and a
    workspace that never held it only confirms the absence. Two cases wait: a
    file being written could hold the name (``UNSTABLE``), or a name present at
    the row's last check is missing under a scope that changed in a way that
    could hide it (``HELD_BACK``, with the change), until a check can compare
    again or sees it. A row already out of view keeps the scope of the check
    before that change, so its loss is proved against what that check saw.

    ``observation`` is a finished check's: whether it found the name, and its
    scope, are known.
    """
    first = None if previous is None else previous.first_seen
    last = None if previous is None else previous.last_seen
    path = None if previous is None else previous.witness_path
    witness = None if previous is None else previous.git_witness
    coverage, description = observation.coverage_hash, observation.coverage
    missing, moved = None, None
    if observation.started_at <= asserted_at:
        return NameDecision(AWAITING)
    if observation.present:
        state = 'present'
        first = observation.started_at if first is None else first
        last = observation.finished_at
        path, witness = observation.witness_path, observation.git_witness
    else:
        earlier = None if previous is None else previous.coverage
        if observation.coverage is not None and observation.coverage.unstable_could_hold(earlier, reference):
            return NameDecision(UNSTABLE)
        # A row a retired failure path marked unknown after a sighting never saw the name go either.
        if previous is not None and (previous.state in ('present', 'out_of_view')
                                     or previous.state == 'unknown' and previous.last_seen is not None):
            if (reason := _hidden_by(previous, observation, reference)) is not None:
                return NameDecision(HELD_BACK, hidden_by=reason)
            missing = observation.finished_at
        else:
            missing = (previous.missing_since if previous is not None and previous.state == 'absent'
                       and previous.missing_since is not None else observation.finished_at)
        state = 'absent'
        moved = observation.moved_to
    return NameDecision(CONCLUDED, NameHistory(
        observation.workspace_id, state, coverage, first, last, missing, observation.started_at,
        observation.finished_at, observation.scan_id, observation.boot_id, path, witness, moved,
        observation.coverage_hash, description))


# How one round decides each name's rows and result. A round builds a complete result from the
# published round before it (its predecessor). For each name it keeps one row per project: decided afresh in
# each project it checked (``decide_name``), carried from the predecessor in an enabled project it could not
# check, and retained for a project no longer enabled. From those rows it works out the name's one result,
# which readers show once live eligibility, acknowledgments and fresh-check rules apply. Which evidence is
# newer follows the order of rounds, never their times: a round's own scans are newer than anything its
# predecessor rests on, and the latest sighting across projects is the one from the latest round. Times only
# date a disappearance and run its 24-hour wait.

# A row's outcome in a round: what that round's own check concluded or why it could not conclude, or why the row
# stands as an earlier round left it (``carried`` for an enabled project the round could not check, ``retained``
# for one no longer enabled).
OUTCOMES = {CONCLUDED: 'concluded', UNSTABLE: 'unstable', HELD_BACK: 'out_of_view', AWAITING: 'awaiting'}
FRESH_OUTCOMES = frozenset(OUTCOMES.values())
CARRIED, RETAINED = 'carried', 'retained'
# A name's result in a round, before live eligibility, acknowledgments and fresh-check rules apply.
RESULT_STATES = ('present', 'gone', 'recently_missing', 'awaiting', 'inconclusive', 'out_of_view', 'not_tracked',
                 'set_aside')
# Doctor counts a name blocked by a file being written in this many published checks in a row.
UNSTABLE_LIMIT = 24


@dataclass(frozen=True, slots=True)
class RoundRow:
    """One name's row in one project, as a round keeps it."""

    history: NameHistory  # state 'present', 'absent', 'out_of_view' or 'unknown' (nothing concluded yet)
    outcome: str  # one of FRESH_OUTCOMES, CARRIED or RETAINED
    reason: str | None = None  # why the name is out of view, from the change that first hid it
    sighting_round: int | None = None  # the round of ``history.last_seen``; None for a converted sighting
    unstable_run: int = 0  # published checks in a row a file being written blocked it, up to UNSTABLE_LIMIT
    files: tuple[str, ...] = ()  # the physical files the check that found the name matched, while present
    # The undo, hold release or arrival in force when the check behind this row's evidence captured the memory;
    # readers show the row's files only while it is the memory's current one.
    release: str | None = None


@dataclass(frozen=True, slots=True)
class NameResult:
    """One name's result in a round, before live eligibility, acknowledgments and fresh-check rules apply.

    A disappearance keeps its ``since`` date and ``disappearance`` identity through any later round that cannot
    show the name, until a check sees it again.
    """

    state: str  # present, gone, recently_missing, awaiting, inconclusive, out_of_view, not_tracked or set_aside
    since: float | None = None  # when the disappearance began
    disappearance: str | None = None  # identifies the latest published sighting before the loss
    # The release in force when the round that decided this result captured the memory; a result carried from an
    # earlier round keeps that round's, and readers show it only while it is the memory's current one.
    release: str | None = None


def disappearance_id(target_key: tuple[str, str, str], row: RoundRow) -> str:
    """An opaque identity for the disappearance following ``row``'s sighting of the name ``target_key`` names
    (record, assertion, name): the round that saw it, or, for a converted sighting, its time."""
    sighting = ['round', row.sighting_round] if row.sighting_round is not None else ['time', row.history.last_seen]
    material = json.dumps([*target_key, *sighting], separators=(',', ':'))
    return hashlib.sha256(material.encode('utf-8')).hexdigest()[:16]


def _sighting_order(row: RoundRow):
    # A round's sighting is newer than any converted one, and sightings in one round are equally recent whatever
    # their times; converted sightings order by their times.
    if row.sighting_round is not None:
        return (True, row.sighting_round, 0.0)
    return (False, 0, row.history.last_seen)


def _first_check(observation: NameObservation, outcome: str) -> NameHistory:
    """A row for a name no check has concluded about yet, recording this check."""
    return NameHistory(observation.workspace_id, 'unknown', None, None, None, None, observation.started_at,
                       observation.finished_at, observation.scan_id, observation.boot_id,
                       checked_coverage_hash=observation.coverage_hash)


def _decide_row(previous: RoundRow | None, observation: NameObservation, *, round_id: int, asserted_at: float,
                reference: NamedReference, release: str | None) -> RoundRow:
    decision = decide_name(None if previous is None else previous.history, observation, asserted_at=asserted_at,
                           reference=reference)
    outcome = OUTCOMES[decision.outcome]
    if decision.outcome == CONCLUDED:
        row = decision.row
        present = row.state == 'present'
        sighting = round_id if present else None if previous is None else previous.sighting_round
        return RoundRow(row, outcome, sighting_round=sighting,
                        files=tuple(sorted(set(observation.file_paths))) if present else (), release=release)
    if previous is None:
        # Nothing concluded about the name yet: the row records this check and, for a file being written, the run.
        return RoundRow(_first_check(observation, outcome), outcome,
                        unstable_run=1 if decision.outcome == UNSTABLE else 0, release=release)
    if decision.outcome == UNSTABLE:
        # The row stands, with the evidence and release behind it; only the run of blocked checks grows.
        return replace(previous, outcome=outcome, unstable_run=min(UNSTABLE_LIMIT, previous.unstable_run + 1))
    if decision.outcome == HELD_BACK:
        # Out of view: the scope before the change stays the anchor, and the first change that hid it the reason;
        # this check's scope and times are recorded as the latest.
        history = replace(previous.history, state='out_of_view', missing_since=None, moved_to=None,
                          checked_start=observation.started_at, checked_finish=observation.finished_at,
                          scan_id=observation.scan_id, boot_id=observation.boot_id,
                          checked_coverage_hash=observation.coverage_hash)
        reason = previous.reason if previous.history.state == 'out_of_view' else decision.hidden_by
        return RoundRow(history, outcome, reason=reason, sighting_round=previous.sighting_round, release=release)
    return replace(previous, outcome=outcome)  # awaiting: the check began before the memory's text was asserted


def decide_rows(previous: dict[str, RoundRow], checks: dict[str, NameObservation | None], *, round_id: int,
                asserted_at: float, reference: NamedReference, release: str | None) -> dict[str, RoundRow]:
    """One name's rows in this round, by project.

    ``previous`` holds the predecessor's rows; ``checks`` each enabled project's admitted observation, or None
    for one the round could not check; ``release`` the one the capture saw, which each row this round decides
    records. A sighting anywhere ends the missing interval and move hint of every row this round concluded about.
    """
    rows = {}
    for workspace_id, row in previous.items():
        if workspace_id not in checks:
            # A project no longer enabled ends the name's run of blocked checks there.
            rows[workspace_id] = replace(row, outcome=RETAINED, unstable_run=0)
        elif checks[workspace_id] is None:
            rows[workspace_id] = replace(row, outcome=CARRIED)
    for workspace_id, observation in checks.items():
        if observation is not None:
            rows[workspace_id] = _decide_row(previous.get(workspace_id), observation, round_id=round_id,
                                             asserted_at=asserted_at, reference=reference, release=release)
    if any(_sighted(row) for row in rows.values()):
        rows = {key: replace(row, history=replace(row.history, missing_since=None, moved_to=None))
                if row.outcome == 'concluded' else row for key, row in rows.items()}
    return rows


def _sighted(row: RoundRow) -> bool:
    """Whether this round's own check found the name: a row it concluded present."""
    return row.outcome == 'concluded' and row.history.state == 'present'


def decide_result(rows: dict[str, RoundRow], previous: NameResult | None, *, enabled, target_key,
                  release: str | None, set_aside: bool = False) -> NameResult:
    """One name's result from its rows in this round (``decide_rows``) and its predecessor's result.

    ``enabled`` holds the projects enabled when the round began; ``set_aside`` says no enabled project's root
    could hold the name. A sighting this round makes it present. Otherwise a disappearance whose latest sighting
    was in a project that left without seeing the name go, or that no enabled project ever held, is not tracked.
    A blocker this round's own checks met comes next: a file being written, a lasting change in what a check sees,
    a check that began before the text. When the only obstacle is a project the round could not check, the
    predecessor's result stands, since an old result can never mature a new flag, with the release it was decided
    under. With every project checked and the name absent from each, it is missing, and gone once the earliest of
    those checks began 24 hours after the disappearance. A result this round decides records ``release``, the
    one its capture saw.
    """
    carried = previous if previous is not None and previous.state != 'present' else None
    episode = {'release': release} if carried is None else {
        'since': carried.since, 'disappearance': carried.disappearance, 'release': release}
    if set_aside:
        return NameResult('set_aside', **episode)
    if not enabled:
        return NameResult('not_tracked', **episode)
    fresh = [row for key, row in rows.items() if key in enabled and row.outcome in FRESH_OUTCOMES]
    if any(_sighted(row) for row in fresh):
        return NameResult('present', release=release)
    sighted = [row for row in rows.values() if row.history.last_seen is not None]
    if sighted:
        latest = max(map(_sighting_order, sighted))
        left = [row for key, row in rows.items() if key not in enabled and row.history.last_seen is not None
                and _sighting_order(row) == latest]
        # A project that held the latest sighting and left without a check confirming the loss saw no loss, and
        # with no enabled project holding the name, no running check can see it go.
        if any(row.history.state != 'absent' for row in left) or not any(
                key in enabled for key, row in rows.items() if row.history.last_seen is not None):
            return NameResult('not_tracked', **episode)
    outcomes = {row.outcome for row in fresh}
    for outcome, state in (('unstable', 'inconclusive'), ('out_of_view', 'out_of_view'), ('awaiting', 'awaiting')):
        if outcome in outcomes:
            return NameResult(state, **episode)
    if len(fresh) < len(enabled):
        # Only a project the round could not check stands in the way.
        return previous if previous is not None else NameResult('awaiting', release=release)
    if not sighted:
        return NameResult('not_tracked', release=release)
    holder = max(sighted, key=_sighting_order)
    identity = disappearance_id(target_key, holder)
    if carried is not None and carried.disappearance == identity and carried.since is not None:
        since = carried.since
    else:
        since = max(max(row.history.checked_finish for row in fresh),
                    max(row.history.last_seen for row in sighted))
    # Gone once the earliest of the checks confirming the loss began a day after it.
    start = min(row.history.checked_start for row in fresh)
    state = 'gone' if start >= since + ABSENCE_SECONDS else 'recently_missing'
    return NameResult(state, since=since, disappearance=identity, release=release)


@dataclass(frozen=True, slots=True)
class NameReview:
    """A reader's acknowledgment that one disappearance leaves a memory valid.

    ``disappearance`` names it by identity: the name's latest published
    sighting before it went missing. Only seeing the name again changes it, so
    a later disappearance is new, while a failed or narrower check, or a
    project added or removed, leaves it alone.
    """

    disappearance: str
    reason: str
    reviewed_at: float
    client: str | None
    model: str | None


__all__ = ['ABSENCE_SECONDS', 'AWAITING', 'CARRIED', 'CONCLUDED', 'FRESH_OUTCOMES', 'HELD_BACK', 'NameDecision',
           'NameHistory', 'NameObservation', 'NameResult', 'NameReview', 'OUTCOMES', 'RESULT_STATES', 'RETAINED',
           'RoundRow', 'UNSTABLE', 'UNSTABLE_LIMIT', 'decide_name', 'decide_result', 'decide_rows',
           'disappearance_id']
