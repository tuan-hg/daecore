"""What a check concludes about one written file name in each project, without storage or I/O."""
from __future__ import annotations

from dataclasses import dataclass, replace

from daecore.name_coverage import NameCoverage
from daecore.named_references import NamedReference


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
HELD_BACK = 'out_of_view'  # present before, missing now, under a scope that changed in a way that could hide it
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
    if observation.started_at <= asserted_at:
        return NameDecision(AWAITING)
    if observation.present:
        return NameDecision(CONCLUDED, _present(previous, observation))
    if _being_written(previous, observation, reference):
        return NameDecision(UNSTABLE)
    missing_since = observation.finished_at
    if _last_saw_it(previous):
        if (reason := _hidden_by(previous, observation, reference)) is not None:
            return NameDecision(HELD_BACK, hidden_by=reason)
    elif previous is not None and previous.state == 'absent' and previous.missing_since is not None:
        missing_since = previous.missing_since
    return NameDecision(CONCLUDED, _absent(previous, observation, missing_since))


def _being_written(previous: NameHistory | None, observation: NameObservation, reference: NamedReference) -> bool:
    """Whether a file being written during the check could hold the name unseen."""
    if observation.coverage is None:
        return False
    return observation.coverage.unstable_could_hold(None if previous is None else previous.coverage, reference)


def _last_saw_it(previous: NameHistory | None) -> bool:
    """Whether no check has seen the name go since the row's latest sighting."""
    if previous is None:
        return False
    # A row a retired failure path marked unknown after a sighting never saw the name go either.
    return previous.state in ('present', 'out_of_view') or previous.state == 'unknown' and previous.last_seen is not None


def _present(previous: NameHistory | None, observation: NameObservation) -> NameHistory:
    first = None if previous is None else previous.first_seen
    return _concluded(observation, 'present', first_seen=observation.started_at if first is None else first,
                      last_seen=observation.finished_at, witness_path=observation.witness_path,
                      git_witness=observation.git_witness)


def _absent(previous: NameHistory | None, observation: NameObservation, missing_since: float) -> NameHistory:
    sighting = dict.fromkeys(('first_seen', 'last_seen', 'witness_path', 'git_witness'))
    if previous is not None:
        sighting = {name: getattr(previous, name) for name in sighting}
    return _concluded(observation, 'absent', missing_since=missing_since, moved_to=observation.moved_to, **sighting)


def _concluded(observation: NameObservation, state: str, *, first_seen, last_seen, missing_since=None,
               **evidence) -> NameHistory:
    return NameHistory(observation.workspace_id, state, observation.coverage_hash, first_seen, last_seen, missing_since,
                       observation.started_at, observation.finished_at, observation.scan_id, observation.boot_id,
                       checked_coverage_hash=observation.coverage_hash, coverage=observation.coverage, **evidence)


# How one round decides each name's rows and result. A round builds a complete result from the
# published round before it (its predecessor). For each name it keeps one row per project: decided afresh in
# each project it checked (``decide_name``), carried from the predecessor in an enabled project it could not
# check, and retained for a project no longer enabled. From those rows it works out the name's one result
# (``results``), which readers show once live eligibility, acknowledgments and fresh-check rules apply. Which evidence is
# newer follows the order of rounds, never their times: a round's own scans are newer than anything its
# predecessor rests on, and the latest sighting across projects is the one from the latest round. Times only
# date a disappearance and run its 24-hour wait.

# A row's outcome in a round: what that round's own check concluded or why it could not conclude, or why the row
# stands as an earlier round left it (``carried`` for an enabled project the round could not check, ``retained``
# for one no longer enabled).
FRESH_OUTCOMES = frozenset({CONCLUDED, UNSTABLE, HELD_BACK, AWAITING})
CARRIED, RETAINED = 'carried', 'retained'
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


def _first_check(observation: NameObservation) -> NameHistory:
    """A row for a name no check has concluded about yet, recording this check."""
    return NameHistory(observation.workspace_id, 'unknown', None, None, None, None, observation.started_at,
                       observation.finished_at, observation.scan_id, observation.boot_id,
                       checked_coverage_hash=observation.coverage_hash)


def _decide_row(previous: RoundRow | None, observation: NameObservation, *, round_id: int, asserted_at: float,
                reference: NamedReference, release: str | None) -> RoundRow:
    decision = decide_name(None if previous is None else previous.history, observation, asserted_at=asserted_at,
                           reference=reference)
    outcome = decision.outcome
    if outcome == CONCLUDED:
        row = decision.row
        present = row.state == 'present'
        sighting = round_id if present else None if previous is None else previous.sighting_round
        return RoundRow(row, outcome, sighting_round=sighting,
                        files=tuple(sorted(set(observation.file_paths))) if present else (), release=release)
    if previous is None:
        # Nothing concluded about the name yet: the row records this check and, for a file being written, the run.
        return RoundRow(_first_check(observation), outcome, unstable_run=int(outcome == UNSTABLE), release=release)
    if outcome == UNSTABLE:
        # The row stands, with the evidence and release behind it; only the run of blocked checks grows.
        return replace(previous, outcome=outcome, unstable_run=min(UNSTABLE_LIMIT, previous.unstable_run + 1))
    if outcome == HELD_BACK:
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
    rows = dict(_standing(previous, checks))
    for workspace_id, observation in checks.items():
        if observation is not None:
            rows[workspace_id] = _decide_row(previous.get(workspace_id), observation, round_id=round_id,
                                             asserted_at=asserted_at, reference=reference, release=release)
    if any(map(sighted, rows.values())):
        rows = {key: replace(row, history=replace(row.history, missing_since=None, moved_to=None))
                if row.outcome == CONCLUDED else row for key, row in rows.items()}
    return rows


def _standing(previous: dict[str, RoundRow], checks):
    """The earlier rows this round leaves as they are: it could not check their project, or that is no longer enabled."""
    for workspace_id, row in previous.items():
        if workspace_id not in checks:
            # A project no longer enabled ends the name's run of blocked checks there.
            yield workspace_id, replace(row, outcome=RETAINED, unstable_run=0)
        elif checks[workspace_id] is None:
            yield workspace_id, replace(row, outcome=CARRIED)


def sighted(row: RoundRow) -> bool:
    """Whether this round's own check found the name: a row it concluded present."""
    return row.outcome == CONCLUDED and row.history.state == 'present'


__all__ = ['AWAITING', 'CARRIED', 'CONCLUDED', 'FRESH_OUTCOMES', 'HELD_BACK', 'RETAINED', 'UNSTABLE', 'UNSTABLE_LIMIT',
           'NameDecision', 'NameHistory', 'NameObservation', 'RoundRow', 'decide_name', 'decide_rows', 'sighted']
