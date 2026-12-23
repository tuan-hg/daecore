"""One written file name's result in a round, from its rows in every project, without storage or I/O."""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, replace

from daecore.memory.code_references.rows import (
    AWAITING,
    FRESH_OUTCOMES,
    HELD_BACK,
    UNSTABLE,
    RoundRow,
    sighted,
)

ABSENCE_SECONDS = 24 * 60 * 60
# A name's result in a round, before live eligibility, acknowledgments and fresh-check rules apply.
RESULT_STATES = ('present', 'gone', 'recently_missing', 'awaiting', 'inconclusive', 'out_of_view', 'not_tracked',
                 'set_aside')
# What a blocker this round's own checks met makes of the result, the first that applies.
_BLOCKED = ((UNSTABLE, 'inconclusive'), (HELD_BACK, 'out_of_view'), (AWAITING, 'awaiting'))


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
    fresh = [row for key, row in rows.items() if key in enabled and row.outcome in FRESH_OUTCOMES]
    held = {key: row for key, row in rows.items() if row.history.last_seen is not None}
    # Any disappearance the name already had; one that was present has none.
    lost = NameResult('present') if previous is None else previous
    if set_aside:
        return replace(lost, state='set_aside', release=release)
    if any(map(sighted, fresh)):
        return NameResult('present', release=release)
    if (state := _unsettled(fresh, held, enabled)) is not None:
        return replace(lost, state=state, release=release)
    if len(fresh) < len(enabled):
        # Only a project the round could not check stands in the way.
        return previous or NameResult('awaiting', release=release)
    if not held:
        return NameResult('not_tracked', release=release)
    return _missing(fresh, held.values(), lost, disappearance_id(target_key, max(held.values(), key=_sighting_order)),
                    release)


def _unsettled(fresh: list[RoundRow], held: dict[str, RoundRow], enabled) -> str | None:
    """The state of a name this round neither saw nor can call missing, or None when no check stands in the way."""
    if not enabled or _went_unseen(held, enabled):
        return 'not_tracked'
    outcomes = {row.outcome for row in fresh}
    return next((state for outcome, state in _BLOCKED if outcome in outcomes), None)


def _went_unseen(held: dict[str, RoundRow], enabled) -> bool:
    """Whether no running check can see the name go, ``held`` being the rows of every project that ever held it: a
    project with the latest sighting left without a check confirming the loss, or no enabled project held it."""
    left = [row for key, row in held.items() if key not in enabled]
    if len(left) == len(held):
        return bool(held)
    latest = max(map(_sighting_order, held.values()))
    return any(row.history.state != 'absent' and _sighting_order(row) == latest for row in left)


def _missing(fresh, held, lost: NameResult, disappearance: str, release: str | None) -> NameResult:
    """The result of a name every enabled project's check found absent, once some project held it."""
    since = lost.since if lost.disappearance == disappearance else None
    if since is None:
        since = max(max(row.history.checked_finish for row in fresh), max(row.history.last_seen for row in held))
    # Gone once the earliest of the checks confirming the loss began a day after it.
    start = min(row.history.checked_start for row in fresh)
    state = 'gone' if start >= since + ABSENCE_SECONDS else 'recently_missing'
    return NameResult(state, since=since, disappearance=disappearance, release=release)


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


__all__ = ['ABSENCE_SECONDS', 'RESULT_STATES', 'NameResult', 'NameReview', 'decide_result', 'disappearance_id']
