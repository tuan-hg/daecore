"""Derive an owned memory's tier and attention from its events and recorded undos.

Only authored memory has lifecycle state. Every owned
revision carries an effective tier that policy alone decides and an attention
state derived from typed lifecycle events and exact deadlines. Nothing here is
a score: strength, half-life, decay, demotion thresholds, and population caps
do not exist.

The single derivation is :func:`derive_lifecycle` — a chronological walk over
one revision's typed events, excluding assertion credit withdrawn by a recorded undo. Every writer that appends a lifecycle-relevant
event recomputes the state through it and materializes the result onto the
record (``dormant_at``, ``auto_long_until``,
``dormancy_basis_event_id``); readers derive attention and effective tier by
comparing those materialized deadlines with the current clock. Materialized
fields are projections of this function and can always be revalidated against
the events and correction decisions.

Exact rules (``owned-lifecycle``):

- short becomes dormant 30 days after the latest qualifying event; long after
  180 days. ``dormant_at`` is the exact instant dormancy takes (or took)
  effect; attention is ``active`` while ``now < dormant_at``.
- current qualifying events: revision creation; arrival on this installation
  through a continuity transfer; a completed response returning
  the exact revision at final rank 1-10, at least 24 hours after its last credit;
  or a reaffirmation or readoption that grants credit. Each resets the
  dormancy anchor, including on a dormant
  revision, which thereby becomes active again. An annotation is additive
  context only and never changes lifecycle state.
- an auto revision promotes to long after credited top-ten deliveries on
  two distinct UTC days inside one unbroken active period. Every qualifying
  event restarts the dormancy clock, so the count keeps accruing while the
  revision stays active; going dormant clears it, and a dormant revision
  revived by any qualifying event returns as short with a fresh count even
  when it had been long. Promotion sets ``auto_long_until`` one year after
  the latest credited delivery; every later credited delivery renews it. On
  expiry the tier returns to short and attention is recomputed under the
  short rule.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, timedelta
from enum import Enum
from typing import TYPE_CHECKING

from daecore.memory.records.contracts import (
    MemoryEventType,
    latest_arrival_index,
)
from daecore.memory.records.correction_history.undone_effects import UndoneEffects

if TYPE_CHECKING:
    from daecore.memory.records.schema import MemoryEvent

LIFECYCLE_POLICY_ID = 'owned-lifecycle'

SHORT_DORMANCY = timedelta(days=30)
LONG_DORMANCY = timedelta(days=180)
AUTO_LONG_RENEWAL = timedelta(days=365)
# Credited returns on two distinct UTC days inside one unbroken active
# period promote an auto revision. The period is the dormancy clock itself:
# every qualifying event restarts it, so no separate window constant exists.
AUTO_PROMOTION_DISTINCT_DATES = 2
# Only written returns at final visible rank 1..10 earn lifecycle
# credit; lower ranks remain query-history evidence without credit.
LIFECYCLE_CREDIT_RANK_MAX = 10
# The `RETURNED` event metadata key carrying that rank. Named once because
# the writer lives in ``memory/writes.py`` and the reader lives in this derivation: a
# silent disagreement between them does not fail, it just makes every delivery
# non-qualifying, so credit quietly stops existing.
RETURN_RANK_METADATA_KEY = 'rank'
# The database produces these outcomes; the writer and transport recorder
# use the same vocabulary for atomic commit and duplicate detection.
OUTCOME_COMMITTED = 'committed'
OUTCOME_DUPLICATE = 'duplicate'
RETURN_CREDIT_MIN_GAP = timedelta(hours=24)


class MemoryTier(str, Enum):
    """Effective durable-usefulness tier of one owned revision."""

    SHORT = 'short'
    LONG = 'long'


class TierMode(str, Enum):
    """The stored tier-mode column's one value.

    Store format 16 keeps the column, which also marks owned memory: mirrored
    records leave it empty. Manual tier pins were removed on 2026-10-13, so
    policy alone decides the tier; the next store format drops the column.
    """

    AUTO = 'auto'


class Attention(str, Enum):
    """Derived attention state of one owned revision."""

    ACTIVE = 'active'
    DORMANT = 'dormant'


def tier_for_mode(mode: TierMode | str, *, auto_long: bool) -> MemoryTier:
    """Effective tier of a stored revision given its promotion state."""
    TierMode(mode)  # A stored value this build cannot interpret is refused.
    return MemoryTier.LONG if auto_long else MemoryTier.SHORT


def dormancy_deadline(tier: MemoryTier) -> timedelta:
    return LONG_DORMANCY if tier is MemoryTier.LONG else SHORT_DORMANCY


@dataclass(frozen=True)
class LifecycleState:
    """One revision's derived lifecycle state at a specific instant."""

    effective_tier: MemoryTier
    attention: Attention
    # The exact instant dormancy takes (or took) effect for the current
    # anchor/tier trajectory. Attention is active while ``now < dormant_at``;
    # a past value means the revision is dormant since then.
    dormant_at: datetime
    auto_long_until: datetime | None
    dormancy_basis_event_id: str | None
    dormancy_basis_event_type: str
    dormancy_basis_event_at: datetime
    policy_id: str = LIFECYCLE_POLICY_ID
    # Use evidence. Recall renders the credited top-ten deliveries over the
    # revision's whole life and the latest credited instant; inspection adds
    # the distinct credited days in the current active period, the count the
    # promotion rule reads. Labels only; nothing ranks on them.
    credited_deliveries: int = 0
    active_period_credited_days: int = 0
    last_credited_at: datetime | None = None


def is_qualifying_event(event: MemoryEvent) -> bool:
    """Whether ``event`` resets the dormancy timer under this policy."""

    kind = event.event_type
    if kind in {MemoryEventType.CREATED, MemoryEventType.ARRIVED}:
        return event.metadata.get('lifecycle_credit') is not False
    if kind in {MemoryEventType.REAFFIRMED, MemoryEventType.READOPTED}:
        from daecore.memory.records.contracts import assertion_credit

        return assertion_credit(event.metadata)
    if kind is MemoryEventType.RETURNED:
        return _is_credited_return(event)
    return False


def _is_credited_return(event: MemoryEvent) -> bool:
    """An exact revision returned in a written response at final rank 1-10."""
    rank = event.metadata.get(RETURN_RANK_METADATA_KEY)
    # `type(...) is int`, not `isinstance`: bool subclasses int, so an
    # `isinstance` check accepts `rank: true` and `True <= 10` is satisfied —
    # a hand-written event with no real rank would mint credit through the
    # very re-check that exists to stop it. JSON `true` decodes to `True`,
    # so this survives a round trip through the ledger.
    if type(rank) is not int or not 1 <= rank <= LIFECYCLE_CREDIT_RANK_MAX:
        return False
    response_id = event.metadata.get('response_id')
    return isinstance(response_id, str) and bool(response_id.strip())


def return_credit_due(last_credited_at: datetime | None, at: datetime) -> bool:
    return last_credited_at is None or at - last_credited_at >= RETURN_CREDIT_MIN_GAP


def _dormancy_instant(anchor: datetime, *, auto_long_until: datetime | None) -> datetime:
    """Project the instant an ACTIVE revision becomes dormant.

    The projection is piecewise because an auto-long segment can expire to
    short before the long deadline is reached; the clock runs from ``anchor``.
    """
    if auto_long_until is not None and auto_long_until > anchor:
        # Auto-long segment [anchor, auto_long_until), then short.
        long_instant = anchor + LONG_DORMANCY
        if long_instant < auto_long_until:
            return long_instant
        return max(auto_long_until, anchor + SHORT_DORMANCY)
    return anchor + SHORT_DORMANCY


def derive_lifecycle(
    *,
    created_at: datetime,
    events: list[MemoryEvent],
    undone: UndoneEffects,
    now: datetime,
) -> LifecycleState:
    """Derive one revision's lifecycle, excluding assertions undone by ``now``.

    ``events`` are this revision's own events (subject ``record_id`` equals
    the revision id), in durable append order so receipt boundaries survive
    changes of clock. Within the local period, timestamps govern ordering.
    Creation is itself the first
    qualifying anchor even when no ``CREATED`` event row survives, so a
    migrated revision with sparse history still derives a defined state.
    """

    canceled = undone.assertions(events, at=now)
    receipt_index = latest_arrival_index(events, at=now)
    receipt = events[receipt_index] if receipt_index is not None else None
    local_events = events[receipt_index:] if receipt_index is not None else events
    local_floor = receipt.created_at if receipt is not None else created_at
    # This installation's history starts at receipt. Earlier source events must
    # not reapply when their ahead-of-clock timestamps eventually pass here.
    # The state AT ``now`` derives only from events that have happened by
    # ``now``; a later event is a different instant's state.
    ordered = sorted(
        (
            event
            for event in local_events
            if event.created_at is not None and event.created_at <= now and event.event_id not in canceled
        ),
        key=lambda event: (event.created_at, event.event_type.value),
    )

    anchor_at = created_at
    anchor_id: str | None = None
    anchor_type = MemoryEventType.CREATED.value
    promoted = False
    long_until: datetime | None = None
    period_days: set[date] = set()
    credited = 0
    last_credited_at: datetime | None = None
    dormant_at = _dormancy_instant(anchor_at, auto_long_until=None)

    def _expire_auto_long(up_to: datetime) -> None:
        nonlocal promoted, long_until, period_days
        if promoted and long_until is not None and long_until <= up_to:
            promoted = False
            long_until = None
            period_days = set()

    for event in ordered:
        at = event.created_at
        # Receipt is already the local floor; earlier foreign events were
        # excluded before ordering this installation's changes.
        if at < local_floor:
            at = local_floor
        # A renewal window that lapsed before this event demotes first, so a
        # later delivery starts fresh promotion evidence instead of renewing.
        _expire_auto_long(at)

        if not is_qualifying_event(event):
            continue
        if event.event_type is MemoryEventType.RETURNED and not return_credit_due(last_credited_at, at):
            continue

        # Qualifying: new anchor; a dormant revision becomes active again.
        # Dormancy is also the reset for promotion evidence: a revision that
        # went dormant before this event returns as short with a fresh count,
        # whatever tier it held. `dormant_at` is still the deadline projected
        # from the previous anchor at this point in the walk.
        if at >= dormant_at:
            promoted = False
            long_until = None
            period_days = set()
        anchor_at = at
        anchor_id = event.event_id
        anchor_type = event.event_type.value
        if (
            event.event_type is MemoryEventType.RETURNED
            and _is_credited_return(event)
        ):
            credited += 1
            last_credited_at = at
            period_days.add(at.date())
            if promoted:
                long_until = at + AUTO_LONG_RENEWAL
            elif len(period_days) >= AUTO_PROMOTION_DISTINCT_DATES:
                promoted = True
                long_until = at + AUTO_LONG_RENEWAL
        dormant_at = _dormancy_instant(anchor_at, auto_long_until=long_until if promoted else None)

    _expire_auto_long(now)

    auto_long_now = (
        promoted and long_until is not None and now < long_until
    )
    effective = MemoryTier.LONG if auto_long_now else MemoryTier.SHORT
    attention = Attention.ACTIVE if now < dormant_at else Attention.DORMANT
    return LifecycleState(
        effective_tier=effective,
        attention=attention,
        dormant_at=dormant_at,
        auto_long_until=long_until if promoted else None,
        dormancy_basis_event_id=anchor_id,
        dormancy_basis_event_type=anchor_type,
        dormancy_basis_event_at=anchor_at,
        credited_deliveries=credited,
        # A dormant revision has no open active period: the count it built
        # is spent, and the event that revives it starts a new one at day one.
        active_period_credited_days=(
            len(period_days) if attention is Attention.ACTIVE else 0
        ),
        last_credited_at=last_credited_at,
    )


LIFECYCLE_RECORD_FIELDS = (
    'dormant_at', 'auto_long_until', 'dormancy_basis_event_id',
    'dormancy_basis_event_type', 'dormancy_basis_event_at', 'lifecycle_policy_id',
)
"""Record fields owned by lifecycle materialization."""


def stamp_lifecycle(record, state: LifecycleState) -> None:
    """Stamp one derived state onto an owned record in place.

    Shared by the writers' materialization and by read paths that must judge
    and label a record from one derivation, so an eligibility gate and a
    rendered label can never disagree about the same record. Mirrored
    records carry no lifecycle and are left untouched.
    """
    if not record.is_owned:
        return
    for field in LIFECYCLE_RECORD_FIELDS:
        setattr(record, field, getattr(state, 'policy_id' if field == 'lifecycle_policy_id' else field))


def materialize_lifecycle(record, *, events: list, undone: UndoneEffects, now: datetime) -> None:
    """Stamp one owned record's derived lifecycle state in place.

    The single materialization helper every lifecycle writer shares, so the
    stored projections always equal what :func:`derive_lifecycle` computes
    from the same events. ``events`` are the revision's OWN events including
    any not yet committed.
    """
    if not record.is_owned:
        return
    stamp_lifecycle(
        record,
        derive_lifecycle(created_at=record.created_at, events=events, undone=undone, now=now),
    )


__all__ = [
    'AUTO_LONG_RENEWAL',
    'AUTO_PROMOTION_DISTINCT_DATES',
    'Attention',
    'RETURN_RANK_METADATA_KEY',
    'LIFECYCLE_CREDIT_RANK_MAX',
    'LIFECYCLE_POLICY_ID',
    'LIFECYCLE_RECORD_FIELDS',
    'LONG_DORMANCY',
    'LifecycleState',
    'MemoryTier',
    'SHORT_DORMANCY',
    'TierMode',
    'derive_lifecycle',
    'dormancy_deadline',
    'is_qualifying_event',
    'materialize_lifecycle',
    'stamp_lifecycle',
    'tier_for_mode',
]
