"""Owned-memory lifecycle: one pure, event-derived tier/attention model.

Only Daecore-owned memory (authored, derived) has lifecycle state. Every owned
revision carries two orthogonal axes: ``tier_mode`` (whether policy or an
explicit pin owns the tier) and an attention state derived from typed
lifecycle events and exact deadlines. Nothing here is a score: strength,
half-life, decay, demotion thresholds, and population caps do not exist.

The single derivation is :func:`derive_lifecycle` — a chronological walk over
one revision's typed events. Every writer that appends a lifecycle-relevant
event recomputes the state through it and materializes the result onto the
record (``tier_mode``, ``dormant_at``, ``auto_long_until``,
``dormancy_basis_event_id``); readers derive attention and effective tier by
comparing those materialized deadlines with the current clock. Materialized
fields are projections of this function and can always be revalidated against
the authoritative events.

Exact rules (``owned-lifecycle.v1``):

- short becomes dormant 30 days after the latest qualifying event; long after
  180 days. ``dormant_at`` is the exact instant dormancy takes (or took)
  effect; attention is ``active`` while ``now < dormant_at``.
- qualifying events: revision creation; receipt-backed delivery of the exact
  revision at final rank 1-5; an explicit grounded/confirmed annotation or
  validated assessment; exact-duplicate reaffirmation through ``remember``;
  explicit revival. Each resets the dormancy anchor — including on a dormant
  revision, which thereby becomes active again.
- an auto revision promotes to long after receipt-backed top-five delivery on
  three distinct UTC dates inside a rolling 30-day window (at most one
  qualifying delivery per UTC date counts toward that rule). Promotion sets
  ``auto_long_until`` one year after the latest qualifying delivery; every
  later receipt-backed top-five delivery renews it. On expiry the tier
  returns to short and attention is recomputed under the short rule.
- explicit short never auto-promotes; explicit long never auto-demotes;
  promotion evidence keeps accruing during a pin, and returning to auto
  recomputes from the retained evidence.
- changing tier never revives a dormant revision: while dormant, a tier-mode
  change is recorded but the dormancy instant stays where it was. While
  active, a tier-mode change recomputes the deadline immediately and may make
  the revision dormant at the change instant.
- a retained ``DORMANCY`` event latches dormancy at its recorded instant. The
  current runtime never writes one — dormancy is derived, not swept — but the
  retired decay/budget sweeps did, and honoring the retained typed event is
  exactly how a legacy-dormant revision remains dormant through the cutover
  without any migration-only state. A later qualifying event clears the latch.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, timedelta
from enum import Enum
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from daecore.memory.schema import MemoryEvent

LIFECYCLE_POLICY_ID = 'owned-lifecycle.v1'

SHORT_DORMANCY = timedelta(days=30)
LONG_DORMANCY = timedelta(days=180)
AUTO_LONG_RENEWAL = timedelta(days=365)
# Three distinct UTC dates fitting inside one 30-day window: the first and
# third counted dates differ by at most 29 days.
AUTO_PROMOTION_DISTINCT_DATES = 3
AUTO_PROMOTION_WINDOW_DAYS = 30
# Only receipt-backed delivery at final visible rank 1..5 earns lifecycle
# credit; lower ranks remain query-history evidence without credit.
LIFECYCLE_CREDIT_RANK_MAX = 5
# The `DELIVERED` event metadata key carrying that rank. Named once because
# the writer lives in the engine and the reader lives in this derivation: a
# silent disagreement between them does not fail, it just makes every delivery
# non-qualifying, so credit quietly stops existing.
DELIVERY_RANK_METADATA_KEY = 'rank'

# Settlement outcomes, named once for the same reason. The STORE produces
# these (the backend commits or detects a replay) and both the engine and the
# server acknowledgement path branch on them. They previously existed twice:
# as constants in `server/delivery.py` that nothing imported, and as bare
# literals at the sites that actually decide credit — so renaming either side
# would have silently stopped crediting rather than failing.
OUTCOME_COMMITTED = 'committed'
OUTCOME_DUPLICATE = 'duplicate'

# Annotation classes whose explicit assessment resets the dormancy timer.
QUALIFYING_ANNOTATION_CLASSES = frozenset({'grounded', 'confirmed'})


class MemoryTier(str, Enum):
    """Effective durable-usefulness tier of one owned revision."""

    SHORT = 'short'
    LONG = 'long'


class TierMode(str, Enum):
    """Whether policy or an explicit pin owns a revision's tier."""

    AUTO = 'auto'
    PINNED_SHORT = 'pinned_short'
    PINNED_LONG = 'pinned_long'


class Attention(str, Enum):
    """Derived attention state of one owned revision."""

    ACTIVE = 'active'
    DORMANT = 'dormant'


def _tier_mode_or_default(raw: object, default: TierMode | None) -> TierMode | None:
    """Parse a ledger `tier_mode` value, or return ``default`` if unknown.

    Derivation reads modes out of stored event metadata, which is data this
    build did not necessarily write. Raising on an unrecognized value would
    turn one bad or newer row into a permanent failure of every lifecycle
    write on that record, so an unparseable mode is ignored rather than fatal.
    """
    try:
        return TierMode(str(raw))
    except ValueError:
        return default


def tier_for_mode(mode: TierMode | str, *, auto_long: bool) -> MemoryTier:
    """Effective tier under ``mode`` given the auto-promotion state."""
    resolved = TierMode(mode)
    if resolved is TierMode.PINNED_SHORT:
        return MemoryTier.SHORT
    if resolved is TierMode.PINNED_LONG:
        return MemoryTier.LONG
    return MemoryTier.LONG if auto_long else MemoryTier.SHORT


def dormancy_deadline(tier: MemoryTier) -> timedelta:
    return LONG_DORMANCY if tier is MemoryTier.LONG else SHORT_DORMANCY


@dataclass(frozen=True)
class LifecycleState:
    """One revision's derived lifecycle state at a specific instant."""

    tier_mode: TierMode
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


def is_qualifying_event(event: MemoryEvent) -> bool:
    """Whether ``event`` resets the dormancy timer under this policy."""
    from daecore.memory.schema import MemoryEventType

    kind = event.event_type
    if kind in {
        MemoryEventType.CREATED,
        MemoryEventType.REAFFIRMED,
        MemoryEventType.REVIVED,
        MemoryEventType.VALIDATED,
    }:
        return True
    if kind is MemoryEventType.DELIVERED:
        return _is_credit_delivery(event)
    if kind is MemoryEventType.ANNOTATED:
        return (
            str(event.metadata.get('annotation_class') or '')
            in QUALIFYING_ANNOTATION_CLASSES
        )
    return False


def _is_credit_delivery(event: MemoryEvent) -> bool:
    """A receipt-backed delivery of this exact revision at final rank 1-5.

    The delivery writer only records ``DELIVERED`` events at the trusted
    acknowledgement boundary, but the derivation re-checks the receipt and
    rank so a hand-written event without proof can never mint credit.
    """
    rank = event.metadata.get(DELIVERY_RANK_METADATA_KEY)
    # `type(...) is int`, not `isinstance`: bool subclasses int, so an
    # `isinstance` check accepts `rank: true` and `True <= 5` is satisfied —
    # a hand-written event with no real rank would mint credit through the
    # very re-check that exists to stop it. JSON `true` decodes to `True`,
    # so this survives a round trip through the ledger.
    if type(rank) is not int or not 1 <= rank <= LIFECYCLE_CREDIT_RANK_MAX:
        return False
    receipt_id = event.metadata.get('receipt_id')
    return isinstance(receipt_id, str) and bool(receipt_id.strip())


def _dormancy_instant(
    anchor: datetime,
    *,
    mode: TierMode,
    auto_long_until: datetime | None,
    from_time: datetime,
) -> datetime:
    """Project the instant an ACTIVE revision becomes dormant.

    ``from_time`` is when the current tier trajectory starts applying (the
    anchor itself, or a later tier-mode change instant). The projection is
    piecewise because an auto-long segment can expire to short before the
    long deadline is reached; the deadline clock always runs from ``anchor``.
    """
    if mode is TierMode.PINNED_SHORT:
        return max(from_time, anchor + SHORT_DORMANCY)
    if mode is TierMode.PINNED_LONG:
        return max(from_time, anchor + LONG_DORMANCY)
    if auto_long_until is not None and auto_long_until > from_time:
        # Auto-long segment [from_time, auto_long_until), then short.
        long_instant = max(from_time, anchor + LONG_DORMANCY)
        if long_instant < auto_long_until:
            return long_instant
        return max(auto_long_until, anchor + SHORT_DORMANCY)
    return max(from_time, anchor + SHORT_DORMANCY)


def derive_lifecycle(
    *,
    created_at: datetime,
    events: list[MemoryEvent],
    now: datetime,
) -> LifecycleState:
    """Derive one revision's lifecycle state from its typed event history.

    ``events`` are this revision's own events (subject ``record_id`` equals
    the revision id); order is normalized here. Creation is itself the first
    qualifying anchor even when no ``CREATED`` event row survives, so a
    migrated revision with sparse history still derives a defined state.
    The initial tier mode comes from the ``CREATED`` event's
    ``metadata['tier_mode']`` when present, otherwise ``auto`` — exactly the
    migration default.
    """
    from daecore.memory.schema import MemoryEventType

    # The state AT ``now`` derives only from events that have happened by
    # ``now``; a later event is a different instant's state.
    ordered = sorted(
        (
            event
            for event in events
            if event.created_at is not None and event.created_at <= now
        ),
        key=lambda event: (event.created_at, event.event_type.value),
    )

    mode = TierMode.AUTO
    for event in ordered:
        if event.event_type is MemoryEventType.CREATED:
            raw = event.metadata.get('tier_mode')
            if raw is not None:
                # An unrecognized value falls back to the default rather than
                # raising. A store written by a build that knows a pin mode
                # this one does not — or a ledger with one bad row — must not
                # make EVERY later lifecycle write on that record raise
                # (settle_delivery, set_tier_mode, annotation, revival all
                # route through here).
                mode = _tier_mode_or_default(raw, mode)
            break

    anchor_at = created_at
    anchor_id: str | None = None
    anchor_type = MemoryEventType.CREATED.value
    promoted = False
    long_until: datetime | None = None
    window_dates: list[date] = []
    dormant_at = _dormancy_instant(
        anchor_at, mode=mode, auto_long_until=None, from_time=anchor_at,
    )

    def _expire_auto_long(up_to: datetime) -> None:
        nonlocal promoted, long_until, window_dates
        if promoted and long_until is not None and long_until <= up_to:
            promoted = False
            long_until = None
            window_dates = []

    for event in ordered:
        at = event.created_at
        if at < created_at:
            at = created_at
        # A renewal window that lapsed before this event demotes first, so a
        # later delivery starts fresh promotion evidence instead of renewing.
        _expire_auto_long(at)

        if event.event_type is MemoryEventType.TIER_MODE_CHANGED:
            raw = event.metadata.get('tier_mode')
            if raw is None:
                continue
            new_mode = _tier_mode_or_default(raw, None)
            # Unparseable: leave the trajectory on the last mode this build
            # understands instead of raising mid-derivation.
            if new_mode is None or new_mode is mode:
                continue
            mode = new_mode
            if at < dormant_at:
                # Active: the new trajectory applies immediately from the
                # change instant. A shorter deadline already in the past makes
                # the revision dormant AT the change; a longer one extends it.
                dormant_at = _dormancy_instant(
                    anchor_at,
                    mode=mode,
                    auto_long_until=long_until if promoted else None,
                    from_time=at,
                )
            # Dormant: changing tier never revives — dormant_at stays put.
            continue

        if event.event_type is MemoryEventType.DORMANCY:
            # Retained historical latch (retired decay/budget sweeps); the
            # current runtime derives dormancy and writes no such event.
            if at < dormant_at:
                dormant_at = at
            continue

        if not is_qualifying_event(event):
            continue

        # Qualifying: new anchor; a dormant revision becomes active again.
        anchor_at = at
        anchor_id = event.event_id
        anchor_type = event.event_type.value
        if (
            event.event_type is MemoryEventType.DELIVERED
            and _is_credit_delivery(event)
        ):
            if promoted:
                long_until = at + AUTO_LONG_RENEWAL
            else:
                day = at.date()
                if day not in window_dates:
                    window_dates.append(day)
                    window_dates = window_dates[-AUTO_PROMOTION_DISTINCT_DATES:]
                if (
                    len(window_dates) == AUTO_PROMOTION_DISTINCT_DATES
                    and (window_dates[-1] - window_dates[0]).days
                    < AUTO_PROMOTION_WINDOW_DAYS
                ):
                    promoted = True
                    long_until = at + AUTO_LONG_RENEWAL
        dormant_at = _dormancy_instant(
            anchor_at,
            mode=mode,
            auto_long_until=long_until if promoted else None,
            from_time=anchor_at,
        )

    _expire_auto_long(now)

    auto_long_now = (
        promoted and long_until is not None and now < long_until
    )
    effective = tier_for_mode(mode, auto_long=auto_long_now)
    attention = Attention.ACTIVE if now < dormant_at else Attention.DORMANT
    return LifecycleState(
        tier_mode=mode,
        effective_tier=effective,
        attention=attention,
        dormant_at=dormant_at,
        auto_long_until=long_until if promoted else None,
        dormancy_basis_event_id=anchor_id,
        dormancy_basis_event_type=anchor_type,
        dormancy_basis_event_at=anchor_at,
    )


def materialize_lifecycle(record, *, events: list, now: datetime) -> None:
    """Stamp one owned record's derived lifecycle state in place.

    The single materialization helper every lifecycle writer shares, so the
    stored projections always equal what :func:`derive_lifecycle` computes
    from the same events. Mirrored records carry no lifecycle and are left
    untouched. ``events`` are the revision's OWN events including any not yet
    committed.
    """
    if not record.is_owned:
        return
    state = derive_lifecycle(
        created_at=record.created_at,
        events=events,
        now=now,
    )
    record.tier_mode = state.tier_mode
    record.dormant_at = state.dormant_at
    record.auto_long_until = state.auto_long_until
    record.dormancy_basis_event_id = state.dormancy_basis_event_id
    record.dormancy_basis_event_type = state.dormancy_basis_event_type
    record.dormancy_basis_event_at = state.dormancy_basis_event_at
    record.lifecycle_policy_id = state.policy_id


__all__ = [
    'AUTO_LONG_RENEWAL',
    'AUTO_PROMOTION_DISTINCT_DATES',
    'AUTO_PROMOTION_WINDOW_DAYS',
    'Attention',
    'DELIVERY_RANK_METADATA_KEY',
    'LIFECYCLE_CREDIT_RANK_MAX',
    'LIFECYCLE_POLICY_ID',
    'LONG_DORMANCY',
    'LifecycleState',
    'MemoryTier',
    'QUALIFYING_ANNOTATION_CLASSES',
    'SHORT_DORMANCY',
    'TierMode',
    'derive_lifecycle',
    'dormancy_deadline',
    'is_qualifying_event',
    'materialize_lifecycle',
    'tier_for_mode',
]
