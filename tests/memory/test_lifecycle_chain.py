"""Promotion chain and revival rules of the owned-memory lifecycle.

The derivation is pure, so every case is a typed event list walked by
``derive_lifecycle``. The rule under test: credited top-five deliveries on
three distinct UTC days inside one unbroken active period promote a revision
to long; dormancy clears the count; a revived revision returns as short.
"""
from __future__ import annotations

from datetime import UTC, datetime, timedelta

from daecore.memory.records.contracts import MemoryEventType
from daecore.memory.records.lifecycle import (
    AUTO_LONG_RENEWAL,
    LONG_DORMANCY,
    RETURN_RANK_METADATA_KEY,
    SHORT_DORMANCY,
    Attention,
    MemoryTier,
    derive_lifecycle,
)
from daecore.memory.records.schema import MemoryEvent
from tests._helpers.evidence_ids import mem_ref

RECORD_ID = mem_ref('lifecycle-chain')
CREATED_AT = datetime(2026, 1, 1, 12, tzinfo=UTC)


def _day(offset: int, hour: int = 12) -> datetime:
    return CREATED_AT + timedelta(days=offset, hours=hour - 12)


def _created() -> MemoryEvent:
    return MemoryEvent(
        record_id=RECORD_ID,
        event_type=MemoryEventType.CREATED,
        created_at=CREATED_AT,
    )


def _credit(at: datetime, rank: int = 1) -> MemoryEvent:
    return MemoryEvent(
        record_id=RECORD_ID,
        event_type=MemoryEventType.RETURNED,
        created_at=at,
        metadata={RETURN_RANK_METADATA_KEY: rank, 'response_id': f'r-{at.isoformat()}'},
    )


def _reaffirmed(at: datetime) -> MemoryEvent:
    return MemoryEvent(
        record_id=RECORD_ID,
        event_type=MemoryEventType.REAFFIRMED,
        created_at=at,
    )


def _derive(events, now):
    return derive_lifecycle(created_at=CREATED_AT, events=events, now=now)


def test_three_credited_days_in_one_active_period_promote_even_past_thirty_days() -> None:
    """The old first-to-third span rule left a memory recalled every three
    weeks short forever. Each credited day now buys another dormancy interval
    for the next one."""
    events = [_created(), _credit(_day(1)), _credit(_day(25)), _credit(_day(45))]
    state = _derive(events, now=_day(46))
    assert state.effective_tier is MemoryTier.LONG
    assert state.attention is Attention.ACTIVE
    assert state.auto_long_until == _day(45) + AUTO_LONG_RENEWAL
    assert state.credited_deliveries == 3
    assert state.active_period_credited_days == 3
    assert state.last_credited_at == _day(45)


def test_returns_inside_24_hours_do_not_add_credit_or_restart_the_clock() -> None:
    events = [_created(), _credit(_day(1, 9)), _credit(_day(1, 18)), _credit(_day(2))]
    state = _derive(events, now=_day(3))
    assert state.effective_tier is MemoryTier.SHORT
    assert state.credited_deliveries == 2
    assert state.active_period_credited_days == 2


def test_dormancy_clears_the_count_and_the_reviving_credit_starts_fresh() -> None:
    events = [_created(), _credit(_day(1)), _credit(_day(2))]
    # Nothing qualifying between day 2 and day 40: dormant from day 32.
    dormant = _derive(events, now=_day(35))
    assert dormant.attention is Attention.DORMANT
    assert dormant.dormant_at == _day(2) + SHORT_DORMANCY
    # The two credited days are spent with the period that ended; the
    # lifetime count still stands.
    assert dormant.active_period_credited_days == 0
    assert dormant.credited_deliveries == 2

    revived = _derive([*events, _credit(_day(40))], now=_day(41))
    assert revived.attention is Attention.ACTIVE
    assert revived.effective_tier is MemoryTier.SHORT
    assert revived.active_period_credited_days == 1
    assert revived.credited_deliveries == 3
    # Two more distinct days after the revival complete a new chain.
    completed = _derive(
        [*events, _credit(_day(40)), _credit(_day(50)), _credit(_day(60))],
        now=_day(61),
    )
    assert completed.effective_tier is MemoryTier.LONG


def test_a_long_revision_that_goes_dormant_is_revived_as_short() -> None:
    promoted = [_created(), _credit(_day(1)), _credit(_day(2)), _credit(_day(3))]
    long_state = _derive(promoted, now=_day(4))
    assert long_state.effective_tier is MemoryTier.LONG
    assert long_state.dormant_at == _day(3) + LONG_DORMANCY

    # 181 days of silence: dormant as long, then one credited return.
    revived = _derive([*promoted, _credit(_day(190))], now=_day(191))
    assert revived.attention is Attention.ACTIVE
    assert revived.effective_tier is MemoryTier.SHORT
    assert revived.auto_long_until is None
    assert revived.active_period_credited_days == 1
    assert revived.dormant_at == _day(190) + SHORT_DORMANCY


def test_an_identical_restore_keeps_the_period_alive_without_adding_a_day() -> None:
    """One clock: any qualifying event extends the active period the chain
    lives in, but only credited returns add days."""
    base = [_created(), _credit(_day(1)), _credit(_day(2))]
    # Without the re-store, day 48 falls after dormancy (day 32) and resets.
    reset = _derive([*base, _credit(_day(48))], now=_day(49))
    assert reset.effective_tier is MemoryTier.SHORT
    assert reset.active_period_credited_days == 1
    # With a re-store on day 20 the period reaches day 50, so day 48 is the
    # third credited day of the same chain.
    kept = _derive([*base, _reaffirmed(_day(20)), _credit(_day(48))], now=_day(49))
    assert kept.effective_tier is MemoryTier.LONG
    assert kept.active_period_credited_days == 3
    assert kept.credited_deliveries == 3


def test_credited_returns_renew_an_active_long_revision() -> None:
    promoted = [_created(), _credit(_day(1)), _credit(_day(2)), _credit(_day(3))]
    renewed = _derive([*promoted, _credit(_day(100))], now=_day(101))
    assert renewed.effective_tier is MemoryTier.LONG
    assert renewed.auto_long_until == _day(100) + AUTO_LONG_RENEWAL
    assert renewed.credited_deliveries == 4


def test_low_rank_returns_neither_credit_nor_extend() -> None:
    events = [_created(), _credit(_day(1), rank=6), _credit(_day(2), rank=9)]
    state = _derive(events, now=_day(3))
    assert state.credited_deliveries == 0
    assert state.active_period_credited_days == 0
    assert state.last_credited_at is None
    assert state.dormant_at == CREATED_AT + SHORT_DORMANCY
