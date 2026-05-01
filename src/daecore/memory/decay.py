"""Adaptive memory decay and forgetting."""
from __future__ import annotations

from datetime import datetime

from daecore.memory.policy import TERMINAL_STATES
from daecore.memory.schema import MemoryEventType, MemoryRecord, MemoryState, MemoryTier, utc_now

EXPIRE_THRESHOLDS = {
    MemoryTier.WORKING: 0.15,
    MemoryTier.SHORT: 0.18,
    MemoryTier.LONG: 0.05,
}


def current_strength(record: MemoryRecord, *, now: datetime | None = None) -> float:
    if record.state in TERMINAL_STATES:
        return 0.0
    now = now or utc_now()
    anchor = record.last_activated_at or record.created_at
    elapsed_hours = max(0.0, (now - anchor).total_seconds() / 3600.0)
    decay = 0.5 ** (elapsed_hours / max(1.0, record.base_half_life_hours))
    return max(0.0, min(1.0, record.strength * decay))


def apply_decay(store, *, now: datetime | None = None, apply: bool = False) -> dict:
    now = now or utc_now()
    records = store.list_records(include_inactive=True)
    changed: list[MemoryRecord] = []
    decayed = 0
    expired = 0
    for record in records:
        if record.state in TERMINAL_STATES:
            continue
        previous_state = record.state
        strength = current_strength(record, now=now)
        if strength < record.strength:
            record.strength = strength
            record.updated_at = now
            decayed += 1
        threshold = EXPIRE_THRESHOLDS[record.tier]
        if record.tier in {MemoryTier.WORKING, MemoryTier.SHORT} and strength < threshold:
            record.state = MemoryState.EXPIRED
            expired += 1
        elif record.tier == MemoryTier.LONG and strength < threshold:
            record.state = MemoryState.DECAYED
        if record.state != previous_state:
            record.metadata['last_decay_transition'] = {
                'from': previous_state.value,
                'to': record.state.value,
            }
        changed.append(record)
    if apply and changed:
        store.update_many(changed)
        for record in changed:
            transition = record.metadata.get('last_decay_transition') or {}
            event_type = (
                MemoryEventType.EXPIRED
                if transition.get('to') == MemoryState.EXPIRED.value
                else MemoryEventType.DECAYED
            )
            store.append_event_type(
                record.id,
                event_type,
                created_at=record.updated_at,
                reason='adaptive decay applied',
                metadata={'transition': transition} if transition else {},
            )
    return {
        'checked': len(records),
        'decayed': decayed,
        'expired': expired,
        'applied': apply,
    }
