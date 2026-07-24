"""Adaptive memory decay and forgetting."""
from __future__ import annotations

from datetime import datetime

from daecore.memory.coordinate_runtime import AttentionEvent, apply_attention_event
from daecore.memory.coordinates import Attention
from daecore.memory.schema import MemoryEventType, MemoryRecord, MemoryTier
from daecore.time_utils import utc_now

# Strength floor at which a record leaves the ordinary working set.
DEMOTE_THRESHOLDS = {
    MemoryTier.SHORT: 0.18,
    MemoryTier.LONG: 0.05,
}


def current_strength(record: MemoryRecord, *, now: datetime | None = None) -> float:
    if not record.is_current:
        return 0.0
    now = now or utc_now()
    anchor = record.last_activated_at or record.created_at
    elapsed_hours = max(0.0, (now - anchor).total_seconds() / 3600.0)
    decay = 0.5 ** (elapsed_hours / max(1.0, record.base_half_life_hours))
    return max(0.0, min(1.0, record.strength * decay))


def apply_decay(store, *, now: datetime | None = None, apply: bool = False) -> dict:
    now = now or utc_now()
    if not apply:
        # Dry-run: advisory counts off a lockless snapshot — the in-memory
        # strength recompute is never persisted, so taking the write lock to
        # report would only serialise readers against writers for nothing.
        records = store.list_records(include_inactive=True)
        decayed = sum(
            1 for record in records
            if record.is_current
            and current_strength(record, now=now) < record.strength
        )
        return {'checked': len(records), 'decayed': decayed, 'applied': False}
    # Apply: hold the store lock across read → mutate → write so a concurrent
    # activation/reinforcement landing between the read and the write is not
    # clobbered. `update_many` re-reads under its own (reentrant) lock and
    # substitutes whole caller records; without a continuous hold it would
    # overwrite a record another writer just updated with this pass's stale,
    # decay-only copy. current_strength is cheap (no I/O), so the extended hold
    # on this periodic pass is bounded.
    with store._locked():
        records = store.list_records(include_inactive=True)
        changed: list[MemoryRecord] = []
        emitted: dict[str, tuple[MemoryEventType, ...]] = {}
        decayed = 0
        for record in records:
            if not record.is_current:
                continue
            previous_attention = record.attention
            previous_strength = record.strength
            record.metadata.pop('last_decay_transition', None)
            strength = current_strength(record, now=now)
            if strength < record.strength:
                record.strength = strength
                record.updated_at = now
                decayed += 1
            # Indefinite retention: low-strength records become dormant.
            # Decay never deletes; only the explicit forget flow does.
            if strength < DEMOTE_THRESHOLDS[record.tier]:
                transition = apply_attention_event(
                    record.attention.value,
                    AttentionEvent(event_type='dormancy', created_at=now),
                )
                record.attention = Attention(transition.attention)
            if record.attention != previous_attention:
                record.metadata['last_decay_transition'] = {
                    'from': previous_attention.value,
                    'to': record.attention.value,
                }
            events: list[MemoryEventType] = []
            if record.strength != previous_strength:
                events.append(MemoryEventType.STRENGTH_DECAYED)
            if record.attention != previous_attention:
                events.append(MemoryEventType.DORMANCY)
            if events:
                changed.append(record)
                emitted[record.id] = tuple(events)
        if changed:
            store.update_many(changed)
            for record in changed:
                transition = record.metadata.get('last_decay_transition') or {}
                for event_type in emitted[record.id]:
                    store.append_event_type(
                        record.id,
                        event_type,
                        created_at=record.updated_at,
                        reason=(
                            'adaptive decay moved record to dormancy'
                            if event_type is MemoryEventType.DORMANCY
                            else 'adaptive strength decay applied'
                        ),
                        metadata={'transition': transition} if transition else {},
                    )
    return {
        'checked': len(records),
        'decayed': decayed,
        'applied': True,
    }
