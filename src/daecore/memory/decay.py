"""Adaptive memory decay and forgetting."""
from __future__ import annotations

from datetime import datetime

from daecore.memory.coordinate_runtime import AttentionEvent, apply_attention_event
from daecore.memory.coordinates import Attention, Governance, governance
from daecore.memory.schema import MemoryEventType, MemoryRecord, MemoryTier
from daecore.time_utils import utc_now

# Strength floor at which a record leaves the ordinary working set.
DEMOTE_THRESHOLDS = {
    MemoryTier.SHORT: 0.18,
    MemoryTier.LONG: 0.05,
}


def fades(record: MemoryRecord) -> bool:
    """Whether attention/strength decay may act on ``record``.

    Only ``owned`` records fade. For a ``mirrored`` record the external source
    owns the truth, so its liveness is a fact about that source — present means
    live, positively-removed means withdrawn — and time-since-recall says
    nothing about it. Decaying a mirror would let an untouched, still-present
    source file fall out of the working set, which is the same failure a corpus
    row could never have: corpus rows carry no strength at all.
    """
    return governance(record.origin) is not Governance.MIRRORED


def current_strength(record: MemoryRecord, *, now: datetime | None = None) -> float:
    """Effective strength now, after any time decay this record is subject to.

    Governance-aware for the same reason :func:`fades` is. Gating only the
    decay sweep left every OTHER reader computing a half-life on mirrors: the
    lexical fallback ranks on this value and activation writes it back to the
    record, so an untouched mirror's strength still collapsed toward zero
    through paths `apply_decay` never touched. A mirror's stored strength IS
    its current strength.
    """
    if not record.is_current:
        return 0.0
    if not fades(record):
        return max(0.0, min(1.0, record.strength))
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
            and fades(record)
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
            if not record.is_current or not fades(record):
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
