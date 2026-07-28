"""Memory budget reporting and dormancy-candidate selection."""
from __future__ import annotations

import json
from typing import Any

from daecore.memory.coordinates import Attention
from daecore.memory.decay import current_strength, fades
from daecore.memory.schema import MemoryEventType, MemoryTier
from daecore.memory.synthesis import synthesize_coactivations
from daecore.time_utils import utc_now

DEFAULT_WORKING_CAPS = {
    MemoryTier.SHORT: 2000,
    MemoryTier.LONG: 10000,
}

def memory_budget_report(
    store,
    *,
    working_caps: dict[MemoryTier, int] | None = None,
    now=None,
    dormancy_candidate_limit: int = 10,
) -> dict[str, Any]:
    working_caps = working_caps or DEFAULT_WORKING_CAPS
    records = store.list_records(include_inactive=True)
    edges = store.list_edges()
    total_bytes = 0
    tiers: dict[str, dict[str, Any]] = {}
    candidates: list[dict[str, Any]] = []
    for tier in MemoryTier:
        tier_records = [record for record in records if record.tier == tier]
        working_records = [
            record for record in tier_records
            if record.is_current and record.attention is not Attention.DORMANT
        ]
        evictable_records = [
            record for record in working_records if fades(record)
        ]
        working_cap = int(working_caps.get(tier, DEFAULT_WORKING_CAPS[tier]))
        overage = max(0, len(working_records) - working_cap)
        evictable_overage = min(overage, len(evictable_records))
        tier_bytes = sum(_record_bytes(record) for record in tier_records)
        total_bytes += tier_bytes
        tiers[tier.value] = {
            'total_count': len(tier_records),
            'working_count': len(working_records),
            'evictable_working_count': len(evictable_records),
            'protected_working_count': (
                len(working_records) - len(evictable_records)
            ),
            'working_cap': working_cap,
            'over_working_cap': overage,
            'evictable_over_working_cap': evictable_overage,
            'protected_over_working_cap': overage - evictable_overage,
            'bytes': tier_bytes,
            'attention': {
                attention.value: sum(
                    1 for record in tier_records
                    if record.attention is attention and record.is_current
                )
                for attention in Attention
            },
            'retired_count': sum(1 for record in tier_records if not record.is_current),
        }
        if overage:
            # Evict only what Daecore owns. A mirrored record's liveness belongs
            # to its source (decay.fades), so it stays in the working count —
            # it really is occupying the working set — but never becomes an
            # eviction candidate. Fewer eligible records than `overage` simply
            # yields a shorter list; it never promotes an ineligible one.
            ranked = sorted(
                evictable_records,
                key=lambda record: (
                    current_strength(record, now=now),
                    record.validated_use_count,
                    record.successful_use_count,
                    record.updated_at,
                ),
            )
            for record in ranked[:overage]:
                candidates.append(
                    _dormancy_candidate(record, now=now, reason='over_working_cap')
                )
    # Already-DORMANT records are deliberately NOT candidates: dormancy is
    # their end state, so they would be no-ops for the compaction apply while
    # their low strength crowds actionable over-cap records out of the
    # truncated list. Their population is reported in tiers[...]['attention'].
    candidates = sorted(
        {candidate['id']: candidate for candidate in candidates}.values(),
        key=lambda candidate: (candidate['strength'], candidate['tier'], candidate['id']),
    )[:dormancy_candidate_limit]
    return {
        'total_records': len(records),
        'working_records': sum(tier['working_count'] for tier in tiers.values()),
        'total_edges': len(edges),
        'total_bytes': total_bytes,
        'tiers': tiers,
        'dormancy_candidates': candidates,
    }


def memory_compaction_plan(
    store,
    *,
    working_caps: dict[MemoryTier, int] | None = None,
    now=None,
    apply: bool = False,
    synthesis_threshold: int = 2,
    dormancy_candidate_limit: int = 10,
) -> dict[str, Any]:
    now = now or utc_now()
    budget = memory_budget_report(
        store,
        working_caps=working_caps,
        now=now,
        dormancy_candidate_limit=dormancy_candidate_limit,
    )
    synthesis = synthesize_coactivations(
        store,
        now=now,
        threshold=synthesis_threshold,
        apply=apply,
    )
    dormant_ids: list[str] = []
    if apply and budget['dormancy_candidates']:
        dormancy_ids = {candidate['id'] for candidate in budget['dormancy_candidates']}

        def _make_dormant(record):
            record.attention = Attention.DORMANT
            dormant_ids.append(record.id)

        # Re-check eligibility on the FRESH in-lock record. A VALIDATED
        # activation landing between the budget snapshot and the write may have
        # raised validated_use_count (no longer low-value) or otherwise updated
        # the record. patch_matching_under_lock applies the predicate to the
        # in-lock copy and mutates only attention (plus updated_at and one
        # dormancy event per match), so it never clobbers that concurrent update
        # the way a whole-record update_many of the stale snapshot would.
        store.patch_matching_under_lock(
            match=lambda record: (
                record.id in dormancy_ids
                and record.is_current
                and record.attention is not Attention.DORMANT
                and not record.validated_use_count
            ),
            patch=_make_dormant,
            apply=True,
            event_type=MemoryEventType.DORMANCY,
            reason='memory compaction moved low-value records to dormancy',
            now=now,
        )
    return {
        'applied': apply,
        'budget': budget,
        'synthesis_candidates': [
            item.to_dict() if hasattr(item, 'to_dict') else item
            for item in synthesis
        ],
        'dormancy_candidates': budget['dormancy_candidates'],
        'dormant_ids': dormant_ids,
    }


def _record_bytes(record) -> int:
    return len(json.dumps(record.to_dict(), sort_keys=True).encode('utf-8'))


def _dormancy_candidate(record, *, now, reason: str) -> dict[str, Any]:
    return {
        'id': record.id,
        'tier': record.tier.value,
        'attention': record.attention.value,
        'strength': round(current_strength(record, now=now), 4),
        'reason': reason,
        'content_preview': record.content[:160],
    }
