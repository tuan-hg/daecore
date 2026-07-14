"""Memory budget reporting and archive-candidate selection."""
from __future__ import annotations

import json
from typing import Any

from daecore.memory.decay import current_strength
from daecore.memory.schema import MemoryEventType, MemoryState, MemoryTier
from daecore.memory.synthesis import synthesize_coactivations
from daecore.time_utils import utc_now

DEFAULT_ACTIVE_CAPS = {
    MemoryTier.SHORT: 2000,
    MemoryTier.LONG: 10000,
}

ACTIVE_RETRIEVAL_STATES = {
    MemoryState.ACTIVE,
    MemoryState.CANDIDATE,
    MemoryState.DECAYED,
}

ARCHIVE_ELIGIBLE_STATES = ACTIVE_RETRIEVAL_STATES | {MemoryState.EXPIRED}


def memory_budget_report(
    store,
    *,
    active_caps: dict[MemoryTier, int] | None = None,
    now=None,
    archive_candidate_limit: int = 10,
) -> dict[str, Any]:
    active_caps = active_caps or DEFAULT_ACTIVE_CAPS
    records = store.list_records(include_inactive=True)
    edges = store.list_edges()
    total_bytes = 0
    tiers: dict[str, dict[str, Any]] = {}
    candidates: list[dict[str, Any]] = []
    for tier in MemoryTier:
        tier_records = [record for record in records if record.tier == tier]
        active_records = [record for record in tier_records if record.state in ACTIVE_RETRIEVAL_STATES]
        active_cap = int(active_caps.get(tier, DEFAULT_ACTIVE_CAPS[tier]))
        tier_bytes = sum(_record_bytes(record) for record in tier_records)
        total_bytes += tier_bytes
        tiers[tier.value] = {
            'total_count': len(tier_records),
            'active_count': len(active_records),
            'active_cap': active_cap,
            'over_active_cap': max(0, len(active_records) - active_cap),
            'bytes': tier_bytes,
            'states': {
                state.value: sum(1 for record in tier_records if record.state == state)
                for state in MemoryState
            },
        }
        overage = max(0, len(active_records) - active_cap)
        if overage:
            ranked = sorted(
                active_records,
                key=lambda record: (
                    current_strength(record, now=now),
                    record.validated_use_count,
                    record.successful_use_count,
                    record.updated_at,
                ),
            )
            for record in ranked[:overage]:
                candidates.append(_archive_candidate(record, now=now, reason='over_active_cap'))
    for record in records:
        if record.state in {MemoryState.EXPIRED, MemoryState.DECAYED}:
            candidates.append(_archive_candidate(record, now=now, reason=record.state.value))
    candidates = sorted(
        {candidate['id']: candidate for candidate in candidates}.values(),
        key=lambda candidate: (candidate['strength'], candidate['tier'], candidate['id']),
    )[:archive_candidate_limit]
    return {
        'total_records': len(records),
        'active_records': sum(tier['active_count'] for tier in tiers.values()),
        'total_edges': len(edges),
        'total_bytes': total_bytes,
        'tiers': tiers,
        'archive_candidates': candidates,
    }


def memory_compaction_plan(
    store,
    *,
    active_caps: dict[MemoryTier, int] | None = None,
    now=None,
    apply: bool = False,
    synthesis_threshold: int = 2,
    archive_candidate_limit: int = 10,
) -> dict[str, Any]:
    now = now or utc_now()
    budget = memory_budget_report(
        store,
        active_caps=active_caps,
        now=now,
        archive_candidate_limit=archive_candidate_limit,
    )
    synthesis = synthesize_coactivations(
        store,
        now=now,
        threshold=synthesis_threshold,
        apply=apply,
    )
    archived_ids: list[str] = []
    if apply and budget['archive_candidates']:
        archive_ids = {candidate['id'] for candidate in budget['archive_candidates']}

        def _archive(record):
            record.state = MemoryState.ARCHIVED
            archived_ids.append(record.id)

        # Re-check eligibility on the FRESH in-lock record. A VALIDATED
        # activation landing between the budget snapshot and the write may have
        # raised validated_use_count (no longer low-value) or otherwise updated
        # the record. patch_matching_under_lock applies the predicate to the
        # in-lock copy and mutates only `state` (+ stamps updated_at, emits one
        # ARCHIVED event per match), so it never clobbers that concurrent update
        # the way a whole-record update_many of the stale snapshot would.
        store.patch_matching_under_lock(
            match=lambda record: (
                record.id in archive_ids
                and record.state in ARCHIVE_ELIGIBLE_STATES
                and not record.validated_use_count
            ),
            patch=_archive,
            apply=True,
            event_type=MemoryEventType.ARCHIVED,
            reason='memory compaction archived low-value records',
            now=now,
        )
    return {
        'applied': apply,
        'budget': budget,
        'synthesis_candidates': [
            item.to_dict() if hasattr(item, 'to_dict') else item
            for item in synthesis
        ],
        'archive_candidates': budget['archive_candidates'],
        'archived_ids': archived_ids,
    }


def _record_bytes(record) -> int:
    return len(json.dumps(record.to_dict(), sort_keys=True).encode('utf-8'))


def _archive_candidate(record, *, now, reason: str) -> dict[str, Any]:
    return {
        'id': record.id,
        'tier': record.tier.value,
        'state': record.state.value,
        'strength': round(current_strength(record, now=now), 4),
        'reason': reason,
        'content_preview': record.content[:160],
    }
