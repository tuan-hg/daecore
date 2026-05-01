"""Memory-aware lexical retrieval with lifecycle scoring."""
from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime

from daecore.memory.decay import current_strength
from daecore.memory.policy import TERMINAL_STATES
from daecore.memory.schema import MemoryRecord, MemoryTier, utc_now

_TOKEN_RE = re.compile(r'[A-Za-z0-9_./-]+')

TIER_AUTHORITY = {
    MemoryTier.WORKING: 0.20,
    MemoryTier.SHORT: 0.35,
    MemoryTier.LONG: 0.60,
}


@dataclass(frozen=True)
class MemorySearchHit:
    record: MemoryRecord
    score: float
    reasons: list[str]


def _tokens(text: str) -> set[str]:
    return {t.lower() for t in _TOKEN_RE.findall(text or '') if len(t) > 1}


def _record_text(record: MemoryRecord) -> str:
    return ' '.join([
        record.content,
        record.scope or '',
        ' '.join(record.tags),
        ' '.join(record.linked_memory_ids),
    ])


def score_memory(record: MemoryRecord, query: str, *, now: datetime | None = None) -> MemorySearchHit | None:
    now = now or utc_now()
    if record.state in TERMINAL_STATES:
        return None
    q_terms = _tokens(query)
    r_terms = _tokens(_record_text(record))
    overlap = q_terms & r_terms
    if q_terms and not overlap:
        return None
    strength = current_strength(record, now=now)
    score = (
        (0.30 * len(overlap))
        + (2.0 * strength)
        + TIER_AUTHORITY[record.tier]
        + (0.12 * record.successful_use_count)
        + (0.18 * record.validated_use_count)
        + (0.08 * min(record.recall_count, 10))
        + (0.15 * record.confidence)
        - (0.25 * record.conflict_count)
    )
    reasons = [
        f'overlap={len(overlap)}',
        f'strength={strength:.3f}',
        f'tier={record.tier.value}',
        f'confidence={record.confidence:.2f}',
    ]
    if record.validated_use_count:
        reasons.append(f'validated={record.validated_use_count}')
    if record.successful_use_count:
        reasons.append(f'used={record.successful_use_count}')
    return MemorySearchHit(record=record, score=round(score, 6), reasons=reasons)


def _scope_matches(record, scope: str) -> bool:
    """Match a record against a scope filter, honouring migration alternates.

    Primary scope (`record.scope`) wins on lookup; records merged across
    repos during the per-repo → user-home migration also carry alternate
    scopes in `metadata['migration_alternate_scopes']` (per ADR Decision
    6 collision semantic). A scope filter matches either side so a query
    scoped to repo A still surfaces a record that originated in repo A
    even after merging with an identical-content record from repo B.
    """
    if record.scope == scope:
        return True
    alternates = (record.metadata or {}).get('migration_alternate_scopes') or []
    return scope in alternates


def search_memory(
    store,
    query: str,
    *,
    now: datetime | None = None,
    limit: int = 10,
    tier: MemoryTier | str | None = None,
    scope: str | None = None,
) -> list[MemorySearchHit]:
    now = now or utc_now()
    tier_filter = MemoryTier(tier) if tier else None
    hits: list[MemorySearchHit] = []
    for record in store.list_records():
        if tier_filter and record.tier != tier_filter:
            continue
        if scope is not None and not _scope_matches(record, scope):
            continue
        hit = score_memory(record, query, now=now)
        if hit:
            hits.append(hit)
    hits.sort(key=lambda h: (h.score, h.record.updated_at), reverse=True)
    return hits[:limit]
