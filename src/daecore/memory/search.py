"""Memory-aware lexical retrieval with lifecycle scoring."""
from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime

from daecore.memory.decay import current_strength
from daecore.memory.policy import TERMINAL_STATES, is_scanner_flagged
from daecore.memory.schema import MemoryRecord, MemoryTier, origin_workspaces
from daecore.time_utils import utc_now

_TOKEN_RE = re.compile(r'[A-Za-z0-9_./-]+')

TIER_AUTHORITY = {
    MemoryTier.SHORT: 0.35,
    MemoryTier.LONG: 0.60,
}


@dataclass(frozen=True)
class MemorySearchHit:
    record: MemoryRecord
    score: float
    reasons: list[str]


# Separators the token regex keeps INSIDE a token so identifiers survive whole
# (`file.py`, `a/b/c`, `some-flag`) but which are meaningless at a token EDGE:
# prose attaches them as punctuation (`Report.` -> `report.`, `end-` -> `end`),
# so a clean query token (`report`) would miss the punctuated record token.
# Stripping both ends normalizes the prose case while leaving internal
# separators intact. `_tokens` runs on query AND record alike, so the
# normalization is symmetric and exact-overlap matching is preserved.
_EDGE_PUNCT = './-'


def _tokens(text: str) -> set[str]:
    out: set[str] = set()
    for raw in _TOKEN_RE.findall(text or ''):
        t = raw.strip(_EDGE_PUNCT).lower()
        if len(t) > 1:
            out.add(t)
    return out


def _record_text(record: MemoryRecord) -> str:
    return ' '.join([
        record.content,
        ' '.join(record.tags),
        ' '.join(record.linked_memory_ids),
    ])


def score_memory(
    record: MemoryRecord, query: str, *, now: datetime | None = None,
    include_terminal: bool = False,
) -> MemorySearchHit | None:
    now = now or utc_now()
    # Terminal records (superseded/expired/archived/quarantined) are excluded from
    # normal recall. ``include_terminal`` is the opt-in for the as_of "deliberate
    # recall" fallback: a query whose term lives ONLY in a retired version must be
    # able to find that version, then resolve it via the supersession chain.
    if not include_terminal and record.state in TERMINAL_STATES:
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


def _workspace_matches(record, workspace_id: str) -> bool:
    """Match a record against a hard workspace-attribution filter.

    Delegates to ``origin_workspaces`` — the record's own origin workspace
    plus any additional origin the reinforce path recorded (the content-only
    id folds the same insight written from several workspaces onto one
    record). Unattributed records (``workspace_id=None``) never match a hard
    selector — attribution is exact, never invented.
    """
    return workspace_id in origin_workspaces(record)


def search_memory(
    store,
    query: str,
    *,
    now: datetime | None = None,
    limit: int | None = 10,
    tier: MemoryTier | str | None = None,
    workspace_id: str | None = None,
    include_terminal: bool = False,
) -> list[MemorySearchHit]:
    """Ranked lexical hits. ``limit=None`` returns the FULL ranked list (the
    caller then applies its own filter+cap) — needed when a post-fetch filter
    must not be starved by a window pre-capped before the filter runs."""
    now = now or utc_now()
    tier_filter = MemoryTier(tier) if tier else None
    hits: list[MemorySearchHit] = []
    # ``list_records`` excludes inactive (superseded/expired/...) records by default;
    # the terminal-inclusive fallback needs them, so lift the filter in lockstep —
    # score_memory then admits them. Without this, include_terminal is dead code
    # (the record is filtered one level up before scoring).
    for record in store.list_records(include_inactive=include_terminal):
        if tier_filter and record.tier != tier_filter:
            continue
        if workspace_id is not None and not _workspace_matches(record, workspace_id):
            continue
        if is_scanner_flagged(record):
            # Content-safety: a scanner-flagged body is withheld from every
            # agent-facing recall surface. This is the source-level gate for the
            # lexical paths that bypass the composer filter — the CLI
            # `memory search` / `brief` renderers and the as_of / eval scans — so
            # a flagged record is neither returned nor (in `brief`) reinforced.
            continue
        hit = score_memory(record, query, now=now, include_terminal=include_terminal)
        if hit:
            hits.append(hit)
    hits.sort(key=lambda h: (h.score, h.record.updated_at), reverse=True)
    return hits if limit is None else hits[:limit]
