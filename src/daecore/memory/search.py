"""Memory-aware lexical retrieval — the labeled fallback lane.

The lexical scorer serves recall only when the hybrid index carries no memory
rows (fresh install, isolated store) or a served row cannot hydrate. Its score
is query/content term overlap alone: lifecycle state and classifier
confidence are labels on the record, never score terms, so even the degraded
lane ranks by relevance.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from daecore.memory.lifecycle import Attention
from daecore.memory.schema import MemoryRecord
from daecore.time_utils import utc_now

_TOKEN_RE = re.compile(r'[A-Za-z0-9_./-]+')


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
    record: MemoryRecord, query: str, *,
    include_retired: bool = False,
    consent: dict | None = None,
) -> MemorySearchHit | None:
    """Score one record on query/content term overlap alone.

    Returns None when the record is structurally ineligible (closed revision
    without ``include_retired``) or shares no term with a non-empty query.
    The score is the fraction of query terms the record matches — a pure
    relevance quantity with no lifecycle or classifier contribution.
    """
    # Closed revisions are excluded from normal recall. Historical lookup opts in
    # so a query can find an older revision and resolve its successor chain.
    if not include_retired and not record.is_current:
        return None
    from daecore.sync.consent import imported_record_is_eligible

    if not imported_record_is_eligible(record, consent):
        return None
    q_terms = _tokens(query)
    r_terms = _tokens(_record_text(record))
    overlap = q_terms & r_terms
    if q_terms and not overlap:
        return None
    score = round(len(overlap) / len(q_terms), 6) if q_terms else 0.0
    reasons = [f'overlap={len(overlap)}/{len(q_terms)}']
    return MemorySearchHit(record=record, score=score, reasons=reasons)


def search_memory(
    store,
    query: str,
    *,
    limit: int | None = 10,
    include_retired: bool = False,
    include_dormant: bool = True,
    consent: dict | None = None,
    now=None,
) -> list[MemorySearchHit]:
    """Ranked lexical hits. ``limit=None`` returns the FULL ranked list (the
    caller then applies its own filter+cap) — needed when a post-fetch filter
    must not be starved by a window pre-capped before the filter runs.

    Reactive search is lossless across attention states, so dormant current
    records are eligible by default and surface with their derived label;
    ``include_dormant=False`` exists only for proactive consumers that
    explicitly exclude unsolicited dormant delivery. Ties order by record id
    so equal-relevance output stays deterministic without a lifecycle or
    recency tiebreak.
    """
    at = now or utc_now()
    hits: list[MemorySearchHit] = []
    from daecore.memory.coordinates import Origin
    from daecore.memory.native_import import consent_state

    records = store.list_records(include_inactive=include_retired)
    if consent is None:
        consent = (
            consent_state()
            if any(record.origin is Origin.IMPORTED for record in records)
            else {}
        )
    for record in records:
        if not include_retired and not record.is_current:
            continue
        if (
            not include_dormant
            and record.attention_state(at) is Attention.DORMANT
        ):
            continue
        hit = score_memory(
            record,
            query,
            include_retired=include_retired,
            consent=consent,
        )
        if hit:
            hits.append(hit)
    hits.sort(key=lambda h: (-h.score, h.record.id))
    return hits if limit is None else hits[:limit]
