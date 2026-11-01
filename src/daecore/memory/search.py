"""Memory-aware lexical retrieval — the labeled fallback lane.

Single-record overlap checks serve the unranked pending-write sidecar. The
standalone lexical search is retained by memory evaluation; ordinary recall
uses the fused index and never scans the canonical store for a replacement
ranking. Lifecycle state and classifier confidence are not score terms.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from daecore.memory.records.lifecycle import Attention
from daecore.memory.records.schema import MemoryRecord
from daecore.time_utils import utc_now

# Words in any script: an ASCII-only pattern found no term in a query such as
# "phở" or "数据库", and a query without terms admitted every record.
_TOKEN_RE = re.compile(r'[\w./-]+')


@dataclass(frozen=True)
class MemorySearchHit:
    record: MemoryRecord
    score: float
    reasons: list[str]
    # Pure lexical scoring also serves offline evaluation without a store.
    # A served hit must carry the token read with its record.
    memory_revision: str | None = None
    read_facts: dict[str, Any] | None = None


def pending_context_hit(store, query: str, *, limit: int, admits, seen: set[str], open_names=None):
    """Choose the newest eligible pending write and read its facts together."""
    from contextlib import nullcontext
    from dataclasses import replace

    from daecore.memory.consent import consent_state
    from daecore.memory.policy import record_is_consented
    from daecore.memory.read_facts import MemoryRead

    consent = consent_state()
    with store.backend.query_snapshot() as reader:
        for observation in reversed(reader.pending_projection_observations(limit=limit)):
            record = observation.record
            if not admits(record):
                continue
            hit = None if record.id in seen else score_memory(
                record, query, consent=consent, memory_revision=observation.memory_revision)
            if hit is None:
                return None
            with open_names(reader) if open_names is not None else nullcontext(None) as names:
                read = MemoryRead(reader, names=names, admit=lambda record: record_is_consented(record, consent))
                return replace(hit, read_facts=read.facts(observation))
    return None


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
        ' '.join(record.linked_memory_ids),
    ])


def score_memory(
    record: MemoryRecord, query: str, *,
    include_retired: bool = False,
    consent: dict | None = None,
    memory_revision: str | None = None,
) -> MemorySearchHit | None:
    """Score one record on query/content term overlap alone.

    Returns None when the record is structurally ineligible (closed revision
    without ``include_retired``) or shares no term with the query; a query
    with no terms matches nothing. The score is the fraction of query terms
    the record matches — a pure relevance quantity with no lifecycle or
    classifier contribution.
    """
    # Closed revisions are excluded from normal recall. Historical lookup opts in
    # so a query can find an older revision and resolve its successor chain.
    if not include_retired and not record.is_current:
        return None
    from daecore.memory.consent import imported_record_is_eligible

    if not imported_record_is_eligible(record, consent):
        return None
    q_terms = _tokens(query)
    r_terms = _tokens(_record_text(record))
    overlap = q_terms & r_terms
    if not overlap:
        return None
    score = round(len(overlap) / len(q_terms), 6)
    reasons = [f'overlap={len(overlap)}/{len(q_terms)}']
    return MemorySearchHit(record=record, score=score, reasons=reasons, memory_revision=memory_revision)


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
    from daecore.memory.consent import consent_state
    from daecore.memory.records.coordinates import Origin

    observations = store.observe_all()
    records = [item.record for item in observations]
    revisions = {item.record.id: item.memory_revision for item in observations}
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
            memory_revision=revisions[record.id],
        )
        if hit:
            hits.append(hit)
    hits.sort(key=lambda h: (-h.score, h.record.id))
    return hits if limit is None else hits[:limit]
