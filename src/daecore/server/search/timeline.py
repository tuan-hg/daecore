"""Timeline recall: date-windowed corpus hits merged with bi-temporal memory.

Collaborators that tests patch through the ``daecore.server.search`` namespace
(``_search_corpus``, ``_memory_timeline_items``) are resolved through the
package at call time so those patches keep intercepting.
"""
from __future__ import annotations

from daecore.server.search.clamps import _MCP_MAX_RESULTS


def _order_timeline_hits(
    results: list[dict],
    *,
    since: str | None,
    until: str | None,
    order: str,
    max_results: int,
) -> list[dict]:
    """Keep dated hits, window by [since, until] inclusive, sort, cap.

    Pure post-processing over corpus results: a hit with no resolved
    `corpus_date` cannot be placed on a timeline and is dropped (until a
    refresh stamps dates, this can legitimately empty against a live index).
    `since`/`until` are ISO date strings compared lexically — valid because
    YYYY-MM-DD sorts chronologically. `order='asc'` is oldest-first; anything
    else (default `'desc'`) is newest-first.
    """
    dated = [r for r in results if r.get('corpus_date')]
    if since is not None:
        dated = [r for r in dated if r['corpus_date'] >= since]
    if until is not None:
        dated = [r for r in dated if r['corpus_date'] <= until]
    dated.sort(key=lambda r: r['corpus_date'], reverse=(order != 'asc'))
    return dated[:max_results]


def _search_corpus_timeline(
    query_text: str,
    query_embedding,
    *,
    since: str | None = None,
    until: str | None = None,
    order: str = 'desc',
    max_results: int,
    dense_threshold: float,
    cwd: str | None = None,
) -> list[dict]:
    """Corpus hits for `query_text`, ordered by per-document `corpus_date`.

    Runs the standard corpus search, then keeps only date-bearing hits,
    windows by `since`/`until` (inclusive ISO dates), and sorts by
    `corpus_date` (`order`). Over-fetches the inner search (date filtering
    discards hits, so a tight top_k would starve the window) then caps to
    `max_results`. Corpus-side only: memory records' bi-temporal chain is a
    separate follow-up and is not merged here.
    """
    import daecore.server.search as _pkg
    # Over-fetch so post-filtering by date still has enough candidates to fill
    # max_results; the inner cap is bounded by the MCP max-results clamp.
    inner_k = min(max(max_results * 5, 50), _MCP_MAX_RESULTS)
    results = _pkg._search_corpus(
        query_text,
        query_embedding,
        top_k=inner_k,
        top_n=max(inner_k, 20),
        dense_threshold=dense_threshold,
        cwd=cwd,
    )
    return _order_timeline_hits(
        results,
        since=since,
        until=until,
        order=order,
        max_results=max_results,
    )


def _memory_timeline_date(record) -> str | None:
    """Resolve a record's timeline date as a `YYYY-MM-DD` string, or None.

    The bi-temporal axis is `valid_at` (when the fact became true), falling
    back to `observed_at` then `created_at`. Returned as a date string — not a
    datetime — because `_order_timeline_hits` compares it lexically against the
    corpus `corpus_date` strings, and a datetime there would raise on compare.
    `created_at` is always set, so a well-formed record is essentially always
    dated.
    """
    dt = record.valid_at or record.observed_at or record.created_at
    if dt is None:
        return None
    return dt.date().isoformat()


def _memory_timeline_items(
    query_text: str,
    *,
    since: str | None,
    until: str | None,
    max_results: int,
    include_dormant: bool = True,
    request_cwd: str | None = None,
) -> list[dict]:
    """Memory records matching `query_text`, shaped as timeline hits.

    Reads all retained revisions directly from the store because normal recall
    excludes closed revisions. A light token-overlap filter (the same `_tokens` the lexical
    memory scorer uses) keeps "matches topic" consistent without re-running
    relevance ranking.

    Store-owned memory is installation-global. Workspace attribution remains
    provenance and does not change timeline membership.

    Each item is stamped with a `corpus_date` string so the one shared
    `_order_timeline_hits` windows and sorts corpus and memory items together,
    and carries a `generated_memory` provenance marker + `memory_id` so the
    merged stream stays distinguishable. Pending projection records need no
    overlay here: their canonical store timestamps are already available.
    """
    import daecore.server as _s
    from daecore.memory.coordinates import Attention, governance, standing
    from daecore.memory.search import _tokens
    from daecore.time_utils import utc_now

    # A timeline is historical, so retired revisions belong in it; only an
    # explicit proactive exclusion narrows by dormancy.

    at = utc_now()
    store = _s._get_memory_store()

    records = store.list_records(include_inactive=True)
    from daecore.memory.coordinates import Origin
    from daecore.memory.native_import import consent_state
    from daecore.sync.consent import imported_record_is_eligible

    consent = (
        consent_state()
        if any(record.origin is Origin.IMPORTED for record in records)
        else {}
    )
    q_terms = _tokens(query_text)
    items: list[dict] = []
    for record in records:
        if not imported_record_is_eligible(record, consent):
            continue
        if (
            not include_dormant
            and record.attention_state(at) is Attention.DORMANT
        ):
            continue
        corpus_date = _memory_timeline_date(record)
        if corpus_date is None:
            continue
        # Cheap pre-window before the (cheaper still) token filter: a record
        # outside [since, until] never reaches the merged list, so skip it here
        # too — `_order_timeline_hits` re-applies the same bound on the union.
        if since is not None and corpus_date < since:
            continue
        if until is not None and corpus_date > until:
            continue
        r_terms = _tokens(
            ' '.join([record.content, ' '.join(record.tags)])
        )
        if q_terms and not (q_terms & r_terms):
            continue
        items.append({
            'channel': 'generated_memory',
            'source': 'generated_memory',
            'source_path': 'generated_memory',
            'lane': 'generated_memory',
            'memory_id': record.id,
            # Settlement identity: a timeline hit is a real delivery of an
            # exact revision, so it carries the same kind/revision pair a
            # composed atom does. Without them a delivery receipt could not
            # tell an owned revision from a source projection.
            'kind': 'owned_memory' if record.is_owned else 'source_projection',
            'revision_identity': record.correction_revision_identity,
            'title': str(record.id),
            'text': record.content,
            'corpus_date': corpus_date,
            'origin': record.origin.value,
            'origin_subtype': record.origin_subtype,
            'standing': standing(record.origin, record.origin_subtype).value,
            'governance': governance(record.origin).value,
            'attention': (
                attention.value
                if (attention := record.attention_state(at))
                else None
            ),
            'tier': (
                tier.value if (tier := record.effective_tier(at)) else None
            ),
            'evidence': {
                'retrieval_pipeline': 'generated_memory_timeline',
                'memory_id': record.id,
                'corpus_date': corpus_date,
            },
        })
        # Bound the scan contribution; the merge re-sorts and caps anyway, but
        # an unbounded home should not balloon the pre-merge list.
        if len(items) >= max_results * 5:
            break
    return items


def _search_timeline_merged(
    query_text: str,
    query_embedding,
    *,
    since: str | None = None,
    until: str | None = None,
    order: str = 'desc',
    max_results: int,
    dense_threshold: float,
    include_dormant: bool = True,
    request_cwd: str | None = None,
    telemetry_status: dict[str, object] | None = None,
) -> list[dict]:
    """Unified timeline: corpus `corpus_date` hits + memory bi-temporal records.

    Over-fetches BOTH surfaces, concatenates, then runs `_order_timeline_hits`
    ONCE over the union so corpus and memory items compete on equal footing at
    the date-window boundary (capping the corpus side first via
    `_search_corpus_timeline` would let it crowd out in-window memory records).
    The two surfaces are disjoint — memory records live only in the store, never
    as corpus chunks (the memory JSONL home is not a configured corpus source) —
    so no dedup is needed. Honest degradation: the memory contribution is
    best-effort (a missing/unbuildable store yields corpus-only), and corpus
    dates stay empty until a refresh stamps them, so the tool remains useful
    against memory and fills in corpus dates post-refresh.
    """
    import daecore.server.search as _pkg
    inner_k = min(max(max_results * 5, 50), _MCP_MAX_RESULTS)
    corpus = _pkg._search_corpus(
        query_text,
        query_embedding,
        top_k=inner_k,
        top_n=max(inner_k, 20),
        dense_threshold=dense_threshold,
        cwd=request_cwd,
    )
    if telemetry_status is not None:
        # Carry the fused pass's expansion record here. `_order_timeline_hits`
        # post-processes into a PLAIN list, so the attribute the searcher
        # attaches does not survive to the caller — reading it off the returned
        # value reported `None` on every timeline call regardless of what the
        # retrieval actually did.
        telemetry_status['expansion'] = getattr(
            corpus, 'expansion_metadata', None,
        )
    try:
        memory_items = _pkg._memory_timeline_items(
            query_text, since=since, until=until, max_results=max_results,
            include_dormant=include_dormant,
            request_cwd=request_cwd,
        )
    except Exception:  # noqa: BLE001 — memory is best-effort; degrade to corpus-only
        memory_items = []
        if telemetry_status is not None:
            telemetry_status['memory_degraded'] = True
            telemetry_status['memory_degradation_reason'] = (
                'memory_store_unavailable'
            )
    else:
        if telemetry_status is not None:
            telemetry_status['memory_degraded'] = False
    return _order_timeline_hits(
        corpus + memory_items,
        since=since,
        until=until,
        order=order,
        max_results=max_results,
    )
