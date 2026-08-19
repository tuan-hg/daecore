"""Corpus-only search plus memory-row hydration for the fused recall pass.

The one relevance recall path lives in ``search/recall.py``; this module owns
the whole-corpus single-channel search the timeline and Salience surfaces
use, and the store-backed hydration of ranked memory rows.

Functions here call `_get_config`, `_get_searcher`, `_get_model`, and sibling
singletons via a lazy `daecore.server` import so that test-side assignments
like `server._get_config = lambda: ...` patch the live binding visible to
these helpers at call time. Collaborators that tests patch through the
``daecore.server.search`` namespace (``attach_evidence``, ``_resolve_scoping``,
``_workspace_rowids_for``, ``_query_variant_pairs``) are resolved through the
package at call time for the same reason.
"""
from __future__ import annotations

from daecore.retrieval.reconstitution import (
    reconstitute_errors_entries as _reconstitute_errors_entries,
)


def _query_variant_pairs(query_text: str, query_embedding) -> list[tuple[str, object]] | None:
    """Delegate to query_variant_pairs via the parent module at call time.

    ``None`` embedding means the embedder could not be loaded and retrieval is
    running lexical-only. Decomposition exists to add DENSE reach, and building
    it would re-enter the very model that just failed, so the caller falls back
    to the single-variant path.
    """
    if query_embedding is None:
        return None
    import daecore.server as _s
    from daecore.retrieval import query_variant_pairs
    return query_variant_pairs(_s._get_model(), query_text, query_embedding)


class _MemoryStoreUnavailable:
    """Sentinel: memory rows were RANKED but the store could not be opened.

    Distinct from ``None`` (nothing projected for the memory channel to rank)
    on purpose: the two used to share ``None``, so a transient store fault was
    reported to the caller as ``no_memory_index_rows`` — an actionable-looking
    "run refresh" claim that was false, rendered under a ``ranking_pipeline``
    of ``memory_lexical_fallback`` as if the fresh-install recovery path had
    legitimately engaged.
    """

    __slots__ = ()

    def __repr__(self) -> str:  # pragma: no cover — debugging aid only
        return '<MEMORY_STORE_UNAVAILABLE>'


MEMORY_STORE_UNAVAILABLE = _MemoryStoreUnavailable()


def _memory_hits_from_rows(
    rows: list[dict],
    *,
    query: str,
    limit: int,
    include_dormant: bool = True,
):
    """Convert fused memory result rows into store-backed search hits.

    Returns ``(hits, rank_metadata_by_memory_id)``. Governance decisions read the
    STORE copy, never the index row — the projection can lag the record by one
    outbox hop — so each row is hydrated by id. If any projected row cannot be
    hydrated, union the live store's lexical recovery path exactly as the
    pre-fusion ``hybrid_memory_hits`` path did. This recovers records stranded
    off the served generation without running a second index or reranker pass.

    ``hits`` is :data:`MEMORY_STORE_UNAVAILABLE` when the store cannot be
    opened at all. A locked, corrupt, or unprovisioned store is a fact about
    the memory channel and must never take an otherwise healthy corpus recall
    down with it — the corpus results are already computed by the time this
    runs — but it must also never masquerade as an empty projection.
    """
    import daecore.server as _s
    from daecore.memory.search import MemorySearchHit

    # No rows to hydrate needs no store. Opening one anyway made a broken store
    # fail a recall that had nothing to ask of it.
    if not rows:
        return [], {}
    try:
        store = _s._get_memory_store()
    except Exception:  # noqa: BLE001 — corpus recall survives a broken store
        return MEMORY_STORE_UNAVAILABLE, {}
    hits: list[MemorySearchHit] = []
    rank_metadata: dict[str, dict[str, int]] = {}
    seen: set[str] = set()
    missed = False
    for row in rows:
        memory_id = row.get('memory_id')
        if not memory_id:
            continue
        try:
            record = store.get(memory_id)
        except Exception:  # noqa: BLE001 — one unreadable record is not an outage
            missed = True
            continue
        if record is None:
            missed = True
            continue
        score = float(row.get('score') or 0.0)
        carried_ranks = {
            key: int(row[key])
            for key in ('fused_rank', 'hybrid_rank')
            if row.get(key) is not None
        }
        if carried_ranks:
            rank_metadata[memory_id] = carried_ranks
        hits.append(MemorySearchHit(
            record=record,
            score=round(score, 6),
            reasons=[f'hybrid={score:.4f}'],
        ))
        seen.add(record.id)
    if missed:
        from daecore.memory.search import search_memory

        try:
            recovered = search_memory(
                store,
                query,
                limit=max(limit * 4, limit),
                include_dormant=include_dormant,
            )
            for hit in recovered:
                if hit.record.id in seen:
                    continue
                hits.append(hit)
                seen.add(hit.record.id)
        except Exception:
            # A recovery scan is optional degraded coverage. One unreadable
            # record or scan must not take the already-ranked corpus down.
            pass
    return hits, rank_metadata


def _search_corpus(
    query_text: str,
    query_embedding,
    *,
    top_k: int,
    top_n: int,
    dense_threshold: float,
    cwd=None,
):
    """Search the whole configured corpus once for global top-K context.

    Corpus rows only: memory records live in the same index but are a
    separate channel with their own working-set gating —
    letting them surface here would double-count them against the memory
    channel and mislabel them as canonical corpus.

    ``cwd`` (the per-request relay-stamped launch directory) is threaded into
    the active-workspace resolution so the local boost tracks the request's
    workspace; None preserves the persisted-pointer behavior for the ctx-less
    callers (salience inference, timeline merge).
    """
    import daecore.server as _s
    import daecore.server.search as _pkg

    config = _s._get_config()
    workspace_ids, local_workspace_ids, foreign_floor = _pkg._resolve_scoping(
        config, None, cwd=cwd
    )
    needs_reconstitute = any(
        entry.source.reconstitute
        for entry in _s._configured_source_entries(
            config, workspace_selection=workspace_ids,
        )
    )
    inner_top_k = max(top_k * 3, top_k + 10) if needs_reconstitute else top_k
    raw = _s._get_searcher().hybrid_search(
        query_text,
        query_embedding,
        top_k=inner_top_k,
        top_n=max(top_n, inner_top_k),
        dense_threshold=dense_threshold,
        fusion=config.fusion.mode,
        alpha=config.fusion.alpha,
        query_variants=_pkg._query_variant_pairs(query_text, query_embedding),
        # Only LIVE corpus is recallable as current guidance; sealed rows are
        # excluded here just as on the recent-corpus/timeline path.
        facet_rowids=_s._get_searcher()._rowids_for_facets(
            None, corpus_state='live',
        ),
        workspace_rowids=_pkg._workspace_rowids_for(workspace_ids, config),
        local_workspace_ids=local_workspace_ids,
        foreign_floor=foreign_floor,
    )
    if needs_reconstitute:
        raw = _reconstitute_errors_entries(raw)
    return _pkg.attach_evidence(raw[:top_k], config, pipeline='hybrid_rerank')
