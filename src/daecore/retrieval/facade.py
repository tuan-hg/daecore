"""Shared retrieval helpers used by CLI, MCP, and agentic workflows.

A prior audit flagged this file as a thin shim and proposed inlining
its contents into :mod:`daecore.retrieval.searcher`. The module earns its place
now that :func:`capture_context_source_results` lives here too — it is
the canonical retrieval facade consumed by ``daecore memory
capture-context`` plus the per-source recall paths. Keeping a separate
module keeps that facade discoverable without dragging the searcher's
internals into every caller's import graph.
"""
from __future__ import annotations

from typing import Any

from daecore import storage
from daecore.retrieval.searcher import query_variants


def query_variant_pairs(
    model,
    query_text: str,
    query_embedding,
) -> list[tuple[str, Any]]:
    """Return query variants paired with their embeddings.

    The first variant is the original query and reuses the caller-provided
    embedding. Follow-up variants are embedded here so every caller uses the
    same query decomposition behavior.
    """
    variants = query_variants(query_text)
    if not variants:
        return [(query_text, query_embedding)]
    if len(variants) == 1:
        return [(variants[0], query_embedding)]
    embedded = list(
        model.embed([
            storage.EMBED_QUERY_PREFIX + variant
            for variant in variants[1:]
        ])
    )
    return [(variants[0], query_embedding), *zip(variants[1:], embedded, strict=True)]


def matches_substring_for(content: str | None) -> str:
    """Pick a stable phrase from a chunk that retrieval matching can grep on."""
    text = (content or '').strip()
    if not text:
        return ''
    first_para = text.split('\n\n', 1)[0].strip()
    snippet = first_para.split('\n', 1)[0]
    return snippet[:120].strip()


def capture_context_source_results(
    searcher,
    config,
    source,
    query: str,
    q_emb,
    *,
    max_per_source: int,
    threshold: float,
    query_variants,
) -> list[dict]:
    """Run a per-source hybrid search + reconstitute + evidence-attach pass.

    Used by ``daecore memory capture-context`` to gather one source's
    contribution to a per-case retrieval bundle. The inner top-k is
    over-fetched when the source has ``reconstitute = true`` so the
    reconstitution stage has enough candidates to assemble multi-chunk
    entries without dropping below ``max_per_source``.
    """
    from daecore.agentic import attach_evidence
    from daecore.retrieval.reconstitution import reconstitute_errors_entries

    inner_top_k = (
        max(max_per_source * 3, max_per_source + 10)
        if source.reconstitute
        else max_per_source
    )
    raw = searcher.hybrid_search(
        query,
        q_emb,
        source_filter=source.name,
        top_k=inner_top_k,
        top_n=max(inner_top_k, 20),
        dense_threshold=threshold,
        fusion=config.fusion.mode,
        alpha=config.fusion.alpha,
        query_variants=query_variants,
    )
    if source.reconstitute:
        raw = reconstitute_errors_entries(raw)
    return attach_evidence(
        raw[:max_per_source],
        config,
        pipeline='hybrid_rerank',
    )
