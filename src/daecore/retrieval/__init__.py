"""Shared retrieval helpers used by CLI, MCP, and evaluation workflows."""
from __future__ import annotations

from typing import Any


def query_variant_pairs(
    model,
    query_text: str,
    *,
    cache=None,
) -> list[tuple[str, Any]]:
    """Encode the original query and its subqueries in one role-aware batch."""
    from daecore.retrieval.searcher import query_variants

    variants = query_variants(query_text)
    if not variants:
        return []
    embedded = cache.embed(model, variants) if cache is not None else model.embed(variants, input_role='query')
    return list(zip(variants, embedded, strict=True))


def matches_substring_for(content: str | None) -> str:
    """Pick a stable phrase from a chunk that retrieval matching can grep on."""
    text = (content or '').strip()
    if not text:
        return ''
    first_para = text.split('\n\n', 1)[0].strip()
    snippet = first_para.split('\n', 1)[0]
    return snippet[:120].strip()


__all__ = ['matches_substring_for', 'query_variant_pairs']
