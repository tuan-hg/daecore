"""Shared retrieval helpers used by CLI, MCP, agentic, and eval workflows."""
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
