"""Shared, fail-soft observations for retrieval serving."""
from __future__ import annotations

CORPUS_EMBEDDER_UNAVAILABLE = 'corpus_embedder_unavailable'
CORPUS_INDEX_UNAVAILABLE = 'corpus_index_unavailable'
MEMORY_EMBEDDER_UNAVAILABLE = 'memory_embedder_unavailable'
MEMORY_INDEX_UNAVAILABLE = 'memory_index_unavailable'
DENSE_POOL_TRUNCATED = 'dense_pool_truncated'
RERANK_DEGRADED = 'rerank_degraded'


def embed_query_or_degrade(
    query: str,
    *,
    degradation_code: str = CORPUS_EMBEDDER_UNAVAILABLE,
    staging_as_degradation: bool = False,
):
    """Embed once, or return one typed lexical-fallback reason."""
    import daecore.server as server
    from daecore.inference.model.registry import ModelStagingInProgress

    try:
        return server._embed(query), None
    except ModelStagingInProgress:
        if not staging_as_degradation:
            raise
    except Exception:  # noqa: BLE001 - lexical retrieval remains available
        pass
    return None, degradation_code


def optional_observation(subject, name: str):
    """Read non-authoritative serving evidence without invalidating results."""
    try:
        return getattr(subject, name, None)
    except Exception:  # noqa: BLE001 - an observation cannot invalidate results
        return None


__all__ = [
    'CORPUS_EMBEDDER_UNAVAILABLE',
    'CORPUS_INDEX_UNAVAILABLE',
    'DENSE_POOL_TRUNCATED',
    'MEMORY_EMBEDDER_UNAVAILABLE',
    'MEMORY_INDEX_UNAVAILABLE',
    'RERANK_DEGRADED',
    'embed_query_or_degrade',
    'optional_observation',
]
