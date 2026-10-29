"""Shared, fail-soft observations for retrieval serving."""
from __future__ import annotations

from daecore.server.lifecycle import get_context

CORPUS_EMBEDDER_UNAVAILABLE = 'corpus_embedder_unavailable'
CORPUS_INDEX_UNAVAILABLE = 'corpus_index_unavailable'
MEMORY_EMBEDDER_UNAVAILABLE = 'memory_embedder_unavailable'
MEMORY_INDEX_UNAVAILABLE = 'memory_index_unavailable'
RERANK_DEGRADED = 'rerank_degraded'


def embed_query_or_degrade(
    query: str,
    *,
    degradation_code: str = CORPUS_EMBEDDER_UNAVAILABLE,
    staging_as_degradation: bool = False,
):
    """Encode all forms once, or retain the original lexical query and its fault.

    A query longer than the embedder reads is the request's fault, not the
    embedder's: it reaches the caller, which refuses it.
    """

    from daecore.inference.execution import inference_wait
    from daecore.inference.model.registry import ModelStagingInProgress
    from daecore.inference.sequence_budget import QueryWindowExceeded

    try:
        # Dense retrieval is the regular path, so the query embedding waits for
        # its turn on a busy model queue; only optional reranking is skipped.
        with inference_wait('required'):
            return get_context().embed(query), None
    except ModelStagingInProgress:
        if not staging_as_degradation:
            raise
    except QueryWindowExceeded:
        raise
    except Exception as exc:  # noqa: BLE001 - lexical retrieval remains available
        from daecore.inference.execution import record_failure

        record_failure(exc, operation='query_embedding')
    return [(query, None)], degradation_code


def optional_observation(subject, name: str):
    """Read non-authoritative serving evidence without invalidating results."""
    try:
        return getattr(subject, name, None)
    except Exception:  # noqa: BLE001 - an observation cannot invalidate results
        return None


__all__ = [
    'CORPUS_EMBEDDER_UNAVAILABLE',
    'CORPUS_INDEX_UNAVAILABLE',
    'MEMORY_EMBEDDER_UNAVAILABLE',
    'MEMORY_INDEX_UNAVAILABLE',
    'RERANK_DEGRADED',
    'embed_query_or_degrade',
    'optional_observation',
]
