"""Shared, fail-soft observations for retrieval serving."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from daecore.server.lifecycle import get_context

CORPUS_EMBEDDER_UNAVAILABLE = 'corpus_embedder_unavailable'
CORPUS_INDEX_UNAVAILABLE = 'corpus_index_unavailable'
MEMORY_EMBEDDER_UNAVAILABLE = 'memory_embedder_unavailable'
MEMORY_INDEX_UNAVAILABLE = 'memory_index_unavailable'
RERANK_DEGRADED = 'rerank_degraded'


@dataclass(frozen=True, slots=True)
class SearchFaults:
    """What reduced one search, and what each fault means for its reply."""

    embedder: str | None = None
    corpus_index: str | None = None
    memory_index: str | None = None
    rerank: object | None = None

    @property
    def clear(self) -> bool:
        return all(fault is None for fault in (self.embedder, self.corpus_index, self.memory_index, self.rerank))

    @property
    def _rerank_code(self) -> str:
        return str(getattr(self.rerank, 'code', RERANK_DEGRADED))

    def notices(self, memory_context: dict[str, Any]) -> list[dict[str, Any]]:
        from daecore.server.notices import tool_notice

        notices = [tool_notice(fault) for fault in (self.embedder, self.corpus_index) if fault]
        if self.rerank is not None:
            notices.append({'code': self._rerank_code, 'message': str(getattr(self.rerank, 'message', RERANK_DEGRADED))})
        if memory_context.get('degraded'):
            notices.append(tool_notice('memory_channel_degraded', reason=memory_context.get('degradation_reason')))
        return notices

    def channels(self, items: list[dict[str, Any]], *, corpus_attempted: bool,
                 memory_context: dict[str, Any]) -> dict[str, dict[str, Any]]:
        """What each channel was asked for, delivered and, first of all, lost to."""
        corpus = [fault for fault in (self.embedder, self.corpus_index)
                  if fault in {CORPUS_EMBEDDER_UNAVAILABLE, CORPUS_INDEX_UNAVAILABLE}]
        memory = [str(memory_context.get('degradation_reason'))] if memory_context.get('degraded') else []
        shared = [] if self.rerank is None else [self._rerank_code]
        return {
            'corpus': _channel(items, 'corpus', corpus_attempted, [*corpus, *shared]),
            'memory': _channel(items, 'memory', bool(memory_context.get('attempted')), [*memory, *shared]),
        }


def _channel(items: list[dict[str, Any]], name: str, attempted: bool, faults: list[str]) -> dict[str, Any]:
    return {
        'attempted': attempted,
        'delivered': sum(item['channel'] == name for item in items),
        'degraded': attempted and bool(faults),
        'reason': faults[0] if attempted and faults else None,
    }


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

    from daecore._exclusive_lock import ExecutionQueueLockError
    from daecore.inference.execution import inference_wait
    from daecore.inference.model.registry import ModelStagingInProgress
    from daecore.inference.sequence_budget import QueryWindowExceeded

    try:
        # Dense retrieval is the regular path, so the query embedding waits for
        # its turn on a busy model queue, as reranking does after it.
        with inference_wait('required'):
            return get_context().embed(query), None
    except ModelStagingInProgress:
        if not staging_as_degradation:
            raise
    except (QueryWindowExceeded, ExecutionQueueLockError):
        # A model-queue lock fault is no embedder failure: no lexical
        # substitute, and it reaches the operator as itself.
        raise
    except Exception as exc:  # noqa: BLE001 - lexical retrieval remains available
        from daecore.inference.execution import record_failure
        from daecore.inference.profile import ModelRole
        from daecore.inference.providers import query_path_providers
        from daecore.inference.role_health import ROLE_HEALTH

        record_failure(exc, operation='query_embedding')
        # Health then reports the failing embedder, whatever stage failed.
        ROLE_HEALTH.failed(ModelRole.QUERY_EMBEDDING, exc, provider=query_path_providers()[0])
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
    'SearchFaults',
    'embed_query_or_degrade',
    'optional_observation',
]
