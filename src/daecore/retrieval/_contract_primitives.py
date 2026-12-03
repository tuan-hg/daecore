"""Shared field vocabulary and scalar checks for the retrieval wire contract."""
from __future__ import annotations

from typing import Any

REQUEST_KEYS = frozenset({
    'mode',
    'query',
    'reference',
    'workspaces',
    'focus',
    'id_prefix',
    'cwd',
    'include_bodies',
    'cursor',
    'recorded_from',
    'recorded_to',
})
RESPONSE_KEYS = frozenset({
    'schema_version',
    'ok',
    'mode',
    'request',
    'items',
    'ranking',
    'selection',
    'pending',
    'channels',
    'notices',
    'inspection',
    'error',
    'code',
    'retryable',
})
OTHER_FILES_SHOWN = 3
ITEM_KEYS = frozenset({
    'memory_revision',
    'reference', 'kind', 'channel', 'rank', 'score', 'score_kind', 'excerpt',
    'source', 'source_path', 'section_path', 'origin',
    'annotations', 'evidence', 'fused_rank', 'hybrid_rank',
    'pending_projection', 'usefulness_probability', 'selection_confident',
    'search_text_id', 'provenance', 'provenance_count', 'original_length',
    'truncated', 'created_at', 'origin_workspace_ids', 'recorded_at', 'time_basis',
})
RANKING_KEYS = frozenset({
    'pipeline', 'fusion', 'embedder', 'reranker', 'reranker_state',
    'generation', 'index_signature', 'memory_pipeline', 'identity',
})
CHANNEL_KEYS = frozenset({'corpus', 'memory'})
CHANNEL_STATE_KEYS = frozenset({'attempted', 'delivered', 'degraded', 'reason'})
NOTICE_KEYS = frozenset({'code', 'message', 'count', 'requested', 'served', 'reason'})
PROVENANCE_KEYS = frozenset({
    'id', 'memory_id', 'workspace_id', 'source', 'source_path', 'section_path',
    'qrel_target_id', 'atom_identity', 'content_revision_id',
    'revision_occurrence_id', 'correction_revision_identity',
})


class RetrievalContractError(ValueError):
    """The caller supplied or received a retrieval shape this runtime rejects. ``field`` names the request
    argument at fault when a caller supplied it."""

    def __init__(self, message: str, *, field: str | None = None) -> None:
        super().__init__(message)
        self.field = field


def closed_keys(value: dict[str, Any], allowed: frozenset[str], *, field: str) -> None:
    require_object(value, field=field)
    unknown = set(value).difference(allowed)
    if unknown:
        raise RetrievalContractError(
            f"unknown {field} field(s): " + ', '.join(sorted(map(str, unknown))), field=field,
        )


def exact_keys(value: dict[str, Any], expected: frozenset[str], *, field: str, optional: frozenset[str] = frozenset()) -> None:
    closed_keys(value, expected | optional if optional else expected, field=field)
    missing = expected.difference(value)
    if missing:
        raise RetrievalContractError(
            f"missing {field} field(s): " + ', '.join(sorted(missing)), field=field,
        )


def integer(value: object, *, field: str, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise RetrievalContractError(f'{field} must be an integer >= {minimum}', field=field)
    return value


def require_object(value: object, *, field: str) -> None:
    if not isinstance(value, dict):
        raise RetrievalContractError(f'{field} must be an object', field=field)


def nullable_object(value: object, *, field: str) -> None:
    if value is not None and not isinstance(value, dict):
        raise RetrievalContractError(f'{field} must be an object or null', field=field)


def nullable_string(value: object, *, field: str) -> None:
    """Check a wire string without applying request-text normalization."""
    if value is not None and not isinstance(value, str):
        raise RetrievalContractError(f'{field} must be a string or null', field=field)
