"""Validate query text before retrieval work starts."""
from __future__ import annotations

_MCP_MAX_QUERY_CHARS = 4000


class QueryTooLongError(ValueError):
    """A request query exceeded the explicit server boundary."""


def validate_query(query) -> str:
    if not isinstance(query, str):
        raise ValueError("query must be a string")
    if not query.strip():
        raise ValueError("query must be non-empty")
    if len(query) > _MCP_MAX_QUERY_CHARS:
        raise QueryTooLongError(
            f"query exceeds the {_MCP_MAX_QUERY_CHARS}-character request limit"
        )
    return query
