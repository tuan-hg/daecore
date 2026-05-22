"""Retrieval, indexing, search, and context-composition modules."""

from __future__ import annotations

from typing import Any

_FACADE_EXPORTS = {
    'capture_context_source_results',
    'matches_substring_for',
    'query_variant_pairs',
}

__all__ = sorted(_FACADE_EXPORTS)


def __getattr__(name: str) -> Any:
    if name in _FACADE_EXPORTS:
        from daecore.retrieval import facade

        return getattr(facade, name)
    raise AttributeError(f'module {__name__!r} has no attribute {name!r}')
