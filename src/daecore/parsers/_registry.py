"""The sole parser registry, independent of dispatcher imports."""
from __future__ import annotations

from ._source import Parser

_REGISTRY: dict[str, Parser] = {}


def register(name: str):
    """Decorator: register a parser under `name`.

    `auto` is the sole registered parser; the per-shape extractors in
    `builtin.py` are plain functions `auto` dispatches to, not registry entries.
    """
    def _decorator(fn: Parser) -> Parser:
        if name in _REGISTRY:
            raise ValueError(f"parser {name!r} already registered")
        _REGISTRY[name] = fn
        return fn
    return _decorator


def get(name: str) -> Parser:
    """Look up a parser by name. Raises KeyError if missing."""
    if name not in _REGISTRY:
        raise KeyError(
            f"parser {name!r} is not registered. Available: {sorted(_REGISTRY)}"
        )
    return _REGISTRY[name]


def names() -> list[str]:
    return sorted(_REGISTRY)
