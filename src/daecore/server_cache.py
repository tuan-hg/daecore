"""Small in-process result cache for the Daecore MCP server."""
from __future__ import annotations

import os
from collections import OrderedDict
from pathlib import Path

from daecore import envconf

_CACHE_MAX = 64
CACHE_MAX = _CACHE_MAX
_RESULT_CACHE: OrderedDict[tuple, tuple[str, int | None, list[dict] | None]] = OrderedDict()
_CACHE_INDEX_MTIME: float = 0.0


def enabled() -> bool:
    return bool(envconf.get('DAECORE_RESULT_CACHE'))


def _check_mtime(index_path: str | Path) -> None:
    """Drop the whole cache if the index DB has changed under us."""
    global _CACHE_INDEX_MTIME
    try:
        current = Path(index_path).stat().st_mtime
    except OSError:
        return
    if current > _CACHE_INDEX_MTIME:
        _RESULT_CACHE.clear()
        _CACHE_INDEX_MTIME = current


def get(
    key: tuple,
    index_path: str | Path,
) -> tuple[str, int | None, list[dict] | None] | None:
    if not enabled():
        return None
    _check_mtime(index_path)
    if key in _RESULT_CACHE:
        _RESULT_CACHE.move_to_end(key)
        return _RESULT_CACHE[key]
    return None


def put(
    key: tuple,
    body: str,
    hits: int | None,
    results: list[dict] | None = None,
) -> None:
    if not enabled():
        return
    _RESULT_CACHE[key] = (body, hits, results)
    if len(_RESULT_CACHE) > _CACHE_MAX:
        _RESULT_CACHE.popitem(last=False)


def clear() -> None:
    _RESULT_CACHE.clear()


def index_mtime() -> float:
    return _CACHE_INDEX_MTIME


def set_index_mtime(value: float) -> None:
    global _CACHE_INDEX_MTIME
    _CACHE_INDEX_MTIME = value


def mark_index_refreshed(index_path: str | Path) -> None:
    """Watermark the cache after an in-process rebuild."""
    global _CACHE_INDEX_MTIME
    try:
        _CACHE_INDEX_MTIME = Path(index_path).stat().st_mtime
    except OSError:
        _CACHE_INDEX_MTIME = float('inf')
