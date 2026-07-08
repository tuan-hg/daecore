"""Small in-process result cache for the Daecore MCP server."""
from __future__ import annotations

import threading
from collections import OrderedDict
from pathlib import Path

from daecore import envconf

_CACHE_MAX = 64
CACHE_MAX = _CACHE_MAX
_RESULT_CACHE: OrderedDict[tuple, tuple[str, int | None, list[dict] | None]] = OrderedDict()
_CACHE_INDEX_MTIME: float = 0.0

# One lock covers the LRU dict AND the mtime watermark: tool calls run on up
# to four concurrent worker threads (tool_runtime's timed-worker slots), and
# the compound sequences below (contains -> move_to_end -> read,
# len -> popitem, compare -> clear -> set) are not atomic under interleaving
# even with the GIL — an eviction or watermark clear landing mid-sequence in
# another thread raises KeyError or serves a just-invalidated entry.
_LOCK = threading.Lock()


def enabled() -> bool:
    return bool(envconf.get('DAECORE_RESULT_CACHE'))


def _check_mtime_locked(index_path: str | Path) -> None:
    """Drop the whole cache if the index DB changed underneath.

    Caller must hold ``_LOCK`` — the compare/clear/set must be atomic with
    the read that follows it.
    """
    global _CACHE_INDEX_MTIME
    from daecore.storage.index_generations import resolve_index_path
    try:
        current = resolve_index_path(Path(index_path)).stat().st_mtime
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
    with _LOCK:
        _check_mtime_locked(index_path)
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
    with _LOCK:
        _RESULT_CACHE[key] = (body, hits, results)
        if len(_RESULT_CACHE) > _CACHE_MAX:
            _RESULT_CACHE.popitem(last=False)


def clear() -> None:
    with _LOCK:
        _RESULT_CACHE.clear()


def index_mtime() -> float:
    with _LOCK:
        return _CACHE_INDEX_MTIME


def set_index_mtime(value: float) -> None:
    global _CACHE_INDEX_MTIME
    with _LOCK:
        _CACHE_INDEX_MTIME = value


def mark_index_refreshed(index_path: str | Path) -> None:
    """Watermark the cache after an in-process rebuild."""
    global _CACHE_INDEX_MTIME
    from daecore.storage.index_generations import resolve_index_path
    try:
        mtime = resolve_index_path(Path(index_path)).stat().st_mtime
    except OSError:
        mtime = float('inf')
    with _LOCK:
        _CACHE_INDEX_MTIME = mtime
