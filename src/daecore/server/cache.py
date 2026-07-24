"""Small in-process result cache for the Daecore MCP server."""
from __future__ import annotations

import threading
from collections import OrderedDict
from pathlib import Path

from daecore import envconf

_CACHE_MAX = 64
CACHE_MAX = _CACHE_MAX
type CacheValue = tuple[str, int | None, list[dict] | None]
_RESULT_CACHE: OrderedDict[tuple, CacheValue] = OrderedDict()
type IndexCacheIdentity = tuple[tuple[int, float, int], int, int]
_CACHE_INDEX_IDENTITY: IndexCacheIdentity | None = None

# One lock covers the LRU dict AND the index identity: tool calls run on up
# to four concurrent worker threads (tool_runtime's timed-worker slots), and
# the compound sequences below (contains -> move_to_end -> read,
# len -> popitem, compare -> clear -> set) are not atomic under interleaving
# even with the GIL — an eviction or watermark clear landing mid-sequence in
# another thread raises KeyError or serves a just-invalidated entry.
_LOCK = threading.Lock()


def enabled() -> bool:
    return bool(envconf.get('DAECORE_RESULT_CACHE'))


def _read_index_identity(index_path: str | Path) -> IndexCacheIdentity | None:
    """Return the serving generation plus the resolved database fingerprint.

    The generation number detects pointer flips even when pointer and database
    file stats collide. The resolved database stat detects in-place delta
    updates within one generation. An unavailable identity is a cache miss,
    never permission to serve an entry of unknown provenance.
    """

    from daecore.storage.index_generations import (
        GenerationActivationError,
        generation_token,
        resolve_index_path,
    )

    try:
        token = generation_token(index_path)
        stat = resolve_index_path(index_path).stat()
    except (GenerationActivationError, OSError):
        return None
    return token, stat.st_mtime_ns, stat.st_size


def _bind_index_locked(index_path: str | Path) -> bool:
    """Bind the cache to the current index identity, clearing on any change.

    Caller must hold ``_LOCK`` — the compare/clear/set must be atomic with
    the read that follows it.
    """

    global _CACHE_INDEX_IDENTITY
    current = _read_index_identity(index_path)
    if current is None:
        _RESULT_CACHE.clear()
        _CACHE_INDEX_IDENTITY = None
        return False
    if current != _CACHE_INDEX_IDENTITY:
        _RESULT_CACHE.clear()
        _CACHE_INDEX_IDENTITY = current
    return True


def lookup(
    key: tuple,
    index_path: str | Path,
) -> tuple[CacheValue | None, IndexCacheIdentity | None]:
    """Return a cached value and the index identity the query must stay on.

    A miss still returns the current identity. Callers pass that identity back
    to :func:`put` after computing the result, which prevents a query started
    on one serving generation from being published under a later generation.
    """
    if not enabled():
        return None, None
    with _LOCK:
        if not _bind_index_locked(index_path):
            return None, None
        identity = _CACHE_INDEX_IDENTITY
        if key in _RESULT_CACHE:
            _RESULT_CACHE.move_to_end(key)
            return _RESULT_CACHE[key], identity
        return None, identity


def put(
    key: tuple,
    body: str,
    hits: int | None,
    results: list[dict] | None = None,
    *,
    expected_identity: IndexCacheIdentity | None,
    index_path: str | Path,
) -> bool:
    """Store a result only if the serving identity has not changed."""
    global _CACHE_INDEX_IDENTITY
    if not enabled() or expected_identity is None:
        return False
    with _LOCK:
        current = _read_index_identity(index_path)
        if current is None:
            _RESULT_CACHE.clear()
            _CACHE_INDEX_IDENTITY = None
            return False
        if current != expected_identity:
            _RESULT_CACHE.clear()
            _CACHE_INDEX_IDENTITY = current
            return False
        if current != _CACHE_INDEX_IDENTITY:
            _RESULT_CACHE.clear()
            _CACHE_INDEX_IDENTITY = current
        _RESULT_CACHE[key] = (body, hits, results)
        if len(_RESULT_CACHE) > _CACHE_MAX:
            _RESULT_CACHE.popitem(last=False)
        return True


def clear() -> None:
    global _CACHE_INDEX_IDENTITY
    with _LOCK:
        _RESULT_CACHE.clear()
        _CACHE_INDEX_IDENTITY = None


def index_identity() -> IndexCacheIdentity | None:
    with _LOCK:
        return _CACHE_INDEX_IDENTITY


def mark_index_refreshed(index_path: str | Path) -> None:
    """Clear and bind the cache after an in-process index mutation."""

    global _CACHE_INDEX_IDENTITY
    current = _read_index_identity(index_path)
    with _LOCK:
        _RESULT_CACHE.clear()
        _CACHE_INDEX_IDENTITY = current
