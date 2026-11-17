"""Exact, bounded, RAM-only caches for the two expensive pure retrieval stages.

The first-stage cache keeps one fused candidate head per exact query batch and
eligibility snapshot; the rerank cache keeps one complete score vector per
exact ordered batch and realization. Neither caches a public response,
a degraded result, or anything that depends on lifecycle, focus, historical
substitution or credit: those are recomputed on every call. Keys bind the
reader owner, the scoped index watermark and the canonical memory revision,
so a write retires stale entries and a late load cannot restore retired state.
"""
from __future__ import annotations

import hashlib
import json
import math
import sys
import weakref
from collections import OrderedDict
from threading import RLock

from daecore.retrieval.dense import ByteCache
from daecore.retrieval.resource_budget import (
    ACTIVITY_CACHE_BYTES,
    FIRST_STAGE_CACHE_BYTES,
    RERANK_CACHE_BYTES,
)


def _digest(*parts) -> bytes:
    digest = hashlib.sha256()
    for part in parts:
        encoded = part if isinstance(part, bytes) else json.dumps(part, sort_keys=True, ensure_ascii=True).encode('ascii')
        digest.update(len(encoded).to_bytes(8, 'big') + encoded)
    return digest.digest()


def first_stage_key(owner, variants, selection, *, watermark, lexical_revision, canonical_revision, profile) -> tuple:
    """Bind exact forms and vectors, the eligibility predicate, and both watermarks."""
    if type(canonical_revision) is not int or canonical_revision < 0:
        raise ValueError('candidate caching requires a known canonical memory revision')
    parameters = []
    for value in selection.parameters:
        if isinstance(value, bytes | bytearray | memoryview):
            parameters.append({'blob': bytes(value).hex()})
        elif value is None or isinstance(value, str | int | float):
            parameters.append(value)
        else:
            raise TypeError('candidate filters require SQLite scalar parameters')
    forms = _digest(
        [text for text, _ in variants],
        b''.join(_vector_bytes(embedding) for _, embedding in variants),
        selection.sql, parameters, sorted(selection.scopes or ()) if selection.scopes is not None else None,
        profile,
    )
    # BM25 term frequencies are installation-wide: an unrelated workspace's
    # text change may change keyword order without changing this scope's rows.
    return (owner, forms, (int(watermark), int(lexical_revision)), canonical_revision)


def _vector_bytes(embedding) -> bytes:
    if embedding is None:
        return b'\0'
    import numpy as np

    return np.asarray(embedding, dtype='<f4').tobytes()


def first_stage_size(value) -> int:
    # The four containers hold only scalar identities, scores and timings.
    # Shared integer keys count once; container tables and float objects count
    # too, rather than estimating every dict entry as one small fixed slot.
    objects = [value, *value]
    for part in value:
        objects.extend(part)
        if isinstance(part, dict):
            objects.extend(part.values())
    return sum(sys.getsizeof(item) for item in {id(item): item for item in objects}.values()) + 256


FIRST_STAGE = ByteCache(FIRST_STAGE_CACHE_BYTES)
ACTIVITY_BODIES = ByteCache(ACTIVITY_CACHE_BYTES)


class RerankScoreCache:
    """Complete batch logits, owned by one reranker and its serving realization.

    A call is served entirely from cache or scores every pair together: a
    logit depends on the padded batch its pair was scored in (measured drift
    up to 0.016 on the CUDA fp16 cross-encoder, enough to reorder near-ties),
    so scores from overlapping batches are never combined. A replacement
    reranker retires every entry. A recovered worker that rebuilds the same
    reranker's session keeps them, since it runs the same realization; a hit
    then runs no inference, so it says nothing about the new worker. Only
    complete, finite fresh score vectors are stored; a failed call stores
    nothing and leaves the other entries intact. An unregistered reranker
    without a serving identity bypasses caching visibly.
    """

    def __init__(self, capacity=RERANK_CACHE_BYTES):
        if type(capacity) is not int or capacity < 0:
            raise ValueError('rerank cache capacity must be a nonnegative byte count')
        self.capacity = capacity
        self._lock = RLock()
        self._owner = None
        self._entries = OrderedDict()
        self._bytes = 0
        self._hits = self._misses = self._evictions = self._invalidations = self._bypasses = 0

    def _clear(self):
        self._entries.clear()
        self._bytes = 0
        self._invalidations += 1

    def _retire(self, owner):
        with self._lock:
            if self._owner is owner:
                self._clear()
                self._owner = None

    def snapshot(self):
        with self._lock:
            return {'hits': self._hits, 'misses': self._misses, 'evictions': self._evictions,
                    'invalidations': self._invalidations, 'bypasses': self._bypasses,
                    'bytes': self._bytes, 'capacity_bytes': self.capacity, 'entries': len(self._entries)}

    @staticmethod
    def identity(reranker):
        parts = tuple(getattr(reranker, name, None) for name in (
            'model_manifest_sha256', 'serving_realization_sha256', 'ranking_contract_sha256'))
        return parts if all(isinstance(part, str) and part for part in parts) else None

    def scores(self, reranker, query_text, pairs, *, stats=None):
        """Return one finite score per ``(text_sha256, passage)`` pair, in order.

        ``stats``, when given, receives how many pairs this call served from cache.
        """
        identity = self.identity(reranker)
        try:
            owner = weakref.ref(reranker, self._retire) if identity is not None else None
        except TypeError:
            owner = None
        if owner is None or not self.capacity:
            with self._lock:
                self._bypasses += 1
            if stats is not None:
                stats['cached_pairs'] = 0
            return self._score(reranker, query_text, [passage for _, passage in pairs])
        key = _digest(identity, query_text, [text_hash for text_hash, _ in pairs])
        with self._lock:
            if self._owner is None or self._owner() is not reranker:
                self._clear()
                self._owner = owner
            found = self._entries.get(key)
            if found is not None:
                self._entries.move_to_end(key)
            self._hits += len(pairs) if found is not None else 0
            self._misses += 0 if found is not None else len(pairs)
        if stats is not None:
            stats['cached_pairs'] = len(pairs) if found is not None else 0
        if found is not None:
            return list(found[0])
        fresh = self._score(reranker, query_text, [passage for _, passage in pairs])
        scores = tuple(fresh)
        # Include the digest, tuple, floats and the LRU node. No passage text
        # or query is retained, and a caller cannot mutate a cached vector.
        size = sys.getsizeof(key) + sys.getsizeof(scores) + sum(map(sys.getsizeof, scores)) + 128
        with self._lock:
            if (self._owner is not None and self._owner() is reranker
                    and key not in self._entries and size <= self.capacity):
                while self._bytes + size > self.capacity:
                    _, (_, evicted_size) = self._entries.popitem(last=False)
                    self._bytes -= evicted_size
                    self._evictions += 1
                self._entries[key] = (scores, size)
                self._bytes += size
        return fresh

    @staticmethod
    def _score(reranker, query_text, passages):
        if not passages:
            return []
        scores = [float(score) for score in reranker.rerank(query_text, passages)]
        if len(scores) != len(passages) or any(not math.isfinite(score) for score in scores):
            raise ValueError('rerank returned an invalid score vector')
        return scores


RERANK_SCORES = RerankScoreCache()


__all__ = ['ACTIVITY_BODIES', 'FIRST_STAGE', 'RERANK_SCORES', 'RerankScoreCache', 'first_stage_key', 'first_stage_size']
