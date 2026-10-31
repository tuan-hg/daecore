"""Bounded in-memory query vectors for one immutable embedding session."""
from __future__ import annotations

import hashlib
import json
import sys
import weakref
from collections import OrderedDict
from concurrent.futures import Future
from threading import RLock

from daecore.request_deadline import current_deadline, wait_future

_QUERY_CACHE_BYTES = 2 * 1024 * 1024
_MAX_PENDING = 32
_IMMUTABLE_OWNER = object()


def _encode(outputs, count):
    import numpy as np

    encoded = []
    for output in outputs:
        vector = np.asarray(output)
        if (vector.ndim != 1 or not vector.size or vector.dtype.kind not in 'fiu'
                or not np.isfinite(vector).all()):
            raise ValueError('query embedding returned an invalid vector')
        encoded.append((vector.dtype.str, vector.tobytes()))
        if len(encoded) > count:
            raise ValueError('query embedding returned too many vectors')
    if len(encoded) != count or len({(dtype, len(blob)) for dtype, blob in encoded}) != 1:
        raise ValueError('query embedding count or dimensions differ from the input batch')
    return tuple(encoded)


def _decode(encoded):
    import numpy as np

    # Callers own writable copies. They can never mutate a later cache hit.
    result = [np.frombuffer(blob, dtype=dtype).copy() for dtype, blob in encoded]
    _check_deadline()
    return result


def _check_deadline():
    if (deadline := current_deadline()) is not None:
        deadline.check()


def _embed(model, forms):
    _check_deadline()
    encoded = _encode(model.embed(forms, input_role='query'), len(forms))
    _check_deadline()
    return encoded


def _entry_bytes(key, encoded):
    # Include Python objects and a conservative allowance for dictionary nodes.
    return sys.getsizeof(key) + sys.getsizeof(encoded) + 384 + sum(
        sys.getsizeof(pair) + sys.getsizeof(pair[0]) + sys.getsizeof(pair[1]) for pair in encoded
    )


class QueryEmbeddingCache:
    """Reuse whole query-form batches; never change inference batch geometry.

    A session owns fixed model bytes, tokenizer/input roles, provider and precision.
    A replacement session invalidates its predecessor. Weak ownership releases
    vectors when the model is dropped, without retaining its native allocation.
    Queries themselves are not retained. Failed batches are not cached and do
    not evict unrelated vectors; identical calls share the in-flight result.
    Each caller waits within its own deadline. If the first call fails, live
    followers retry independently once, retaining their original budgets.
    """

    def __init__(self, capacity=_QUERY_CACHE_BYTES):
        if type(capacity) is not int or capacity < 0:
            raise ValueError('query cache capacity must be a nonnegative byte count')
        self.capacity = capacity
        self._lock = RLock()
        self._owner = None
        self._identity = None
        self._epoch = 0
        self._entries = OrderedDict()
        self._pending = {}
        self._bytes = 0
        self._hits = self._misses = self._coalesced = self._evictions = self._invalidations = 0
        self._bypasses = 0

    def _clear(self):
        self._entries.clear()
        self._pending.clear()
        self._bytes = 0
        self._epoch += 1
        self._invalidations += 1

    def _retire(self, owner):
        with self._lock:
            if self._owner is owner:
                self._clear()
                self._owner = None

    def snapshot(self):
        with self._lock:
            return {
                'hits': self._hits, 'misses': self._misses, 'coalesced': self._coalesced,
                'evictions': self._evictions, 'invalidations': self._invalidations,
                'bytes': self._bytes, 'capacity_bytes': self.capacity,
                'entries': len(self._entries), 'in_flight': len(self._pending),
                'bypasses': self._bypasses,
            }

    def embed(self, model, forms):
        _check_deadline()
        if not forms or any(not isinstance(text, str) for text in forms):
            raise ValueError('query cache requires a nonempty batch of exact query forms')
        # Length-delimited JSON preserves form boundaries and Unicode exactly.
        key = hashlib.sha256(json.dumps(tuple(forms), ensure_ascii=True).encode('ascii')).digest()
        identity = getattr(model, 'execution_identity', _IMMUTABLE_OWNER)
        if identity is None:
            with self._lock:
                self._clear()
                self._bypasses += 1
            return _decode(_embed(model, forms))
        try:
            owner = weakref.ref(model, self._retire)
        except TypeError:
            # Cache ownership must not narrow the embedding interface.
            with self._lock:
                self._bypasses += 1
            return _decode(_embed(model, forms))
        with self._lock:
            if self._owner is None or self._owner() is not model or self._identity != identity:
                self._clear()
                self._owner = owner
                self._identity = identity
            epoch = self._epoch
            entry = self._entries.get(key)
            if entry is not None:
                self._entries.move_to_end(key)
                self._hits += 1
                return _decode(entry[0])
            pending = self._pending.get(key)
            if pending is not None:
                self._coalesced += 1
                leader = False
            else:
                self._misses += 1
                leader = True
                # Overflow and explicitly disabled caches run without adding
                # retained or pending work. Ordinary request admission owns CPU.
                pending = Future() if self.capacity and len(self._pending) < _MAX_PENDING else None
                if pending is not None:
                    self._pending[key] = pending
                else:
                    self._bypasses += 1
        if not leader:
            encoded = wait_future(pending)
            # Failed shared work does not carry its caller's error or budget
            # into a peer. A retry uses only this caller's exact form batch,
            # without joining another future or starting a retry chain.
            return _decode(_embed(model, forms) if encoded is None else encoded)
        try:
            encoded = _embed(model, forms)
        except BaseException:
            with self._lock:
                if pending is not None and self._pending.get(key) is pending:
                    del self._pending[key]
            if pending is not None:
                # Include cancellation/expiry without propagating another
                # thread's BaseException or retaining its traceback and inputs.
                pending.set_result(None)
            raise
        with self._lock:
            if pending is not None and self._pending.get(key) is pending:
                del self._pending[key]
                size = _entry_bytes(key, encoded)
                if (epoch == self._epoch and size <= self.capacity
                        and getattr(model, 'execution_identity', _IMMUTABLE_OWNER) == identity):
                    while self._bytes + size > self.capacity:
                        _, (_, removed_bytes) = self._entries.popitem(last=False)
                        self._bytes -= removed_bytes
                        self._evictions += 1
                    self._entries[key] = (encoded, size)
                    self._bytes += size
                elif size > self.capacity:
                    self._bypasses += 1
        if pending is not None:
            pending.set_result(encoded)
        return _decode(encoded)


QUERY_EMBEDDINGS = QueryEmbeddingCache()
