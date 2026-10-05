"""Bounded, single-use embedding hints owned by one serving lifetime."""
from __future__ import annotations

import threading
import time
from collections import OrderedDict
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class _Entry:
    identity: object
    producer: object
    record_id: str
    at: float
    dtype: str
    vector: bytes
    size: int


class EmbeddingHandoff:
    """A hint saves inference, never a canonical read or publication check.

    Entries exist before a writer can expose its outbox obligation. Failed
    writers discard only their own entries; successful writers leave one use
    for projection. Expiration, generation changes and bounds prune during
    work. There is no timer, disk state, or inference on a cache miss.
    """

    def __init__(self, *, max_bytes=1 << 20, max_entries=64, max_age=60., clock=time.monotonic):
        self.max_bytes, self.max_entries, self.max_age = max_bytes, max_entries, max_age
        self.clock = clock
        self._lock = threading.Lock()
        self._entries = OrderedDict()
        self._bytes = 0
        self._closed = False
        self._producer = ContextVar('embedding_hint_producer', default=None)

    def _remove(self, key):
        entry = self._entries.pop(key)
        self._bytes -= entry.size
        return entry

    def _prune(self, now, identity):
        for key, entry in list(self._entries.items()):
            if now - entry.at >= self.max_age or entry.identity != identity:
                self._remove(key)

    @contextmanager
    def producer(self):
        owner = object()
        token = self._producer.set(owner)

        def discard_owned():
            with self._lock:
                for key, entry in list(self._entries.items()):
                    if entry.producer is owner:
                        self._remove(key)

        try:
            yield discard_owned
        except BaseException:
            discard_owned()
            raise
        finally:
            self._producer.reset(token)

    def put(self, content, identity, vector, *, dimension, record_id):
        producer = self._producer.get()
        if producer is None:
            return
        raw = content.encode('utf-8')
        array = np.asarray(vector)
        now = self.clock()
        with self._lock:
            self._prune(now, identity)
            if (self._closed or identity is None or array.ndim != 1 or array.size != dimension
                    or array.dtype.kind not in 'fiu' or not np.isfinite(array).all()):
                return
            encoded = array.tobytes()
            size = len(raw) + len(encoded)
            if size > self.max_bytes or self.max_entries < 1:
                return
            key = (raw, identity)
            if key in self._entries:
                self._remove(key)
            while self._entries and (len(self._entries) >= self.max_entries or self._bytes + size > self.max_bytes):
                self._remove(next(iter(self._entries)))
            self._entries[key] = _Entry(identity, producer, record_id, now, array.dtype.str, encoded, size)
            self._bytes += size

    def take(self, content, identity, *, dimension):
        with self._lock:
            self._prune(self.clock(), identity)
            key = (content.encode('utf-8'), identity)
            if self._closed or identity is None or key not in self._entries:
                return None
            entry = self._remove(key)
        result = np.frombuffer(entry.vector, dtype=entry.dtype).copy()
        return result if result.size == dimension else None

    def discard_record(self, record_id):
        with self._lock:
            for key, entry in list(self._entries.items()):
                if entry.record_id == record_id or self.clock() - entry.at >= self.max_age:
                    self._remove(key)

    def close(self):
        with self._lock:
            self._closed = True
            self._entries.clear()
            self._bytes = 0

    def snapshot(self):
        """Content-free diagnostics; reads do not start maintenance work."""
        with self._lock:
            return {'entries': len(self._entries), 'bytes': self._bytes}
