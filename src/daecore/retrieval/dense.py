"""Exact cosine search: bounded encrypted reads, one block for all query forms."""
from __future__ import annotations

from collections import OrderedDict
from concurrent.futures import Future
from dataclasses import dataclass
from itertools import groupby
from threading import Lock

import numpy as np

from daecore.storage.search_atoms import DENSE_BLOCK_ROWS


@dataclass(frozen=True)
class _Block:
    ids: np.ndarray
    hashes: np.ndarray
    vectors: np.ndarray
    norms: np.ndarray

    @property
    def nbytes(self):
        return sum(value.nbytes for value in (self.ids, self.hashes, self.vectors, self.norms)) + 512


class _BlockCache:
    """Process-wide byte bound with one loader per key and no cached failures.

    Retains at most 1 GiB of plaintext vectors, norms and identity hashes.
    SQLite page caches, active blocks and scoring buffers use additional RAM.
    Scans larger than this LRU capacity can reload every block on every query.
    Owners retire their entries on close; a late load cannot republish them.
    """

    def __init__(self, capacity=1 << 30):
        self.capacity = capacity
        self._lock = Lock()
        self._entries = OrderedDict()
        self._latest = {}
        self._pending = {}
        self.bytes = 0

    def get(self, key, loader):
        with self._lock:
            if key in self._entries:
                self._entries.move_to_end(key)
                return self._entries[key]
            future = self._pending.get(key)
            loading = future is None
            if loading:
                future = self._pending[key] = Future()
        if not loading:
            return future.result()
        try:
            block = loader()
        except BaseException as exc:
            with self._lock:
                if self._pending.get(key) is future:
                    del self._pending[key]
            future.set_exception(exc)
            raise
        with self._lock:
            if self._pending.get(key) is future:
                del self._pending[key]
                old = self._latest.get(key[:2])
                newer = old is not None and old[2:] > key[2:]
                # A replaced block no longer needs an idle plaintext copy.
                if old is not None and not newer:
                    self.bytes -= self._entries.pop(old).nbytes
                    del self._latest[key[:2]]
                if not key[0].retired and not newer and block.nbytes <= self.capacity:
                    while self.bytes + block.nbytes > self.capacity:
                        evicted, value = self._entries.popitem(last=False)
                        self.bytes -= value.nbytes
                        del self._latest[evicted[:2]]
                    self._entries[key] = block
                    self._latest[key[:2]] = key
                    self.bytes += block.nbytes
        future.set_result(block)
        return block

    def discard(self, owner):
        with self._lock:
            for key in tuple(self._entries):
                if key[0] is owner:
                    self.bytes -= self._entries.pop(key).nbytes
                    del self._latest[key[:2]]
            for key in tuple(self._pending):
                if key[0] is owner:
                    del self._pending[key]


BLOCK_CACHE = _BlockCache()


def _load_block(conn, block_id):
    rows = conn.execute(
        'SELECT a.atom_id, a.text_sha256, v.embedding '
        'FROM search_atoms a INDEXED BY search_atom_hash_lookup '
        'JOIN vec_chunks v ON v.rowid=a.atom_id '
        'WHERE a.atom_id>=? AND a.atom_id<? ORDER BY a.atom_id',
        (block_id * DENSE_BLOCK_ROWS, (block_id + 1) * DENSE_BLOCK_ROWS),
    ).fetchall()
    if not rows:
        return _Block(np.empty(0, dtype=np.int64), np.empty(0, dtype='S32'),
                      np.empty((0, 0), dtype=np.float32), np.empty(0, dtype=np.float32))
    width = len(rows[0][2]) if isinstance(rows[0][2], bytes) else 0
    if not width or width % 4 or any(not isinstance(row[2], bytes) or len(row[2]) != width for row in rows):
        from daecore.storage.profiles import SchemaMismatchError

        raise SchemaMismatchError('Index contains malformed vector bytes. Run `daecore refresh --all` to rebuild.')
    dimension = width // 4
    vectors = np.frombuffer(b''.join(row[2] for row in rows), dtype='<f4').reshape(len(rows), dimension)
    with np.errstate(invalid='ignore', over='ignore'):
        norms = np.linalg.norm(vectors, axis=1)
    block = _Block(np.array([row[0] for row in rows], dtype=np.int64),
                   np.array([bytes.fromhex(row[1]) for row in rows], dtype='S32'), vectors, norms)
    for value in (block.ids, block.hashes, block.vectors, block.norms):
        value.flags.writeable = False
    return block


def _top(scores, hashes, limit):
    """Finite top-k with exact-text ties, including ties at the cutoff."""
    positions = np.flatnonzero(np.isfinite(scores))
    if len(positions) > limit:
        cutoff = np.partition(scores[positions], len(positions) - limit)[len(positions) - limit]
        better = positions[scores[positions] > cutoff]
        tied = positions[scores[positions] == cutoff]
        tied = tied[np.argsort(hashes[tied])[:limit - len(better)]]
        positions = np.concatenate((better, tied))
    return positions[np.lexsort((hashes[positions], -scores[positions]))]


def retrieve(conn, owner, query_embeddings, limit, selection):
    """Score only eligible unique texts, retaining at most k candidates per form.

    The caller holds the index and canonical eligibility snapshots. Membership
    streams from SQL once, in atom order; neither vectors nor eligible IDs are
    materialized for the whole corpus. Cache keys bind the reader owner, block
    mutation and full-vector replacement, never a timeout or an index mtime.
    An owner of ``None`` performs an uncached verification read.
    """
    results = [[] for _ in query_embeddings]
    forms = [(i, np.asarray(value, dtype=np.float32)) for i, value in enumerate(query_embeddings)
             if value is not None]
    if not forms or limit <= 0:
        return results
    queries = np.stack([value for _, value in forms])
    if queries.ndim != 2:
        raise ValueError('query embeddings must be one-dimensional vectors')
    with np.errstate(invalid='ignore', divide='ignore', over='ignore'):
        query_norms = np.linalg.norm(queries, axis=1)
    valid = np.isfinite(query_norms) & (query_norms > 0)
    forms = [form for form, accepted in zip(forms, valid, strict=True) if accepted]
    if not forms:
        return results
    queries, query_norms = queries[valid], query_norms[valid]
    revisions = dict(conn.execute(
        "SELECT scope, revision FROM search_scope_revisions WHERE scope='vectors' OR scope GLOB 'dense-block:*'",
    ))
    epoch = int(revisions.get('vectors', 0))
    cursor = conn.execute(
        'SELECT DISTINCT c.atom_id FROM search_occurrences c '
        f'WHERE ({selection.sql}) ORDER BY c.atom_id', selection.parameters,
    )
    heads = [[] for _ in forms]
    try:
        for block_id, members in groupby(cursor, lambda row: int(row[0]) // DENSE_BLOCK_ROWS):
            eligible = np.fromiter((row[0] for row in members), dtype=np.int64)
            key = (owner, block_id, epoch, int(revisions.get('dense-block:' + str(block_id), 0)))
            block = (_load_block(conn, block_id) if owner is None else
                     BLOCK_CACHE.get(key, lambda block_id=block_id: _load_block(conn, block_id)))
            if not len(block.ids):
                continue
            if block.vectors.shape[1] != queries.shape[1]:
                raise ValueError('query and index vector dimensions differ')
            positions = np.flatnonzero(np.isin(block.ids, eligible) & np.isfinite(block.norms) & (block.norms > 0))
            if not len(positions):
                continue
            # einsum avoids changing process-wide BLAS thread settings while
            # ORT and concurrent queries share the host. All forms use this
            # single bounded vector read and FP32 accumulation.
            with np.errstate(invalid='ignore', divide='ignore', over='ignore'):
                scores = np.einsum('ij,kj->ik', block.vectors[positions], queries, optimize=False)
                scores /= block.norms[positions, None] * query_norms[None, :]
            hashes = block.hashes[positions]
            for form, head in enumerate(heads):
                selected = _top(scores[:, form], hashes, limit)
                head.extend((float(scores[p, form]), bytes(hashes[p]), int(block.ids[positions[p]])) for p in selected)
                head.sort(key=lambda row: (-row[0], row[1]))
                del head[limit:]
    finally:
        cursor.close()
    for (index, _), head in zip(forms, heads, strict=True):
        results[index] = [(atom_id, max(-1., min(1., score))) for score, _, atom_id in head]
    return results
