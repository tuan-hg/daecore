"""Dense discovery: a sign-code scan per search scope, then a bounded rescore.

Every eligible partition is scanned as packed 1-bit codes held in a bounded
process cache (one byte per eight dimensions per occurrence, plus identity).
Only the coarse head is decoded into float32 rows, so accurate-vector reads
stay proportional to the head rather than the corpus. The native kernel scores
every block once for all query forms in a single pass; ties and clamping
follow the exact cosine contract.
"""
from __future__ import annotations

import json
import os
from collections import OrderedDict
from concurrent.futures import Future
from dataclasses import dataclass
from functools import cache
from threading import Lock

import numpy as np

from daecore import envconf
from daecore.request_deadline import wait_future
from daecore.retrieval.resource_budget import (
    ACTIVITY_CACHE_BYTES,
    DENSE_CACHE_BYTES,
    FIRST_STAGE_CACHE_BYTES,
    INDEX_PAGE_CACHE_KIB,
    RERANK_CACHE_BYTES,
    SEARCH_CACHE_LIMIT_BYTES,
    SearchBudget,
    derive_search_budget,
)
from daecore.retrieval.selection import (
    CORPUS_SCOPES,
    MEMORY_ROWS_SQL,
    MEMORY_SCOPE,
    ChunkSelection,
    scope_matches,
)
from daecore.storage import native
from daecore.storage.database import (
    PAYLOAD_PAGE_CACHE_KIB,
    READ_PAGE_CACHE_KIB,
    READ_POOL_CAPACITY,
    ReadPoolRetired,
)
from daecore.storage.index.search_atoms import DENSE_BLOCK_ROWS, search_revision
from daecore.storage.index.vector_encoding import (
    code_bytes,
    decode_rows,
    encoded_vector_size,
    sign_codes,
    unpack_embeddings,
)

# The minimum-host envelope is 1.5 GiB and grows with available host memory.
# Codes for ten million 768-dimensional occurrences need about 0.97 GiB
# including identities; ranking remains independent of the cache ceiling.
STRATEGY_ID = 'sign-code-coarse-rescore'

# Coarse head per query form, chosen from the scanned population. Measured on
# the frozen Gemma panel with real-manifold distractors: the head grows
# sublinearly while accurate reads stay bounded. Candidate quality has been
# measured through 6,400 on the full panel and through 16,384 on a separate
# 96-query crowded sample. Neither is a claim of lossless nearest neighbors.
_HEAD_LADDER = ((250_000, 3200), (2_500_000, 6400), (25_000_000, 12800))
HEAD_MAX = 16384
_LOAD_FAILED = object()


def ranking_policy() -> dict:
    """Candidate semantics that a relevance calibration must qualify together."""
    return {
        'strategy': STRATEGY_ID, 'code': 'positive-sign-bits',
        'head_ladder': _HEAD_LADDER, 'maximum_head': HEAD_MAX,
        'eligibility': 'before-coarse-limit', 'deduplication': 'exact-text-before-coarse-limit',
        'cutoff_ties': 'text-sha256', 'rescore': 'sign-preserved-int8-float32-cosine',
    }


def coarse_head(population: int) -> int:
    """Rows rescored per query form for a scanned population of this size."""
    for bound, head in _HEAD_LADDER:
        if population < bound:
            return head
    return HEAD_MAX


# The sweep is the only multi-threaded compute in the process; it shares the
# host with ONNX sessions and concurrent requests, so it takes half the
# physical cores unless the operator sets a count.
def sweep_threads() -> int:
    """Worker threads for the native sign-code sweep."""
    return _sweep_threads(int(envconf.get('DAECORE_SEARCH_THREADS')))


@cache
def _sweep_threads(configured: int) -> int:
    # The host topology cannot change within the process; probe it once.
    if configured > 0:
        return min(configured, native.SWEEP_THREADS_MAX)
    try:
        import psutil

        physical = psutil.cpu_count(logical=False)
    except Exception:  # noqa: BLE001 - a failed optional host probe uses a conservative estimate
        physical = None
    if not physical:
        # Logical CPUs cannot reveal SMT topology; assume two per core.
        physical = max(1, (os.cpu_count() or 2) // 2)
    return max(1, min(physical // 2, native.SWEEP_THREADS_MAX))


# Every cache key is (owner, kind, identity..., epoch, revision). The kind tag
# names what the entry costs to restore, cheapest first: a single head row,
# an eligibility mask, the keyword reader, a resident row block (a whole
# block of vector reads) and last the sign codes every query scans.
SHRINK_ORDER = {'row': 0, 'mask': 1, 'lexical-reader': 2, 'rows': 3, 'codes': 4}


class ByteCache:
    """Process-wide byte bound with one loader per key and no cached failures.

    Owners retire their entries on close; a late load cannot republish them.
    Counters are content-free and read by health.
    """

    def __init__(self, capacity):
        self.capacity = capacity
        self.configured = capacity
        self._lock = Lock()
        self._entries = OrderedDict()
        self._latest = {}
        self._pending = {}
        self._kind_revisions = {}
        self.bytes = 0
        self.hits = self.misses = self.coalesced = self.evictions = 0
        self.pressure_events = 0
        # The envelope this cache serves under and the pressure sampler's
        # state live on the cache: activating an envelope starts the sampler
        # over, and replacing the cache isolates both.
        self.budget = None
        self.pressure_checked_at = 0.0
        self.pressure_low_at = 0.0
        self.pressure_low_samples = 0
        self.pressure_high_samples = 0

    def _evict_locked(self, key):
        self.bytes -= self._entries.pop(key)[1]
        del self._latest[key[:-2]]

    def _store_locked(self, key, value, size):
        # A key is (owner, kind, identity..., epoch, revision). A replaced revision
        # retires its predecessor at once; a late older load never displaces
        # the newer entry or repopulates a retired owner.
        identity, version = key[:-2], key[-2:]
        current = self._latest.get(identity)
        if key[0].retired or size > self.capacity or key in self._entries:
            return
        if current is not None:
            if current[-2:] > version:
                return
            self._evict_locked(current)
        while self.bytes + size > self.capacity:
            self._evict_locked(next(iter(self._entries)))
            self.evictions += 1
        self._entries[key] = (value, size)
        self._latest[identity] = key
        self.bytes += size

    def get(self, key, loader, size_of):
        """One value per key; concurrent readers share the first load."""
        with self._lock:
            if key in self._entries:
                self._entries.move_to_end(key)
                self.hits += 1
                return self._entries[key][0]
            future = self._pending.get(key)
            kind_revision = self._kind_revisions.get(key[1], 0)
            loading = future is None
            if loading:
                self.misses += 1
                future = self._pending[key] = Future()
            else:
                self.coalesced += 1
        if not loading:
            shared = wait_future(future)
            if key[0].retired:
                raise ReadPoolRetired('the shared search reader retired during its load')
            if shared is not _LOAD_FAILED:
                return shared
            # The failed loader belongs to another connection/snapshot. Try
            # this request's reader once; never inherit its peer's DB error.
            value = loader()
            size = size_of(value)
            with self._lock:
                if self._kind_revisions.get(key[1], 0) == kind_revision:
                    self._store_locked(key, value, size)
            return value
        try:
            value = loader()
            size = size_of(value)
            with self._lock:
                if self._pending.get(key) is future:
                    del self._pending[key]
                    self._store_locked(key, value, size)
        except BaseException:
            with self._lock:
                if self._pending.get(key) is future:
                    del self._pending[key]
            future.set_result(_LOAD_FAILED)
            raise
        future.set_result(value)
        return value

    def lookup(self, keys):
        """Batch read without loading; misses are the caller's to load and store."""
        found = {}
        with self._lock:
            for key in keys:
                entry = self._entries.get(key)
                if entry is None:
                    self.misses += 1
                    continue
                self._entries.move_to_end(key)
                self.hits += 1
                found[key] = entry[0]
        return found

    def store(self, items):
        with self._lock:
            for key, value, size in items:
                self._store_locked(key, value, size)

    def discard(self, owner):
        with self._lock:
            for key in tuple(self._entries):
                if key[0] is owner:
                    self._evict_locked(key)
            for key in tuple(self._pending):
                if key[0] is owner:
                    del self._pending[key]

    def _invalidate_pending_locked(self, kind):
        self._kind_revisions[kind] = self._kind_revisions.get(kind, 0) + 1
        for key in [key for key in self._pending if key[1] == kind]:
            del self._pending[key]

    def drop_kind(self, kind):
        """Evict one kind and prevent its in-flight loads from republishing."""
        with self._lock:
            self._invalidate_pending_locked(kind)
            for key in [key for key in self._entries if key[1] == kind]:
                self._evict_locked(key)
                self.evictions += 1

    def snapshot(self):
        with self._lock:
            return {'hits': self.hits, 'misses': self.misses, 'coalesced': self.coalesced,
                    'evictions': self.evictions, 'bytes': self.bytes, 'entries': len(self._entries),
                    'capacity_bytes': self.capacity, 'configured_bytes': self.configured,
                    'pressure_events': self.pressure_events}

    def resize(self, capacity):
        """Lower or raise the ceiling; a lower one evicts now, cheapest reloads first."""
        with self._lock:
            if capacity < self.capacity:
                self._invalidate_pending_locked('rows')
            self.capacity = int(capacity)
            if self.bytes <= self.capacity:
                return
            # One pass buckets every entry by its kind tag; an unknown tag is
            # a programming error, never a silent misplacement.
            victims = [[] for _ in SHRINK_ORDER]
            for key in self._entries:
                victims[SHRINK_ORDER[key[1]]].append(key)
            for keys in victims:
                for key in keys:
                    if self.bytes <= self.capacity:
                        return
                    self._evict_locked(key)
                    self.evictions += 1


# Codes, encoded rows and eligibility share one LRU. Small indexes can retain
# accurate rows using space that their codes do not need; large indexes keep
# the same total ceiling. Every key carries its kind tag, so identities of
# different kinds never collide.
DENSE_CACHE = ByteCache(DENSE_CACHE_BYTES)

_capacity_lock = Lock()


def configure_capacity(dense_bytes: int, *, budget=None) -> None:
    """Bind the dense cache to a derived envelope for this process.

    The pressure sampler starts over: readings taken under the envelope
    this one replaces say nothing about it. A keyword reader built before
    activation sized its page cache from the floor; it reloads once, at
    the envelope's share.
    """
    with _capacity_lock:
        DENSE_CACHE.configured = int(dense_bytes)
        DENSE_CACHE.budget = budget
        DENSE_CACHE.pressure_checked_at = DENSE_CACHE.pressure_low_at = 0.0
        DENSE_CACHE.pressure_low_samples = DENSE_CACHE.pressure_high_samples = 0
        initial = dense_bytes if budget is None else budget.initial_dense_bytes
        DENSE_CACHE.resize(int(initial))
        DENSE_CACHE.drop_kind('lexical-reader')


def activate_search_budget(budget: SearchBudget | None = None) -> SearchBudget:
    """Bind this process to one envelope: derive it unless given, size the dense cache, remember it for health.

    The dense cache carries the active budget; a process that never activates
    one runs at the floor, which is what its caches are sized to by construction.
    """
    budget = derive_search_budget() if budget is None else budget
    configure_capacity(budget.dense_bytes, budget=budget)
    return budget


def search_cache_budget() -> dict:
    """Configured ceilings, not a claim that every cache is resident or full.

    Reports the active envelope, or the floor when none was activated, with
    the dense cache's live ceiling as its component and the planned share
    beside it: a pressure shrink lowers the live ceiling below the plan until
    memory recovers. Each index reader may also attach the canonical database,
    in addition to the canonical reader that verifies its snapshot. Account
    for both caches. At least a quarter of the envelope remains outside
    configured caches.
    """
    limit, planned, source, total, available = SEARCH_CACHE_LIMIT_BYTES, DENSE_CACHE_BYTES, 'floor', None, None
    live, budget = DENSE_CACHE.capacity, DENSE_CACHE.budget
    if budget is not None:
        limit, planned = budget.limit_bytes, budget.dense_bytes
        source, total, available = budget.source, budget.ram_total_bytes, budget.ram_available_bytes
    # Every other cache keeps its configured ceiling whatever the envelope.
    components = {
        'dense': live,
        'first_stage': FIRST_STAGE_CACHE_BYTES,
        'rerank': RERANK_CACHE_BYTES,
        'activity': ACTIVITY_CACHE_BYTES,
        'index_readers': READ_POOL_CAPACITY * INDEX_PAGE_CACHE_KIB * 1024,
        'index_metadata_reader': READ_PAGE_CACHE_KIB * 1024,
        'shared_payload_readers': (READ_POOL_CAPACITY + 1) * PAYLOAD_PAGE_CACHE_KIB * 1024,
        'canonical_readers': READ_POOL_CAPACITY * READ_PAGE_CACHE_KIB * 1024,
        'canonical_attachments': READ_POOL_CAPACITY * READ_PAGE_CACHE_KIB * 1024,
    }
    configured = sum(components.values())
    return {'limit_bytes': limit, 'configured_bytes': configured,
            'headroom_bytes': limit - configured, 'components': components, 'dense_planned_bytes': planned,
            'source': source, 'ram_total_bytes': total, 'ram_available_bytes': available}


# Memory pressure: sampled at most once a second on the query path of a
# process serving an activated envelope. Three consecutive readings below the
# host reserve shrink the ceiling by a quarter, never below the floor. A
# reading with room for the next step restores that step after thirty such
# readings in a row, or after five quiet minutes since the last low reading,
# so a sparsely queried process recovers too; never above the configured
# ceiling. Entries reload later; results never change.
PRESSURE_SAMPLES = 3
PRESSURE_STEP = 0.25
PRESSURE_FLOOR_BYTES = 256 << 20
RECOVERY_SAMPLES = 30
RECOVERY_SECONDS = 300.0
_PRESSURE_INTERVAL_SECONDS = 1.0


def observe_memory_pressure(*, now=None, available_bytes=None, reserve_bytes=None) -> bool:
    """Sample available memory; shrink after sustained pressure, regrow after sustained room.

    Returns whether this call changed the ceiling. Explicit arguments let tests
    pin the clock and the reading; production reads both from the host, and a
    failed reading leaves the sampling slot open instead of consuming it.
    """
    import time

    cache = DENSE_CACHE
    now = time.monotonic() if now is None else now
    with _capacity_lock:
        if cache.budget is None or now - cache.pressure_checked_at < _PRESSURE_INTERVAL_SECONDS:
            return False
    if available_bytes is None:
        try:
            import psutil

            available_bytes = int(psutil.virtual_memory().available)
        except Exception:  # noqa: BLE001 - a failed reading leaves the slot open; a query never fails on it
            return False
    if reserve_bytes is None:
        from daecore.retrieval.resource_budget import ram_reserve_bytes

        reserve_bytes = ram_reserve_bytes()
    with _capacity_lock:
        # A concurrent sampler that obtained its own reading in the same slot
        # yields; the slot is consumed only by a reading actually obtained.
        if now - cache.pressure_checked_at < _PRESSURE_INTERVAL_SECONDS:
            return False
        cache.pressure_checked_at = now
        if available_bytes < reserve_bytes:
            cache.pressure_high_samples = 0
            cache.pressure_low_samples += 1
            cache.pressure_low_at = now
            if cache.pressure_low_samples < PRESSURE_SAMPLES:
                return False
            cache.pressure_low_samples = 0
            target = max(PRESSURE_FLOOR_BYTES, int(cache.capacity * (1 - PRESSURE_STEP)))
            if target >= cache.capacity:
                return False
            cache.pressure_events += 1
        else:
            cache.pressure_low_samples = 0
            growth = min(cache.configured, int(cache.capacity / (1 - PRESSURE_STEP))) - cache.capacity
            if growth <= 0 or available_bytes - reserve_bytes < growth:
                cache.pressure_high_samples = 0
                return False
            cache.pressure_high_samples += 1
            if cache.pressure_high_samples < RECOVERY_SAMPLES and now - cache.pressure_low_at < RECOVERY_SECONDS:
                return False
            cache.pressure_high_samples = 0
            target = cache.capacity + growth
        # Resized under the lock, so a concurrent activation cannot be undone
        # by a ceiling derived from the envelope it replaced.
        cache.resize(target)
        # The keyword reader sized its page cache from the ceiling it was
        # built under, so a shrink the cheaper entries satisfied would leave
        # it holding the old share; after either change it reloads once, at
        # the live share.
        cache.drop_kind('lexical-reader')
    return True


def capacity_snapshot(owner=None) -> dict:
    """The latest scanned working set against the live budget; blocked is observed, not inferred."""
    with _capacity_lock:
        observed = None if getattr(owner, 'retired', False) else getattr(owner, 'capacity', None)
        return {'blocked': None, 'working_set_bytes': None, 'peak_working_set_bytes': None, 'budget_misses': None,
                **(observed if isinstance(observed, dict) else {}), 'capacity_bytes': DENSE_CACHE.capacity}


def observe_working_set(owner, touched_bytes: int, codes_epoch: int) -> None:
    """Record one query's scanned working set.

    ``blocked`` follows the latest scan: one oversized scan (every partition
    for one request) must not report every later query as reloading. The peak
    and the miss count within the code epoch keep that history; a full
    replacement resets them.
    """
    with _capacity_lock:
        if owner.retired or owner.capacity.get('codes_epoch', -1) > codes_epoch:
            return
        _capacity = owner.capacity
        if _capacity.get('codes_epoch') != codes_epoch:
            _capacity.update(codes_epoch=codes_epoch, working_set_bytes=0, peak_working_set_bytes=0,
                             budget_misses=0, blocked=False)
        blocked = touched_bytes > DENSE_CACHE.capacity
        _capacity['working_set_bytes'] = touched_bytes
        _capacity['peak_working_set_bytes'] = max(_capacity['peak_working_set_bytes'], touched_bytes)
        _capacity['budget_misses'] += int(blocked)
        _capacity['blocked'] = blocked


@dataclass(frozen=True)
class _CodeBlock:
    start: int
    offsets: np.ndarray
    codes: np.ndarray
    prefixes: np.ndarray

    @property
    def ids(self):
        # Local offsets fit uint16 even when SQLite identities approach int64.
        return self.offsets.astype(np.int64) + self.start

    @property
    def nbytes(self):
        return self.offsets.nbytes + self.codes.nbytes + self.prefixes.nbytes + 256


def _load_code_block(conn, scope, block, width):
    start = block * native.BLOCK_ROWS
    # The hash prefix comes from the stored digest bytes so the covering index
    # serves it; the hex column is virtual and would force a row read.
    rows = conn.execute(
        'SELECT c.atom_id, c.code, substr(a.text_sha256_bytes,1,2) FROM search_scope_codes c '
        'LEFT JOIN search_atoms a INDEXED BY search_atom_hash_lookup ON a.atom_id=c.atom_id '
        'WHERE c.scope=? AND c.atom_id>=? AND c.atom_id<=? ORDER BY c.atom_id',
        (scope, start, start + native.BLOCK_ROWS - 1),
    ).fetchall()
    if not rows:
        return _CodeBlock(start, np.empty(0, dtype=np.uint16),
                          np.empty((0, width // 8), dtype='<u8'), np.empty(0, dtype=np.uint16))
    widths = {len(row[1]) for row in rows if isinstance(row[1], bytes)}
    if len(widths) != 1 or any(not isinstance(row[1], bytes) for row in rows):
        from daecore.storage.index.errors import SchemaMismatchError

        raise SchemaMismatchError('Index contains malformed sign codes. Run `daecore refresh --all` to rebuild.')
    if widths != {width}:
        # A consistent stored width that differs from the query's is a geometry
        # mismatch between query and index, not damage to the index.
        raise ValueError('query and index vector dimensions differ')
    if any(not isinstance(row[2], bytes) or len(row[2]) != 2 for row in rows):
        from daecore.storage.index.errors import SchemaMismatchError

        raise SchemaMismatchError('Index contains sign codes without valid text identities. Run `daecore refresh --all` to rebuild.')
    prefixes = np.array([int.from_bytes(row[2], 'big') for row in rows], dtype=np.uint16)
    offsets = np.array([int(row[0]) - start for row in rows], dtype=np.uint16)
    codes = np.frombuffer(b''.join(row[1] for row in rows), dtype='<u8').reshape(len(rows), width // 8)
    for value in (offsets, codes, prefixes):
        value.flags.writeable = False
    return _CodeBlock(start, offsets, codes, prefixes)


@dataclass(frozen=True)
class _RowBlock:
    """One dense block of encoded vectors kept resident for corpora that fit.

    Only the rows the block holds are stored, packed; ``slots`` maps every
    offset in the block to its packed row, or -1 where the block has none.
    Rows are decoded on demand with the same arithmetic as the per-row path,
    so a resident block and a freshly read row score identically.
    """

    start: int
    slots: np.ndarray
    values: np.ndarray
    peaks: np.ndarray
    hashes: np.ndarray

    @property
    def nbytes(self):
        return self.slots.nbytes + self.values.nbytes + self.peaks.nbytes + self.hashes.nbytes + 256


def row_block_bytes(dimension: int) -> int:
    """Resident bytes per row: one signed byte per dimension, the peak, the hash and its slot."""
    return dimension + 4 + 32 + 4


# Residency keeps every accurate row in the shared cache when codes, rows and
# masks together leave this fraction of the envelope free for the keyword
# reader and cold reloads. Preload checks the live ceiling and stops on a
# shrink. Queries may use surviving blocks but reload only missing head rows.
RESIDENCY_FRACTION = 0.85


def _code_row_bytes(dimension: int) -> int:
    return code_bytes(dimension) + 6


def row_blocks(conn) -> int:
    """Dense blocks spanned by the stored vectors, gaps included."""
    last = conn.execute('SELECT max(rowid) FROM vec_chunks').fetchone()[0]
    return 0 if last is None else int(last) // DENSE_BLOCK_ROWS + 1


def resident_codes_bytes(codes: int, code_blocks: int, dimension: int) -> int:
    """Resident bytes of that many scope codes held in that many code blocks."""
    return codes * _code_row_bytes(dimension) + code_blocks * 256


def codes_resident(codes: int, code_blocks: int, dimension: int, capacity: int | None = None) -> bool:
    """Whether that many scope codes, in that many blocks, fit the envelope with room to spare."""
    capacity = DENSE_CACHE.configured if capacity is None else capacity
    return code_blocks > 0 and resident_codes_bytes(codes, code_blocks, dimension) <= capacity * RESIDENCY_FRACTION


def rows_resident(blocks: int, dimension: int, codes_bytes: int, capacity: int | None = None) -> bool:
    """Whether the accurate rows of that many dense blocks may stay resident beside those code bytes.

    A text shared by several scopes holds one code per scope, so the codes
    are charged at their measured size, never as one per atom.
    """
    capacity = DENSE_CACHE.configured if capacity is None else capacity
    needed = codes_bytes + blocks * (DENSE_BLOCK_ROWS * row_block_bytes(dimension) + 256)
    return blocks > 0 and needed <= capacity * RESIDENCY_FRACTION


def _vector_rows(conn, rows, dimension):
    """The stored vectors behind ``(atom, reference, digest)`` rows, in order.

    Vectors of one wrong width are a dimension mismatch between query and
    index; a missing payload, mixed widths or a digest that is not 32 bytes
    is index damage.
    """
    from daecore.storage.index.payloads import payloads

    values = payloads(conn).read(row[1] for row in rows)
    widths = {len(payload) for payload in values if isinstance(payload, bytes)}
    if len(values) != len(rows) or len(widths) > 1 or any(not isinstance(payload, bytes) for payload in values):
        from daecore.storage.index.errors import SchemaMismatchError

        raise SchemaMismatchError('Index contains malformed vector bytes. Run `daecore refresh --all` to rebuild.')
    if widths and widths != {encoded_vector_size(dimension)}:
        raise ValueError('query and index vector dimensions differ')
    if any(not isinstance(row[2], bytes) or len(row[2]) != 32 for row in rows):
        from daecore.storage.index.errors import SchemaMismatchError

        raise SchemaMismatchError('Index contains vectors without valid text identities. Run `daecore refresh --all` to rebuild.')
    return values


def _load_row_block(conn, block, dimension):
    """Every encoded vector of one dense block, with hashes, ready for gathering."""
    start = block * DENSE_BLOCK_ROWS
    rows = conn.execute(
        'SELECT v.rowid, v.embedding_ref, a.text_sha256_bytes FROM vec_chunks v '
        'JOIN search_atoms a INDEXED BY search_atom_hash_lookup ON a.atom_id=v.rowid '
        'WHERE v.rowid>=? AND v.rowid<=? ORDER BY v.rowid', (start, start + DENSE_BLOCK_ROWS - 1),
    ).fetchall()
    values = _vector_rows(conn, rows, dimension)
    decoded = np.frombuffer(b''.join(values), dtype=np.dtype([('peak', '<f4'), ('values', 'i1', (dimension,))]))
    slots = np.full(DENSE_BLOCK_ROWS, -1, dtype=np.int32)
    slots[[int(row[0]) - start for row in rows]] = np.arange(len(rows), dtype=np.int32)
    matrix = np.ascontiguousarray(decoded['values'])
    peaks = np.ascontiguousarray(decoded['peak'])
    hashes = np.array([row[2] for row in rows], dtype='S32')
    for value in (slots, matrix, peaks, hashes):
        value.flags.writeable = False
    return _RowBlock(start, slots, matrix, peaks, hashes)


def _load_rows(conn, atom_ids, dimension):
    """Encoded vectors with their exact-text identity, read once per atom."""
    rows = conn.execute(
        'SELECT v.rowid, v.embedding_ref, a.text_sha256_bytes FROM vec_chunks v '
        'JOIN search_atoms a INDEXED BY search_atom_hash_lookup ON a.atom_id=v.rowid '
        'WHERE v.rowid IN (SELECT value FROM json_each(?))', (json.dumps([int(atom) for atom in atom_ids]),),
    ).fetchall()
    values = _vector_rows(conn, rows, dimension)
    return {int(row[0]): (payload, bytes(row[2])) for row, payload in zip(rows, values, strict=True)}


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


def _joined(parts):
    """One array from per-scope parts; a single part is used as it is, never copied."""
    return parts[0] if len(parts) == 1 else np.concatenate(parts)


def _nearest(conn, distances, ids, limit, *, prefixes, hashes):
    """Smallest Hamming distances, with exact-text ties at the cutoff.

    Thousands of rows can share the cutoff distance in a large partition and
    the codes cannot tell them apart. Text hashes keep the choice independent
    of insertion order and duplicate occurrences, including after a rebuild.
    A cached two-byte hash prefix resolves almost every tie. Full hashes are
    read only when an equal prefix straddles the cutoff; hash collisions never
    change the choice. Offsets plus prefixes cost the same as 32-bit identities.
    """
    if len(distances) <= limit:
        return np.arange(len(distances))
    cutoff = np.partition(distances, limit - 1)[limit - 1]
    better = np.flatnonzero(distances < cutoff)
    tied = np.flatnonzero(distances == cutoff)
    remaining = limit - len(better)
    values = prefixes[tied]
    prefix_cutoff = np.partition(values, remaining - 1)[remaining - 1]
    earlier = tied[values < prefix_cutoff]
    peers = tied[values == prefix_cutoff]
    needed = remaining - len(earlier)
    if len(peers) == needed:
        return np.concatenate((better, earlier, peers))
    missing = [int(atom) for atom in ids[peers] if int(atom) not in hashes]
    if missing:
        hashes.update(conn.execute(
            'SELECT atom_id, text_sha256_bytes FROM search_atoms INDEXED BY search_atom_hash_lookup '
            'WHERE atom_id IN (SELECT value FROM json_each(?))',
            (json.dumps(missing),),
        ).fetchall())
    if any(int(atom) not in hashes for atom in ids[peers]):
        from daecore.storage.index.errors import SchemaMismatchError

        raise SchemaMismatchError('Index contains orphan sign codes. Run `daecore refresh --all` to rebuild.')
    # Digest bytes order exactly as their lowercase hex does.
    order = np.argsort(np.array([hashes[int(atom)] for atom in ids[peers]], dtype='S32'))
    return np.concatenate((better, earlier, peers[order[:needed]]))


def _directory(conn):
    """Read every partition revision in one statement: epochs and scope -> {block: revision}."""
    epochs = {'vectors': 0, 'codes': 0}
    blocks = {}
    for scope, revision in conn.execute(
        "SELECT scope, revision FROM search_scope_revisions WHERE scope IN ('vectors', 'codes') OR scope GLOB 'codes:*'",
    ):
        if scope in epochs:
            epochs[scope] = int(revision)
            continue
        try:
            name, block = scope[len('codes:'):].rsplit(':', 1)
            if (name != 'memory' and not name.startswith('corpus:')) or not block.isdecimal():
                raise ValueError('invalid scope or block')
            blocks.setdefault(name, {})[int(block)] = int(revision)
        except (TypeError, ValueError) as exc:
            from daecore.storage.index.errors import SchemaMismatchError

            raise SchemaMismatchError('Index sign-code directory is malformed. Run `daecore refresh --all` to rebuild.') from exc
    return epochs, blocks


def eligibility_mask(conn, selection, block):
    start = block * native.BLOCK_ROWS
    mask = np.zeros(native.BLOCK_ROWS, dtype=bool)
    # OR 0 keeps the read on the block's own rows: without planner statistics SQLite would
    # otherwise seek the selection's workspace and read all of it for every block.
    for (atom,) in conn.execute(
        'SELECT DISTINCT c.atom_id FROM search_occurrences c '
        f'WHERE c.atom_id>=? AND c.atom_id<=? AND (({selection.sql}) OR 0)',
        (start, start + native.BLOCK_ROWS - 1, *selection.parameters),
    ):
        mask[int(atom) - start] = True
    mask.flags.writeable = False
    return mask


class Eligibility:
    """Which texts of each block one query may return, cached under the revisions that can change them.

    A selection that names its workspaces keeps file passages and memory apart. The memory store decides memory
    rows alone, so a saved memory leaves every file mask valid, and the few memories are read by their own index.
    """

    def __init__(self, conn, owner, selection, canonical_revision=None):
        self._conn, self._selection = conn, selection
        self._owner = owner if canonical_revision is not None else None
        self._split = selection.scopes is not None and CORPUS_SCOPES not in selection.scopes
        self._memory = np.empty(0, dtype=np.int64)
        if not self._split:
            self._files = selection
            self._revision = (selection.revision(conn, include_vectors=False), canonical_revision)
            return
        workspaces = [scope[len('corpus:'):] for scope in selection.scopes if scope != MEMORY_SCOPE]
        self._files = ChunkSelection('c.memory_id IS NULL') & selection if workspaces else None
        self._revision = ('files', search_revision(conn, workspace_ids=workspaces, include_memory=False,
                                                   include_vectors=False))
        if MEMORY_SCOPE in selection.scopes:
            revision = search_revision(conn, workspace_ids=(), include_vectors=False)
            self._memory = self._cached(('memory', revision, canonical_revision), self._memory_atoms)

    def _cached(self, key, load):
        if self._owner is None:
            return load()
        return DENSE_CACHE.get((self._owner, 'mask', self._selection, *key), load, lambda value: value.nbytes + 256)

    def _memory_atoms(self):
        """Every eligible memory's text, in order."""
        atoms = np.fromiter((row[0] for row in self._conn.execute(
            f'SELECT DISTINCT c.atom_id FROM {MEMORY_ROWS_SQL} c '
            f'WHERE (({self._selection.sql}) OR 0) ORDER BY c.atom_id',
            self._selection.parameters)), dtype=np.int64)
        atoms.flags.writeable = False
        return atoms

    def mask(self, block):
        """The block's eligible texts; the array may be shared, so a caller copies it before changing it."""
        if self._files is None:
            mask = np.zeros(native.BLOCK_ROWS, dtype=bool)
        else:
            mask = self._cached((block, *self._revision), lambda: eligibility_mask(self._conn, self._files, block))
        start = block * native.BLOCK_ROWS
        low, high = np.searchsorted(self._memory, (start, start + native.BLOCK_ROWS))
        if low < high:
            mask = mask.copy()
            mask[self._memory[low:high] - start] = True
        return mask


def retrieve(conn, owner, query_embeddings, limit, selection, *, stats=None, canonical_revision=None,
             observe_capacity=True):
    """Score only eligible unique texts, retaining at most k candidates per form.

    ``stats``, when given, receives the scanned population and the coarse head.

    The caller holds the index and canonical eligibility snapshots. Partitions
    stream from SQL in atom order; neither accurate vectors nor eligible IDs are
    materialized for the whole corpus. Cache keys bind the reader owner, block
    revisions and full replacements, never a timeout or an index mtime. An owner
    of ``None`` performs an uncached verification read.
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
    dimension = int(queries.shape[1])
    # Exact dimensions cannot be inferred from padded sign-code width. Read
    # the table contract, which also works for an empty or damaged generation.
    from daecore.storage.index.chunk_projection import vector_schema_matches

    if not vector_schema_matches(conn, dimension):
        raise ValueError('query and index vector dimensions differ')
    width = code_bytes(dimension)
    query_codes = sign_codes(queries, dimension).view('<u8').reshape(len(queries), width // 8)
    if owner is not None:
        observe_memory_pressure()
    epochs, directory = _directory(conn)
    scopes = sorted(name for name in directory if scope_matches(name, selection.scopes))
    # The running head is kept at the largest possible depth while blocks
    # stream; the population is known only after the last block.
    heads = [None] * len(forms)
    tie_hashes = {}
    population = examined = 0
    touched_bytes = 0
    mask_bytes = 0
    threads = sweep_threads()
    blocks = sorted({block for scope in scopes for block in directory[scope]})
    eligibility = Eligibility(conn, owner, selection, canonical_revision)
    for block in blocks:
        # One bounded eligibility mask serves every scope and query form.
        # The SQL predicate applies to the same occurrence, before any head
        # is limited. A bitmap also collapses cross-scope copies immediately.
        start = block * native.BLOCK_ROWS
        mask = eligibility.mask(block)
        mask_bytes += mask.nbytes + 256
        touched_bytes += mask.nbytes + 256
        eligible = mask.copy()
        if not eligible.any():
            continue
        block_ids = []
        block_codes = []
        block_prefixes = []
        for scope in scopes:
            if block not in directory[scope]:
                continue
            if owner is None:
                codes = _load_code_block(conn, scope, block, width)
            else:
                codes = DENSE_CACHE.get(
                    (owner, 'codes', scope, block, epochs['codes'], directory[scope][block]),
                    lambda scope=scope, block=block: _load_code_block(conn, scope, block, width),
                    lambda value: value.nbytes,
                )
            touched_bytes += codes.nbytes
            if not len(codes.offsets):
                continue
            examined += len(codes.offsets)
            accepted = eligible[codes.offsets]
            whole = bool(accepted.all())
            ids = codes.ids if whole else codes.ids[accepted]
            if not len(ids):
                continue
            eligible[ids - start] = False
            population += len(ids)
            block_ids.append(ids)
            # A block whose rows are all eligible, the usual case, is scored
            # in place; only a filtered block gathers a copy.
            block_codes.append(codes.codes if whole else codes.codes[accepted])
            block_prefixes.append(codes.prefixes if whole else codes.prefixes[accepted])
        if not block_ids:
            continue
        # Deduplication above bounds this union to one block. Prune once per
        # block, not once per workspace inside it: the same total ordering
        # produces the same head without repeating encrypted tie-hash reads.
        ids = _joined(block_ids)
        matrix = _joined(block_codes)
        prefixes = _joined(block_prefixes)
        block_distances = native.hamming_distances(matrix, query_codes, width, threads)
        for form in range(len(forms)):
            distances = block_distances[form]
            candidates = ids
            candidate_prefixes = prefixes
            if heads[form] is not None:
                distances = np.concatenate((heads[form][0], distances))
                candidates = np.concatenate((heads[form][1], candidates))
                candidate_prefixes = np.concatenate((heads[form][2], candidate_prefixes))
            keep = _nearest(conn, distances, candidates, HEAD_MAX,
                            prefixes=candidate_prefixes, hashes=tie_hashes)
            heads[form] = (distances[keep], candidates[keep], candidate_prefixes[keep])
        if len(tie_hashes) > len(forms) * HEAD_MAX:
            retained = {int(atom) for _, candidates, _ in heads for atom in candidates}
            tie_hashes = {atom: digest for atom, digest in tie_hashes.items() if atom in retained}
    head = coarse_head(population)
    if stats is not None:
        stats.update(population=examined, eligible_texts=population, head=min(population, head),
                     working_set_bytes=touched_bytes, mask_bytes=mask_bytes, codes_epoch=epochs['codes'])
    if population == 0:
        if owner is not None and observe_capacity:
            observe_working_set(owner, touched_bytes, epochs['codes'])
        return results
    atoms_by_form = [ids[_nearest(conn, distances, ids, head, prefixes=prefixes, hashes=tie_hashes)].tolist()
                     for distances, ids, prefixes in heads]
    wanted = sorted({atom for atoms in atoms_by_form for atom in atoms})
    # One materialization of the accurate rows serves every form. einsum keeps
    # the rescore off BLAS: it must not change process-wide thread settings
    # while ORT and concurrent queries share the host, and the head is small
    # enough that FP32 accumulation without BLAS is not the bottleneck.
    # Row blocks exist only once a preload has decided residency for this
    # owner; before that a block lookup could only miss. The block count is
    # read again per query (one B-tree descent, under two microseconds)
    # because a served generation grows in place, through delta updates
    # and memory projection, and the fit must not outlive that growth.
    resident = getattr(owner, 'rows_resident', False) and rows_resident(
        row_blocks(conn), dimension, getattr(owner, 'resident_codes_bytes', 0))
    matrix, hashes, row_bytes = _head_rows(conn, owner, wanted, dimension, epochs['vectors'], resident=resident)
    touched_bytes += row_bytes
    if stats is not None:
        stats['working_set_bytes'] = touched_bytes
    if owner is not None and observe_capacity:
        observe_working_set(owner, touched_bytes, epochs['codes'])
    position = {atom: index for index, atom in enumerate(wanted)}
    with np.errstate(invalid='ignore', divide='ignore', over='ignore'):
        norms = np.linalg.norm(matrix, axis=1)
        scores = np.einsum('ij,kj->ik', matrix, queries, optimize=False) / (norms[:, None] * query_norms[None, :])
    scores[~(np.isfinite(norms) & (norms > 0)), :] = np.nan
    for form, (index, _) in enumerate(forms):
        positions = np.array([position[atom] for atom in atoms_by_form[form]], dtype=np.int64)
        form_scores = scores[positions, form]
        selected = _top(form_scores, hashes[positions], limit)
        results[index] = [(wanted[positions[p]], max(-1., min(1., float(form_scores[p])))) for p in selected]
    return results


def _row_size(value):
    return len(value[0]) + len(value[1]) + 160


def _block_revisions(conn, blocks):
    revisions = dict(conn.execute(
        'SELECT scope, revision FROM search_scope_revisions WHERE scope IN (SELECT value FROM json_each(?))',
        (json.dumps(['dense-block:' + str(block) for block in blocks]),),
    ))
    return {block: int(revisions.get('dense-block:' + str(block), 0)) for block in blocks}


def _row_block_key(owner, block, vector_epoch, revision):
    return (owner, 'rows', block, vector_epoch, revision)


def _accurate_rows(conn, owner, atom_ids, dimension, vector_epoch, revisions):
    """Return {atom_id: (encoded vector, text hash)} through the bounded row cache."""
    keys = {atom: (owner, 'row', atom, vector_epoch, revisions[atom // DENSE_BLOCK_ROWS]) for atom in atom_ids}
    cached = DENSE_CACHE.lookup(keys.values())
    found = {atom: cached[key] for atom, key in keys.items() if key in cached}
    missing = [atom for atom in atom_ids if atom not in found]
    if missing:
        loaded = _load_rows(conn, missing, dimension)
        DENSE_CACHE.store((keys[atom], value, _row_size(value)) for atom, value in loaded.items())
        found.update(loaded)
    return found


def _head_rows(conn, owner, wanted, dimension, vector_epoch, *, resident):
    """Decoded head rows and hashes in ``wanted`` order, plus the bytes they touched.

    ``wanted`` is the sorted union of the forms' heads. Resident blocks serve
    the atoms they hold; every other atom takes the
    per-row cache path, so a query never loads a whole block on its own.
    Background preload fills the blocks when residency applies.
    """
    if not wanted:
        return np.empty((0, dimension), dtype='<f4'), np.empty(0, dtype='S32'), 0
    if owner is None:
        rows = _load_rows(conn, wanted, dimension)
        _require_complete(rows, wanted)
        return (unpack_embeddings([rows[atom][0] for atom in wanted], dimension),
                np.array([rows[atom][1] for atom in wanted], dtype='S32'),
                sum(_row_size(value) for value in rows.values()))
    revisions = _block_revisions(conn, sorted({atom // DENSE_BLOCK_ROWS for atom in wanted}))
    matrix = np.empty((len(wanted), dimension), dtype='<f4')
    hashes = np.empty(len(wanted), dtype='S32')
    touched = 0
    remaining_positions = np.arange(len(wanted))
    if resident:
        keys = {block: _row_block_key(owner, block, vector_epoch, revision) for block, revision in revisions.items()}
        found = DENSE_CACHE.lookup(keys.values())
        blocks = {block: found[key] for block, key in keys.items() if key in found}
        if blocks:
            atoms = np.asarray(wanted, dtype=np.int64)
            served = np.zeros(len(wanted), dtype=bool)
            for value in blocks.values():
                first, last = np.searchsorted(atoms, (value.start, value.start + DENSE_BLOCK_ROWS))
                slots = value.slots[atoms[first:last] - value.start]
                if (slots < 0).any():
                    from daecore.storage.index.errors import SchemaMismatchError

                    raise SchemaMismatchError('Index contains sign codes without matching vectors. Run `daecore refresh --all` to rebuild.')
                matrix[first:last] = decode_rows(value.values[slots], value.peaks[slots])
                hashes[first:last] = value.hashes[slots]
                served[first:last] = True
                touched += int(last - first) * row_block_bytes(dimension)
            remaining_positions = np.flatnonzero(~served)
    remaining = [wanted[int(position)] for position in remaining_positions]
    if remaining:
        rows = _accurate_rows(conn, owner, remaining, dimension, vector_epoch, revisions)
        _require_complete(rows, remaining)
        matrix[remaining_positions] = unpack_embeddings([rows[atom][0] for atom in remaining], dimension)
        hashes[remaining_positions] = np.array([rows[atom][1] for atom in remaining], dtype='S32')
        touched += sum(_row_size(value) for value in rows.values())
    return matrix, hashes, touched


def _require_complete(rows, wanted):
    if len(rows) != len(wanted):
        from daecore.storage.index.errors import SchemaMismatchError

        raise SchemaMismatchError('Index contains sign codes without matching vectors. Run `daecore refresh --all` to rebuild.')


# Blocks preloaded under one snapshot: short enough that the pass never holds
# a read transaction long, few enough pool turns that it does not crowd
# concurrent recalls.
PRELOAD_BATCH_BLOCKS = 16


def preload(snapshot, owner, dimension, *, should_stop=None, on_batch=None):
    """Fill the shared cache for one reader ahead of its first query.

    Loads every scope's code blocks when they fit the live envelope
    and, when the stored rows fit beside them, every accurate row block.
    Blocks load in short batches, each under its own snapshot from
    ``snapshot()``, so the pass never holds one read transaction for its
    whole duration and an entry always carries the revision it was read at.
    The pass ends between batches when ``should_stop`` says so or the owner
    retires or the ceiling shrinks; ``on_batch`` runs after each batch, for pacing. Returns
    content-free counts.
    """
    should_stop = should_stop or (lambda: False)
    report = {'code_blocks': 0, 'row_blocks': 0, 'codes_resident': False, 'rows_resident': False, 'stopped': False}
    width = code_bytes(dimension)
    initial_capacity = DENSE_CACHE.capacity

    def stopped():
        report['stopped'] = should_stop() or owner.retired or DENSE_CACHE.capacity < initial_capacity
        return report['stopped']

    with snapshot() as conn:
        _, directory = _directory(conn)
        pairs = sorted((block, scope) for scope in directory for block in directory[scope])
        coded = int(conn.execute('SELECT count(*) FROM search_scope_codes').fetchone()[0])
        resident_codes = resident_codes_bytes(coded, len(pairs), dimension)
        report['codes_resident'] = codes_resident(coded, len(pairs), dimension, initial_capacity)
        stored = row_blocks(conn)
        report['rows_resident'] = report['codes_resident'] and rows_resident(stored, dimension, resident_codes, initial_capacity)
        blocks = stored if report['rows_resident'] else 0
    # A pass told to stop before its first batch reports the stop and
    # leaves the owner on the per-row path.
    if stopped():
        return report
    owner.rows_resident = report['rows_resident']
    owner.resident_codes_bytes = resident_codes

    def batches(items):
        for start in range(0, len(items), PRELOAD_BATCH_BLOCKS):
            if stopped():
                return
            yield items[start:start + PRELOAD_BATCH_BLOCKS]
            if on_batch is not None:
                on_batch()

    def counted(loader, counter):
        # A block already present is found, not loaded; only loads count.
        def load():
            value = loader()
            report[counter] += 1
            return value
        return load

    for batch in batches(pairs if report['codes_resident'] else []):
        with snapshot() as conn:
            epochs, directory = _directory(conn)
            for block, scope in batch:
                if stopped():
                    return report
                revision = directory.get(scope, {}).get(block)
                if revision is not None:
                    DENSE_CACHE.get(
                        (owner, 'codes', scope, block, epochs['codes'], revision),
                        counted(lambda conn=conn, scope=scope, block=block: _load_code_block(conn, scope, block, width),
                                'code_blocks'),
                        lambda value: value.nbytes,
                    )
    for batch in batches(list(range(blocks))):
        with snapshot() as conn:
            epochs, _ = _directory(conn)
            revisions = _block_revisions(conn, batch)
            for block in batch:
                if stopped():
                    return report
                DENSE_CACHE.get(
                    _row_block_key(owner, block, epochs['vectors'], revisions[block]),
                    counted(lambda conn=conn, block=block: _load_row_block(conn, block, dimension), 'row_blocks'),
                    lambda value: value.nbytes,
                )
    return report
