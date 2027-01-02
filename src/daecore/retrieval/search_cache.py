"""The process-wide search cache: what a search keeps in memory, under one byte ceiling."""
from __future__ import annotations

from collections import OrderedDict
from concurrent.futures import Future
from dataclasses import dataclass, field
from threading import Lock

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
from daecore.storage.database import (
    PAYLOAD_PAGE_CACHE_KIB,
    READ_PAGE_CACHE_KIB,
    READ_POOL_CAPACITY,
    ReadPoolRetired,
)

_LOAD_FAILED = object()

# Every cache key is (owner, kind, identity..., epoch, revision). The kind tag
# names what the entry costs to restore, cheapest first: a single head row,
# an eligibility mask, the keyword reader, a resident row block (a whole
# block of vector reads) and last the sign codes every query scans.
SHRINK_ORDER = {'row': 0, 'mask': 1, 'lexical-reader': 2, 'rows': 3, 'codes': 4}


@dataclass(eq=False)
class CacheOwner:
    """One open index, which its cache entries belong to."""

    retired: bool = False
    # The vector blocks the preload holds. A search reads every other vector by
    # itself instead of looking for blocks that cannot be there.
    held_blocks: frozenset[int] = frozenset()
    # For each block of texts the revisions of its sign codes, and whether every text there had one then.
    coded_blocks: dict[int, tuple[tuple, bool]] = field(default_factory=dict)
    capacity: dict = field(default_factory=dict)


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
        # A replaced revision retires its predecessor at once; a late older
        # load never displaces the newer entry or repopulates a retired owner.
        if key in self._entries or self._refused(key, size):
            return
        identity, version = key[:-2], key[-2:]
        current = self._latest.get(identity)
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

    def _refused(self, key, size):
        return key[0].retired or size > self.capacity

    def get(self, key, loader, size_of):
        """One value per key; concurrent readers share the first load."""
        with self._lock:
            if key in self._entries:
                self._entries.move_to_end(key)
                self.hits += 1
                return self._entries[key][0]
            future = self._pending.get(key)
            kind_revision = self._kind_revisions.get(key[1], 0)
            if loading := future is None:
                self.misses += 1
                future = self._pending[key] = Future()
            else:
                self.coalesced += 1
        if loading:
            return self._load(key, future, loader, size_of)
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

    def _load(self, key, future, loader, size_of):
        """Load one key for everyone who waits for it."""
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
            for key in [key for key in self._entries if key[0] is owner]:
                self._evict_locked(key)
            for key in [key for key in self._pending if key[0] is owner]:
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
            # The sort is stable, so entries of one kind leave least recently used first. An unknown
            # tag is a programming error, never a silent misplacement.
            for key in sorted(self._entries, key=lambda key: SHRINK_ORDER[key[1]]):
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
    if available_bytes is None and (available_bytes := _available_memory()) is None:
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
        room = available_bytes - reserve_bytes
        target = _shrunk_capacity(cache, now) if room < 0 else _regrown_capacity(cache, now, room)
        if target is None:
            return False
        # Resized under the lock, so a concurrent activation cannot be undone
        # by a ceiling derived from the envelope it replaced.
        cache.resize(target)
        # The keyword reader sized its page cache from the ceiling it was
        # built under, so a shrink the cheaper entries satisfied would leave
        # it holding the old share; after either change it reloads once, at
        # the live share.
        cache.drop_kind('lexical-reader')
    return True


def _available_memory() -> int | None:
    try:
        import psutil

        return int(psutil.virtual_memory().available)
    except Exception:  # noqa: BLE001 - a failed reading leaves the slot open; a query never fails on it
        return None


def _shrunk_capacity(cache, now) -> int | None:
    """The next lower ceiling once enough low readings came in a row, else None."""
    cache.pressure_high_samples = 0
    cache.pressure_low_samples += 1
    cache.pressure_low_at = now
    if cache.pressure_low_samples < PRESSURE_SAMPLES:
        return None
    cache.pressure_low_samples = 0
    target = max(PRESSURE_FLOOR_BYTES, int(cache.capacity * (1 - PRESSURE_STEP)))
    if target >= cache.capacity:
        return None
    cache.pressure_events += 1
    return target


def _regrown_capacity(cache, now, room) -> int | None:
    """The next higher ceiling once it has had room for long enough, else None."""
    cache.pressure_low_samples = 0
    growth = min(cache.configured, int(cache.capacity / (1 - PRESSURE_STEP))) - cache.capacity
    if growth <= 0 or room < growth:
        cache.pressure_high_samples = 0
        return None
    cache.pressure_high_samples += 1
    if cache.pressure_high_samples < RECOVERY_SAMPLES and now - cache.pressure_low_at < RECOVERY_SECONDS:
        return None
    cache.pressure_high_samples = 0
    return cache.capacity + growth
