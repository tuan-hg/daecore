"""Fill the search cache ahead of the next search."""
from __future__ import annotations

from daecore.retrieval import index_vectors, search_cache
from daecore.retrieval.disk_order import PlannedBlock, load_blocks, plan_block
from daecore.storage import native
from daecore.storage.index.vector_encoding import code_bytes

# The codes and vectors a pass holds may take this share of the cache. The rest
# stays free for the keyword reader, the lists of allowed texts and the vectors
# a search reads by itself.
HELD_SHARE = 0.85
# Blocks loaded under one snapshot: short enough that the pass never holds
# a read transaction long, few enough pool turns that it does not crowd
# concurrent recalls.
PRELOAD_BATCH_BLOCKS = 16


def preload(snapshot, owner, dimension, *, should_stop=None, on_batch=None):
    """Hold what one reader's next searches need, as far as the cache has room.

    Every search scans all sign codes, so they are held together or not at all. The
    vectors follow from the newest texts to the oldest until their share is full, so speed
    falls gradually once an index outgrows it; a search reads the other vectors by itself.
    Blocks load in short batches, each under its own snapshot from
    ``snapshot()``, so the pass never holds one read transaction for its
    whole duration and an entry always carries the revision it was read at.
    The pass ends early when ``should_stop`` says so or the owner
    retires or the ceiling shrinks; ``on_batch`` runs after each batch, for pacing. Returns
    content-free counts.
    """
    return _Pass(snapshot, owner, dimension, should_stop or (lambda: False), on_batch or (lambda: None)).run()


class _Pass:
    def __init__(self, snapshot, owner, dimension, should_stop, on_batch):
        self._snapshot, self._owner, self._dimension = snapshot, owner, dimension
        self._should_stop, self._on_batch = should_stop, on_batch
        self._capacity = search_cache.DENSE_CACHE.capacity
        self._room = self._capacity * HELD_SHARE
        self._report = {'code_blocks': 0, 'row_blocks': 0, 'codes_resident': False, 'rows_resident': False,
                        'stopped': False}

    def run(self) -> dict:
        with self._snapshot() as conn:
            partitions = self._fitting_partitions(conn)
            stored = index_vectors.row_blocks(conn) if partitions else 0
        if not self._stopped():
            self._load_codes(partitions)
            self._load_vectors(stored)
        return self._report

    def _stopped(self) -> bool:
        shrunk = search_cache.DENSE_CACHE.capacity < self._capacity
        if shrunk or self._owner.retired or self._should_stop():
            self._report['stopped'] = True
        return self._report['stopped']

    def _fitting_partitions(self, conn) -> list[tuple[int, str]]:
        """Every block of every scope's codes, or none when they would not all fit."""
        _, directory = index_vectors.code_directory(conn)
        partitions = sorted((block, scope) for scope in directory for block in directory[scope])
        row, overhead = index_vectors.code_row_bytes(self._dimension), len(partitions) * 256
        # Counting reads every code, so it is left for an index whose full blocks would not fit.
        if len(partitions) * native.BLOCK_ROWS * row + overhead > self._room:
            coded = int(conn.execute('SELECT count(*) FROM search_scope_codes').fetchone()[0])
            if coded * row + overhead > self._room:
                return []
        self._report['codes_resident'] = bool(partitions)
        return partitions

    def _batches(self, items):
        for start in range(0, len(items), PRELOAD_BATCH_BLOCKS):
            if self._stopped():
                return
            yield items[start:start + PRELOAD_BATCH_BLOCKS]
            self._on_batch()

    def _hold(self, key, load, counter) -> None:
        # A block already present is found, not loaded; only loads count.
        def counted():
            value = load()
            self._report[counter] += 1
            return value

        self._room -= search_cache.DENSE_CACHE.get(key, counted, lambda value: value.nbytes).nbytes

    def _load_codes(self, partitions) -> None:
        width = code_bytes(self._dimension)
        for batch in self._batches(partitions):
            with self._snapshot() as conn:
                epochs, directory = index_vectors.code_directory(conn)
                for block, scope in batch:
                    if self._stopped():
                        return
                    revision = directory.get(scope, {}).get(block)
                    if revision is not None:
                        self._hold((self._owner, 'codes', scope, block, epochs['codes'], revision),
                                   lambda conn=conn, scope=scope, block=block:
                                   index_vectors.load_code_block(conn, scope, block, width), 'code_blocks')

    def _load_vectors(self, stored: int) -> None:
        held: set[int] = set()
        for batch in self._batches(range(stored - 1, -1, -1)):
            complete = self._hold_vectors(batch, held)
            # A search may use each batch at once, and what an earlier pass left until this one ends.
            self._owner.held_blocks |= held
            if not complete:
                break
        if not self._report['stopped']:
            self._owner.held_blocks = frozenset(held)
            self._report['rows_resident'] = 0 < stored == len(held)

    def _hold_vectors(self, batch, held: set[int]) -> bool:
        """Hold a batch of vector blocks; False once the room is used or the pass must stop."""
        with self._snapshot() as conn:
            planned, complete = self._plan(conn, batch, held)
            loaded = load_blocks(conn, planned, self._dimension)
        search_cache.DENSE_CACHE.store([(plan.key, value, value.nbytes) for plan, value in loaded])
        self._report['row_blocks'] += len(loaded)
        held.update(plan.block for plan, _ in loaded)
        return complete

    def _plan(self, conn, batch, held: set[int]) -> tuple[list[PlannedBlock], bool]:
        """The blocks to read, as far as there is room, and whether there was room for all. One already present
        is held as it is."""
        planned = []
        epochs, _ = index_vectors.code_directory(conn)
        revisions = index_vectors.row_block_revisions(conn, batch)
        for block in batch:
            key = index_vectors.row_block_key(self._owner, block, epochs['vectors'], revisions[block])
            present = search_cache.DENSE_CACHE.lookup([key])
            plan = None if present else plan_block(conn, block, key)
            size = present[key].nbytes if plan is None else plan.nbytes(self._dimension)
            if size > self._room or self._stopped():
                return planned, False
            self._room -= size
            if plan is None:
                held.add(block)
            else:
                planned.append(plan)
        return planned, True
