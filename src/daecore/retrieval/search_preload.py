"""Fill the search cache ahead of the next search."""
from __future__ import annotations

from daecore.retrieval import index_vectors, search_cache
from daecore.storage.index.search_atoms import DENSE_BLOCK_ROWS
from daecore.storage.index.vector_encoding import code_bytes

# Residency keeps every accurate row in the shared cache when codes, rows and
# masks together leave this fraction of the envelope free for the keyword
# reader and cold reloads. Preload checks the live ceiling and stops on a
# shrink. Queries may use surviving blocks but reload only missing head rows.
RESIDENCY_FRACTION = 0.85
# Blocks preloaded under one snapshot: short enough that the pass never holds
# a read transaction long, few enough pool turns that it does not crowd
# concurrent recalls.
PRELOAD_BATCH_BLOCKS = 16


def resident_codes_bytes(codes: int, code_blocks: int, dimension: int) -> int:
    """Resident bytes of that many scope codes held in that many code blocks."""
    return codes * index_vectors.code_row_bytes(dimension) + code_blocks * 256


def codes_resident(codes: int, code_blocks: int, dimension: int, capacity: int | None = None) -> bool:
    """Whether that many scope codes, in that many blocks, fit the envelope with room to spare."""
    capacity = search_cache.DENSE_CACHE.configured if capacity is None else capacity
    return code_blocks > 0 and resident_codes_bytes(codes, code_blocks, dimension) <= capacity * RESIDENCY_FRACTION


def rows_resident(blocks: int, dimension: int, codes_bytes: int, capacity: int | None = None) -> bool:
    """Whether the accurate rows of that many dense blocks may stay resident beside those code bytes.

    A text shared by several scopes holds one code per scope, so the codes
    are charged at their measured size, never as one per atom.
    """
    capacity = search_cache.DENSE_CACHE.configured if capacity is None else capacity
    needed = codes_bytes + blocks * (DENSE_BLOCK_ROWS * index_vectors.row_block_bytes(dimension) + 256)
    return blocks > 0 and needed <= capacity * RESIDENCY_FRACTION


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
    return _Pass(snapshot, owner, dimension, should_stop or (lambda: False), on_batch or (lambda: None)).run()


class _Pass:
    def __init__(self, snapshot, owner, dimension, should_stop, on_batch):
        self._snapshot, self._owner, self._dimension = snapshot, owner, dimension
        self._should_stop, self._on_batch = should_stop, on_batch
        self._initial_capacity = search_cache.DENSE_CACHE.capacity
        self._report = {'code_blocks': 0, 'row_blocks': 0, 'codes_resident': False, 'rows_resident': False,
                        'stopped': False}

    def run(self) -> dict:
        partitions, blocks, codes_bytes = self._plan()
        # A pass told to stop before its first batch reports the stop and
        # leaves the owner on the per-row path.
        if not self._stopped():
            self._owner.rows_resident = self._report['rows_resident']
            self._owner.resident_codes_bytes = codes_bytes
            self._load_codes(partitions)
            self._load_rows(blocks)
        return self._report

    def _stopped(self) -> bool:
        if self._should_stop() or self._owner.retired or search_cache.DENSE_CACHE.capacity < self._initial_capacity:
            self._report['stopped'] = True
        return self._report['stopped']

    def _plan(self):
        """The code partitions and row blocks to hold, and the bytes the codes take."""
        with self._snapshot() as conn:
            _, directory = index_vectors.code_directory(conn)
            partitions = sorted((block, scope) for scope in directory for block in directory[scope])
            coded = int(conn.execute('SELECT count(*) FROM search_scope_codes').fetchone()[0])
            stored = index_vectors.row_blocks(conn)
        codes_bytes = resident_codes_bytes(coded, len(partitions), self._dimension)
        codes = codes_resident(coded, len(partitions), self._dimension, self._initial_capacity)
        rows = codes and rows_resident(stored, self._dimension, codes_bytes, self._initial_capacity)
        self._report.update(codes_resident=codes, rows_resident=rows)
        return partitions if codes else [], range(stored if rows else 0), codes_bytes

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

        search_cache.DENSE_CACHE.get(key, counted, lambda value: value.nbytes)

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

    def _load_rows(self, blocks) -> None:
        for batch in self._batches(blocks):
            with self._snapshot() as conn:
                epochs, _ = index_vectors.code_directory(conn)
                revisions = index_vectors.row_block_revisions(conn, batch)
                for block in batch:
                    if self._stopped():
                        return
                    self._hold(index_vectors.row_block_key(self._owner, block, epochs['vectors'], revisions[block]),
                               lambda conn=conn, block=block:
                               index_vectors.load_row_block(conn, block, self._dimension), 'row_blocks')
