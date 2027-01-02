"""The exact vectors behind a search's best codes, from memory where they are held."""
from __future__ import annotations

import numpy as np

from daecore.retrieval import index_vectors, search_cache
from daecore.retrieval.index_vectors import damaged
from daecore.retrieval.search_preload import rows_resident
from daecore.storage.index.search_atoms import DENSE_BLOCK_ROWS
from daecore.storage.index.vector_encoding import decode_rows, unpack_embeddings


def _row_size(value):
    return len(value[0]) + len(value[1]) + 160


class HeadVectors:
    """One search's reads of exact vectors. Without an owner every read is fresh and nothing is kept."""

    def __init__(self, conn, owner, dimension: int, vector_epoch: int):
        self._conn, self._owner = conn, owner
        self._dimension, self._epoch = dimension, vector_epoch
        self.touched_bytes = 0

    def read(self, wanted: list[int]):
        """Decoded vectors and text hashes of the texts in ``wanted``, which is sorted, in its order.

        Resident blocks serve the texts they hold; every other text takes the
        per-row cache path, so a query never loads a whole block on its own.
        Background preload fills the blocks when residency applies.
        """
        revisions = index_vectors.row_block_revisions(self._conn, sorted({atom // DENSE_BLOCK_ROWS for atom in wanted}))
        atoms = np.asarray(wanted, dtype=np.int64)
        matrix = np.empty((len(wanted), self._dimension), dtype='<f4')
        hashes = np.empty(len(wanted), dtype='S32')
        served = np.zeros(len(wanted), dtype=bool)
        for block in self._resident_blocks(revisions):
            held = slice(*np.searchsorted(atoms, (block.start, block.start + DENSE_BLOCK_ROWS)))
            slots = block.slots[atoms[held] - block.start]
            if (slots < 0).any():
                raise damaged('contains sign codes without matching vectors')
            matrix[held] = decode_rows(block.values[slots], block.peaks[slots])
            hashes[held] = block.hashes[slots]
            served[held] = True
        self.touched_bytes += int(served.sum()) * index_vectors.row_block_bytes(self._dimension)
        places = np.flatnonzero(~served)
        if len(places):
            matrix[places], hashes[places] = self._read_rows([wanted[int(place)] for place in places], revisions)
        return matrix, hashes

    def _resident_blocks(self, revisions):
        # Row blocks exist only once a preload has decided residency for this
        # owner; before that a block lookup could only miss. The block count is
        # read again per query (one B-tree descent, under two microseconds)
        # because a served generation grows in place, through delta updates
        # and memory projection, and the fit must not outlive that growth.
        if not getattr(self._owner, 'rows_resident', False) or not rows_resident(
                index_vectors.row_blocks(self._conn), self._dimension, self._owner.resident_codes_bytes):
            return ()
        return search_cache.DENSE_CACHE.lookup([
            index_vectors.row_block_key(self._owner, block, self._epoch, revision)
            for block, revision in revisions.items()]).values()

    def _read_rows(self, atoms, revisions):
        rows = self._rows(atoms, revisions)
        if len(rows) != len(atoms):
            raise damaged('contains sign codes without matching vectors')
        self.touched_bytes += sum(_row_size(value) for value in rows.values())
        return (unpack_embeddings([rows[atom][0] for atom in atoms], self._dimension),
                np.array([rows[atom][1] for atom in atoms], dtype='S32'))

    def _rows(self, atoms, revisions):
        """Return {atom: (encoded vector, text hash)} through the bounded row cache."""
        if self._owner is None:
            return index_vectors.load_rows(self._conn, atoms, self._dimension)
        keys = {atom: (self._owner, 'row', atom, self._epoch, revisions[atom // DENSE_BLOCK_ROWS]) for atom in atoms}
        cached = search_cache.DENSE_CACHE.lookup(keys.values())
        found = {atom: cached[key] for atom, key in keys.items() if key in cached}
        missing = [atom for atom in atoms if atom not in found]
        if missing:
            loaded = index_vectors.load_rows(self._conn, missing, self._dimension)
            search_cache.DENSE_CACHE.store((keys[atom], value, _row_size(value)) for atom, value in loaded.items())
            found.update(loaded)
        return found
