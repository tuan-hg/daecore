"""Which texts of each block one search may return."""
from __future__ import annotations

import numpy as np

from daecore.retrieval import search_cache
from daecore.retrieval.selection import CORPUS_SCOPES, MEMORY_ROWS_SQL, MEMORY_SCOPE, ChunkSelection
from daecore.storage import native
from daecore.storage.index.search_atoms import search_revision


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
        return search_cache.DENSE_CACHE.get((self._owner, 'mask', self._selection, *key), load,
                                            lambda value: value.nbytes + 256)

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
