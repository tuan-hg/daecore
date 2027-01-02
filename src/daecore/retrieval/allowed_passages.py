"""Which texts of each block one search may return."""
from __future__ import annotations

import numpy as np

from daecore.retrieval import search_cache
from daecore.retrieval.index_vectors import CodePartitions, every_text_coded
from daecore.retrieval.selection import (
    CORPUS_SCOPES,
    LIVE_FILES,
    MEMORY_ROWS_SQL,
    MEMORY_SCOPE,
    ChunkSelection,
)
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


def _size(mask) -> int:
    return mask.nbytes + 256


class Eligibility:
    """Which texts of each block one query may return, cached under the revisions that can change them.

    A selection that names its workspaces keeps file passages and memory apart. The memory store decides memory
    rows alone, so a saved memory leaves every file mask valid, and the few memories are read by their own index.

    The live file passages of whole workspaces are the texts that hold a sign code there. Each scope and block of codes
    has its own revision, so an edit renews only the masks of the blocks it touched.
    """

    def __init__(self, conn, owner, selection, canonical_revision=None, *, partitions: CodePartitions | None = None):
        self._conn, self._selection = conn, selection
        self._owner = owner if canonical_revision is not None else None
        self._split = selection.scopes is not None and CORPUS_SCOPES not in selection.scopes
        self._memory = np.empty(0, dtype=np.int64)
        self._partitions = None
        if not self._split:
            self._files = selection
            self._revision = (selection.revision(conn, include_vectors=False), canonical_revision)
            return
        workspaces = [scope[len('corpus:'):] for scope in selection.scopes if scope != MEMORY_SCOPE]
        self._files = ChunkSelection('c.memory_id IS NULL') & selection if workspaces else None
        self._file_scopes = ['corpus:' + workspace for workspace in workspaces]
        self._revision = ('files', search_revision(conn, workspace_ids=workspaces, include_memory=False,
                                                   include_vectors=False))
        if self._owner is not None and selection.files == LIVE_FILES:
            self._partitions = partitions or CodePartitions(conn, owner)
        if MEMORY_SCOPE in selection.scopes:
            revision = search_revision(conn, workspace_ids=(), include_vectors=False)
            self._memory = self._cached(('memory', revision, canonical_revision), self._memory_atoms)

    def _cached(self, key, load):
        if self._owner is None:
            return load()
        return search_cache.DENSE_CACHE.get((self._owner, 'mask', self._selection, *key), load, _size)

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
        mask = self._file_mask(block)
        start = block * native.BLOCK_ROWS
        low, high = np.searchsorted(self._memory, (start, start + native.BLOCK_ROWS))
        if low < high:
            mask = mask.copy()
            mask[self._memory[low:high] - start] = True
        return mask

    def _file_mask(self, block):
        if self._files is None:
            return np.zeros(native.BLOCK_ROWS, dtype=bool)
        if self._partitions is not None and self._every_text_coded(block):
            masks = [self._partition_mask(scope, block) for scope in self._file_scopes
                     if block in self._partitions.blocks(scope)]
            return masks[0] if len(masks) == 1 else np.any([*masks, np.zeros(native.BLOCK_ROWS, dtype=bool)], axis=0)
        return self._cached((block, *self._revision), lambda: eligibility_mask(self._conn, self._files, block))

    def _every_text_coded(self, block) -> bool:
        """An index from an earlier version can hold a text without a code, which only the passages themselves name.

        Today every write stores the code with the text, so the answer changes only with the block's codes.
        """
        revisions = self._partitions.revisions(block)
        known = self._owner.coded_blocks.get(block)
        if known is None or known[0] != revisions:
            known = self._owner.coded_blocks[block] = (revisions, every_text_coded(self._conn, block))
        return known[1]

    def _partition_mask(self, scope, block):
        def load():
            mask = np.zeros(native.BLOCK_ROWS, dtype=bool)
            mask[self._partitions.offsets(scope, block)] = True
            mask.flags.writeable = False
            return mask

        version = self._partitions.epochs['codes'], self._partitions.blocks(scope)[block]
        return search_cache.DENSE_CACHE.get((self._owner, 'mask', scope, block, *version), load, _size)
