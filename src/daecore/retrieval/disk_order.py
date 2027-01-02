"""Reading many vector blocks in the order in which their vectors lie on disk.

Vectors are saved in the order of their texts, with the texts and keyword pages of the same files between them.
Looking up every vector's place reads the whole lookup table, page by page from all over the disk. So this looks
up one vector in every stretch and reads the file from one of them to the next.
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import pairwise

import numpy as np

from daecore.retrieval import index_vectors
from daecore.storage.index.payloads import BATCH_ROWS, payloads
from daecore.storage.index.vector_encoding import encoded_vector_size

STRETCH = 256
# A stretch with more other payloads than this per vector is not read through: its vectors are looked up one by one.
_MOST_PLACES_PER_VECTOR = 4


@dataclass(frozen=True)
class PlannedBlock:
    """What the index says about one vector block: its texts and the vector that each one refers to."""

    block: int
    key: tuple
    offsets: np.ndarray
    references: list[bytes]
    hashes: np.ndarray

    def nbytes(self, dimension: int) -> int:
        """What the block takes once its vectors are loaded."""
        return index_vectors.packed_bytes(len(self.offsets), dimension)


def plan_block(conn, block: int, key: tuple) -> PlannedBlock:
    rows = index_vectors.block_rows(conn, block)
    start = block * index_vectors.DENSE_BLOCK_ROWS
    return PlannedBlock(
        block, key, np.array([row[0] - start for row in rows], dtype=np.int32), [bytes(row[1]) for row in rows],
        index_vectors.text_hashes([row[2] for row in rows]))


def load_blocks(conn, planned: list[PlannedBlock], dimension: int) -> list[tuple[PlannedBlock, index_vectors.RowBlock]]:
    """These blocks with their vectors. A block that lost one since it was planned is left out."""
    planned = sorted(planned, key=lambda plan: plan.block)
    vectors = _read_vectors(conn, [reference for plan in planned for reference in plan.references], dimension)
    return [
        (plan, index_vectors.pack_block(plan.block, plan.offsets, b''.join(map(vectors.get, plan.references)),
                                        plan.hashes, dimension))
        for plan in planned if vectors.keys() >= set(plan.references)
    ]


def _read_vectors(conn, references: list[bytes], dimension: int) -> dict[bytes, bytes]:
    """Each vector by its reference, for references in the order of their texts."""
    width, wanted = encoded_vector_size(dimension), set(references)
    found: dict[bytes, bytes] = {}
    for first, last in _dense_stretches(conn, references):
        found.update(payloads(conn).read_between(first, last, length=width, wanted=wanted))
    # The rest lies apart from its neighbors, as after many edits, or is gone.
    places = sorted(_look_up(conn, sorted(wanted.difference(found))).values())
    for start in range(0, len(places), BATCH_ROWS):
        there = payloads(conn).read_places(places[start:start + BATCH_ROWS])
        # A clean-up since the lookup can have given a place to another payload.
        found.update((reference, there[reference]) for reference in wanted.intersection(there))
    index_vectors.require_vector_width(list(found.values()), dimension)
    return found


def _look_up(conn, references: list[bytes]) -> dict[bytes, int]:
    places: dict[bytes, int] = {}
    for start in range(0, len(references), BATCH_ROWS):
        places.update(payloads(conn).places(references[start:start + BATCH_ROWS]))
    return places


def _dense_stretches(conn, references: list[bytes]) -> list[tuple[int, int]]:
    """The first and last place of each stretch whose vectors lie close together."""
    if not references:
        return []
    samples = [*range(0, len(references) - 1, STRETCH), len(references) - 1]
    places = _look_up(conn, [references[sample] for sample in samples])
    stretches = []
    for start, stop in pairwise(samples):
        first, last = places.get(references[start]), places.get(references[stop])
        if first is not None and last is not None and 0 <= last - first <= _MOST_PLACES_PER_VECTOR * (stop - start):
            stretches.append((first, last))
    return stretches
