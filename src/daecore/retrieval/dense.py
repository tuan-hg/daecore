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
from dataclasses import dataclass
from functools import cache

import numpy as np

from daecore import envconf
from daecore.retrieval import index_vectors, search_cache
from daecore.retrieval.allowed_passages import Eligibility
from daecore.retrieval.capacity import STRATEGY_ID, observe_working_set
from daecore.retrieval.head_vectors import HeadVectors
from daecore.retrieval.index_vectors import damaged
from daecore.retrieval.selection import scope_matches
from daecore.storage import native
from daecore.storage.index.vector_encoding import code_bytes, sign_codes

# Coarse head per query form, chosen from the scanned population. Measured on
# the frozen Gemma panel with real-manifold distractors: the head grows
# sublinearly while accurate reads stay bounded. Candidate quality has been
# measured through 6,400 on the full panel and through 16,384 on a separate
# 96-query crowded sample. Neither is a claim of lossless nearest neighbors.
_HEAD_LADDER = ((250_000, 3200), (2_500_000, 6400), (25_000_000, 12800))
HEAD_MAX = 16384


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
    if len(peers) > needed:
        peers = peers[_by_hash(conn, ids[peers], hashes)[:needed]]
    return np.concatenate((better, earlier, peers))


def _by_hash(conn, ids, hashes):
    """The order of these texts' full hashes; ``hashes`` keeps the ones already read."""
    missing = [int(atom) for atom in ids if int(atom) not in hashes]
    if missing:
        hashes.update(conn.execute(
            'SELECT atom_id, text_sha256_bytes FROM search_atoms INDEXED BY search_atom_hash_lookup '
            'WHERE atom_id IN (SELECT value FROM json_each(?))',
            (json.dumps(missing),),
        ).fetchall())
    if any(int(atom) not in hashes for atom in ids):
        raise damaged('contains orphan sign codes')
    # Digest bytes order exactly as their lowercase hex does.
    return np.argsort(np.array([hashes[int(atom)] for atom in ids], dtype='S32'))


@dataclass(frozen=True)
class _Queries:
    """The usable query forms, each with its place among the forms asked for."""

    places: list[int]
    vectors: np.ndarray
    norms: np.ndarray

    @property
    def dimension(self) -> int:
        return int(self.vectors.shape[1])


def _usable_queries(embeddings) -> _Queries | None:
    """Every form with a finite, nonzero vector, or None when there is none."""
    forms = [(place, np.asarray(value, dtype=np.float32)) for place, value in enumerate(embeddings)
             if value is not None]
    if not forms:
        return None
    vectors = np.stack([value for _, value in forms])
    if vectors.ndim != 2:
        raise ValueError('query embeddings must be one-dimensional vectors')
    with np.errstate(invalid='ignore', divide='ignore', over='ignore'):
        norms = np.linalg.norm(vectors, axis=1)
    valid = np.isfinite(norms) & (norms > 0)
    if not valid.any():
        return None
    places = [place for (place, _), accepted in zip(forms, valid, strict=True) if accepted]
    return _Queries(places, vectors[valid], norms[valid])


class _Sweep:
    """One pass over the sign codes, keeping each form's nearest texts.

    The heads are kept at the largest possible depth while blocks stream; the
    population is known only after the last block.
    """

    def __init__(self, conn, owner, queries: _Queries, scopes):
        self._conn, self._owner = conn, owner
        self._width = code_bytes(queries.dimension)
        self._query_codes = sign_codes(queries.vectors, queries.dimension).view('<u8').reshape(
            len(queries.places), self._width // 8)
        self.epochs, self._directory = index_vectors.code_directory(conn)
        self._scopes = sorted(name for name in self._directory if scope_matches(name, scopes))
        self._heads = [None] * len(queries.places)
        self._tie_hashes = {}
        self._threads = sweep_threads()
        self.population = self.examined = 0
        self.touched_bytes = self.mask_bytes = 0

    def run(self, eligibility) -> None:
        for block in sorted({block for scope in self._scopes for block in self._directory[scope]}):
            # One bounded eligibility mask serves every scope and query form.
            # The SQL predicate applies to the same occurrence, before any head
            # is limited. A bitmap also collapses cross-scope copies immediately.
            mask = eligibility.mask(block)
            self.mask_bytes += mask.nbytes + 256
            self.touched_bytes += mask.nbytes + 256
            if not mask.any():
                continue
            if parts := self._eligible_parts(block, mask.copy()):
                # Deduplication bounds this union to one block. Prune once per
                # block, not once per workspace inside it: the same total ordering
                # produces the same head without repeating encrypted tie-hash reads.
                self._keep_nearest(*(_joined(part) for part in zip(*parts, strict=True)))

    def _codes(self, scope, block):
        def load():
            return index_vectors.load_code_block(self._conn, scope, block, self._width)

        if self._owner is None:
            return load()
        key = (self._owner, 'codes', scope, block, self.epochs['codes'], self._directory[scope][block])
        return search_cache.DENSE_CACHE.get(key, load, lambda value: value.nbytes)

    def _eligible_parts(self, block, eligible):
        """Per scope the block's texts still in ``eligible``, which loses each one it returns."""
        parts = []
        for scope in self._scopes:
            if block not in self._directory[scope]:
                continue
            codes = self._codes(scope, block)
            self.touched_bytes += codes.nbytes
            self.examined += len(codes.offsets)
            accepted = eligible[codes.offsets]
            if not accepted.any():
                continue
            # A block whose rows are all eligible, the usual case, is scored
            # in place; only a filtered block gathers a copy.
            taken = slice(None) if accepted.all() else accepted
            ids = codes.ids[taken]
            eligible[codes.offsets[taken]] = False
            self.population += len(ids)
            parts.append((ids, codes.codes[taken], codes.prefixes[taken]))
        return parts

    def _keep_nearest(self, ids, codes, prefixes) -> None:
        block_distances = native.hamming_distances(codes, self._query_codes, self._width, self._threads)
        for form, distances in enumerate(block_distances):
            found = (distances, ids, prefixes)
            if self._heads[form] is not None:
                found = tuple(np.concatenate(pair) for pair in zip(self._heads[form], found, strict=True))
            keep = self._nearest(found, HEAD_MAX)
            self._heads[form] = tuple(values[keep] for values in found)
        if len(self._tie_hashes) > len(self._heads) * HEAD_MAX:
            retained = {int(atom) for _, candidates, _ in self._heads for atom in candidates}
            self._tie_hashes = {atom: digest for atom, digest in self._tie_hashes.items() if atom in retained}

    def _nearest(self, found, limit):
        distances, ids, prefixes = found
        return _nearest(self._conn, distances, ids, limit, prefixes=prefixes, hashes=self._tie_hashes)

    def candidates(self, head: int) -> list[list[int]]:
        """Each form's ``head`` nearest texts."""
        return [found[1][self._nearest(found, head)].tolist() for found in self._heads]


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
    queries = _usable_queries(query_embeddings) if limit > 0 else None
    if queries is None:
        return results
    # Exact dimensions cannot be inferred from padded sign-code width. Read
    # the table contract, which also works for an empty or damaged generation.
    from daecore.storage.index.chunk_projection import vector_schema_matches

    if not vector_schema_matches(conn, queries.dimension):
        raise ValueError('query and index vector dimensions differ')
    if owner is not None:
        search_cache.observe_memory_pressure()
    sweep = _Sweep(conn, owner, queries, selection.scopes)
    sweep.run(Eligibility(conn, owner, selection, canonical_revision))
    head = coarse_head(sweep.population)
    touched_bytes = sweep.touched_bytes
    if sweep.population:
        vectors = HeadVectors(conn, owner, queries.dimension, sweep.epochs['vectors'])
        found = _rescored(vectors, queries, sweep.candidates(head), limit)
        touched_bytes += vectors.touched_bytes
        for place, hits in zip(queries.places, found, strict=True):
            results[place] = hits
    if stats is not None:
        stats.update(population=sweep.examined, eligible_texts=sweep.population, head=min(sweep.population, head),
                     working_set_bytes=touched_bytes, mask_bytes=sweep.mask_bytes, codes_epoch=sweep.epochs['codes'])
    if owner is not None and observe_capacity:
        observe_working_set(owner, touched_bytes, sweep.epochs['codes'])
    return results


def _rescored(vectors: HeadVectors, queries: _Queries, atoms_by_form, limit):
    """Each form's best ``limit`` candidates by exact cosine."""
    wanted = sorted({atom for atoms in atoms_by_form for atom in atoms})
    # One materialization of the accurate rows serves every form. einsum keeps
    # the rescore off BLAS: it must not change process-wide thread settings
    # while ORT and concurrent queries share the host, and the head is small
    # enough that FP32 accumulation without BLAS is not the bottleneck.
    matrix, hashes = vectors.read(wanted)
    position = {atom: index for index, atom in enumerate(wanted)}
    with np.errstate(invalid='ignore', divide='ignore', over='ignore'):
        norms = np.linalg.norm(matrix, axis=1)
        scores = np.einsum('ij,kj->ik', matrix, queries.vectors, optimize=False) / (norms[:, None] * queries.norms[None, :])
    scores[~(np.isfinite(norms) & (norms > 0)), :] = np.nan
    found = []
    for form, atoms in enumerate(atoms_by_form):
        positions = np.array([position[atom] for atom in atoms], dtype=np.int64)
        form_scores = scores[positions, form]
        selected = _top(form_scores, hashes[positions], limit)
        found.append([(wanted[positions[p]], max(-1., min(1., float(form_scores[p])))) for p in selected])
    return found
