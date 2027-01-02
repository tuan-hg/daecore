"""One keyword lookup and one vector lookup against the served index, with nothing served or recorded."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

# The populations dense discovery serves, probed in this order: live corpus occurrences, then current
# memory, so an installation with saved memory and no workspace is searched too. Neither includes an
# invalidated row; sealed copies have no sign-code partition row and must not be scored.
_CORPUS = "c.memory_id IS NULL AND c.corpus_state='live' AND c.invalid_at IS NULL"
_MEMORY = "c.memory_id IS NOT NULL AND c.invalid_at IS NULL"


@dataclass(frozen=True, slots=True)
class _Sample:
    """One stored text the lookups must find again."""

    population: str
    rowid: int
    text: str
    vector: bytes
    workspace: str | None


def _sample_rows(connection: Any) -> tuple[str, list]:
    """The first population that holds rows, and up to 64 of its atoms with the workspace of their first row."""
    for population in (_CORPUS, _MEMORY):
        # Take the texts in order and look up the passages of each. Left to choose, SQLite, which has no planner
        # statistics, walks the live passages for every text.
        passages = (f"FROM chunk_search_atoms r CROSS JOIN chunks c ON c.id=r.chunk_id "
                    f"WHERE r.atom_id=a.atom_id AND {population}")
        rows = connection.execute(
            "SELECT a.atom_id, a.text_sha256, v.embedding_ref, "
            f"(SELECT c.workspace_id {passages} ORDER BY c.id LIMIT 1) "
            "FROM search_atoms a NOT INDEXED JOIN vec_chunks v ON v.rowid=a.atom_id "
            f"WHERE EXISTS (SELECT 1 {passages}) ORDER BY a.atom_id LIMIT 64"
        ).fetchall()
        if rows:
            return population, rows
    return _CORPUS, []


def _read_samples(connection: Any, population: str, rows: list) -> list[_Sample]:
    from daecore.storage.index.payloads import payloads, read_texts

    texts = read_texts(connection, (row[1] for row in rows))
    vectors = payloads(connection).read(row[2] for row in rows)
    return [_Sample(population, int(row[0]), text, vector, row[3])
            for row, text, vector in zip(rows, texts, vectors, strict=True)]


def _choose(connection: Any, samples: list[_Sample]) -> tuple[_Sample, tuple[str, ...]]:
    """The first sample with words to look up, and those words. Punctuation alone has none, but its vector is
    still searchable, so the first sample stands in when no text has a word."""
    from daecore.storage.index.lexical import index_tokens, tokenizer

    splitter = tokenizer(connection)
    for sample in samples:
        words = dict.fromkeys(word for word, _, _ in index_tokens(splitter, str(sample.text)) if len(word) >= 2)
        if words:
            return sample, tuple(words)[:16]
    return samples[0], ()


def _keywords_find(connection: Any, sample: _Sample, words: tuple[str, ...]) -> bool:
    from daecore.retrieval.lexical import matching
    from daecore.storage.index.errors import SchemaMismatchError
    from daecore.storage.native import BLOCK_ROWS

    try:
        masks = dict(matching(lambda: connection, [' '.join(words)]))
    except SchemaMismatchError:
        return False
    block, row = divmod(sample.rowid, BLOCK_ROWS)
    bits = masks.get(block)
    return bits is not None and bool(bits[row // 8] & (1 << (row % 8)))


def _vector_finds(connection: Any, sample: _Sample) -> bool:
    from daecore.retrieval.dense import retrieve
    from daecore.storage.index.errors import SchemaMismatchError
    from daecore.storage.index.vector_encoding import unpack_embedding

    try:
        query = unpack_embedding(bytes(sample.vector))
        hits = retrieve(connection, None, [query], 1, _own_partition(sample))[0]
        return bool(hits and hits[0][0] == sample.rowid and abs(hits[0][1] - 1.) <= 1e-6)
    except (TypeError, ValueError, SchemaMismatchError):
        return False


def _own_partition(sample: _Sample):
    """The probe verifies the lane, not the population: dense discovery reads only the atom's own partitions, uncached."""
    from daecore.retrieval.selection import MEMORY_SCOPE, ChunkSelection

    if sample.population == _CORPUS:
        return ChunkSelection.corpus() & ChunkSelection(
            'c.atom_id=? AND c.workspace_id IS ?', (sample.rowid, sample.workspace),
            frozenset({'corpus:' + (sample.workspace or '')}))
    return ChunkSelection.memory() & ChunkSelection('c.atom_id=?', (sample.rowid,), frozenset({MEMORY_SCOPE}))


def probe_search(connection: Any) -> tuple[int, int]:
    """How many lookups ran, and how many did not find the stored text they were made from."""
    from daecore.storage.index.errors import SchemaMismatchError

    population, rows = _sample_rows(connection)
    if not rows:
        return 0, 0
    try:
        samples = _read_samples(connection, population, rows)
    except (SchemaMismatchError, UnicodeDecodeError):
        return 2, 2
    sample, words = _choose(connection, samples)
    found = [_keywords_find(connection, sample, words)] if words else []
    found.append(_vector_finds(connection, sample))
    return len(found), found.count(False)


__all__ = ['probe_search']
