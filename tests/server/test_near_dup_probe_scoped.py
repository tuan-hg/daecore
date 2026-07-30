"""The near-duplicate probe ranks WITHIN the memory rows, not within a window.

The probe used to embed the incoming content, take a GLOBAL dense ranking cut
to the number of projected memory rows, and report the first in-set hit. Depth
and scope disagreed: on a corpus-dominated index the true nearest memory row
can sit far past that depth, every slot consumed by corpus rows the gate does
not even consider, and the probe reports "no near-duplicate" while one exists.
The engine then inserts a twin.

These tests drive the production probe factory (`lifecycle._make_near_dup_probe`)
against a REAL sqlite-vec index whose corpus is deliberately denser to the query
than any memory row, so a scope/depth mismatch fails them. The unit-level
mechanics of the scoped ranking itself live in
tests/retrieval/test_dense_retrieve_within.py.
"""
from __future__ import annotations

import math
import sqlite3
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / 'src'
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import pytest  # noqa: E402
import sqlite_vec  # noqa: E402

if not isinstance(sqlite_vec.serialize_float32([0.5]), bytes | bytearray):
    pytest.skip("sqlite_vec real C extension not available", allow_module_level=True)

from daecore.retrieval import searcher as searcher_mod  # noqa: E402
from daecore.retrieval.searcher import SemanticSearcher  # noqa: E402
from daecore.server import lifecycle as L  # noqa: E402

DIM = 8
BATCH = searcher_mod._FETCH_ROWS_BATCH
_ANGLE_FLOOR = 0.05


def _vector(rank: int, of: int) -> list[float]:
    """Unit vector whose angle to the probe query grows with `rank`."""
    angle = _ANGLE_FLOOR + (rank / (of + 1)) * (math.pi / 2 - _ANGLE_FLOOR)
    return [math.cos(angle), math.sin(angle)] + [0.0] * (DIM - 2)


def _index(memory_rowids, total):
    """A vec0 + chunks index where global rank == rowid.

    Every rowid in `memory_rowids` carries a `memory_id`; everything else is
    corpus. Placing the memory rows LAST makes the corpus uniformly nearer the
    query, which is the regime the old global-window probe could not answer.
    """
    conn = sqlite3.connect(":memory:")
    conn.enable_load_extension(True)
    sqlite_vec.load(conn)
    conn.enable_load_extension(False)
    conn.row_factory = sqlite3.Row
    conn.execute(
        f"CREATE VIRTUAL TABLE vec_chunks USING vec0("
        f"embedding float[{DIM}] distance_metric=cosine)"
    )
    conn.execute(
        "CREATE TABLE chunks("
        "id TEXT, content TEXT, memory_id TEXT, attention TEXT, "
        "invalid_at TEXT, served_to TEXT)"
    )
    members = set(memory_rowids)
    conn.executemany(
        "INSERT INTO vec_chunks(rowid, embedding) VALUES (?, ?)",
        [
            (rowid, sqlite_vec.serialize_float32(_vector(rowid, total)))
            for rowid in range(1, total + 1)
        ],
    )
    conn.executemany(
        "INSERT INTO chunks(rowid, id, content, memory_id, attention, "
        "invalid_at, served_to) VALUES (?, ?, ?, ?, ?, NULL, NULL)",
        [
            (
                rowid,
                f"c{rowid}",
                f"content {rowid}",
                f"mem_{rowid}" if rowid in members else None,
                'established' if rowid in members else None,
            )
            for rowid in range(1, total + 1)
        ],
    )
    conn.commit()
    return conn


def _searcher(conn) -> SemanticSearcher:
    """A searcher over `conn` with no drift verdict and empty rowid caches.

    `__new__` deliberately: a dim-8 fixture would fail the real `__init__`'s
    drift check against the configured embedder's dim, which suppresses the
    dense lane entirely and would mask whatever these tests assert.
    """
    instance = SemanticSearcher.__new__(SemanticSearcher)
    instance.conn = conn
    instance._drift = None
    instance._facet_rowids_cache = {}
    return instance


class _FakeModel:
    """Embeds anything to the probe query vector; no ONNX, no download."""

    def embed(self, texts, **_kw):
        return [[1.0] + [0.0] * (DIM - 1) for _ in texts]


def _arm(monkeypatch, conn):
    searcher = _searcher(conn)
    monkeypatch.setattr(L._state, '_searcher', searcher)
    monkeypatch.setattr(L._state, '_model', _FakeModel())
    return searcher


# --- the regression --------------------------------------------------------

def test_memory_row_ranked_deep_globally_is_still_found(monkeypatch):
    """5000 corpus rows all denser than any memory row -- the gate must still fire."""
    total, memory_rowids = 5000, [4998, 4999, 5000]
    conn = _index(memory_rowids, total)
    try:
        searcher = _arm(monkeypatch, conn)

        # The old formulation's window: a GLOBAL ranking cut to the memory-row
        # count holds nothing the gate considers, so it reported no match.
        window = searcher._dense_retrieve([1.0] + [0.0] * (DIM - 1),
                                          top_n=len(memory_rowids))
        assert not {rowid for rowid, _ in window} & set(memory_rowids)

        hit = L._make_near_dup_probe()('an incoming near-duplicate')
    finally:
        conn.close()

    assert hit is not None, "a near-duplicate existed and must not be missed"
    memory_id, cosine = hit
    assert memory_id == 'mem_4998', "the NEAREST memory row, not merely an in-set one"
    assert 0.0 <= cosine <= 1.0


def test_returned_cosine_is_the_raw_dense_similarity(monkeypatch):
    """The engine's threshold compares this against a ~0.93 bar."""
    total, target = 400, 400
    conn = _index([target], total)
    try:
        _arm(monkeypatch, conn)
        hit = L._make_near_dup_probe()('x')
        expected = 1.0 - conn.execute(
            "SELECT vec_distance_cosine(embedding, ?) AS d FROM vec_chunks "
            "WHERE rowid = ?",
            (sqlite_vec.serialize_float32([1.0] + [0.0] * (DIM - 1)), target),
        ).fetchone()["d"]
    finally:
        conn.close()

    assert hit[0] == f'mem_{target}'
    assert hit[1] == pytest.approx(expected)


def test_memory_set_past_the_sql_parameter_batch_is_ranked_as_one_set(monkeypatch):
    """A workspace with more memory rows than one statement can bind.

    The nearest memory row is placed past the first batch, so a probe that
    answered from whichever batch ran first would return the wrong record.
    """
    total = 4000
    # Rowid order == global rank, so the LOWEST member rowid is the nearest.
    # Batches follow the caller's iteration order, and `_rowids_for_memory`
    # returns a set -- the merge across batches is what makes this stable.
    memory_rowids = [*range(3000, 3000 + BATCH), 11, *range(3900, 4000)]
    conn = _index(memory_rowids, total)
    try:
        searcher = _arm(monkeypatch, conn)
        assert len(searcher._rowids_for_memory()) > BATCH

        hit = L._make_near_dup_probe()('an incoming near-duplicate')
        # What a per-batch answer that never merged would have returned.
        first_batch_best = min(memory_rowids[:BATCH])
    finally:
        conn.close()

    assert hit[0] == 'mem_11', "the set's nearest member, across batch boundaries"
    assert hit[0] != f'mem_{first_batch_best}'


def test_corpus_rows_are_never_returned(monkeypatch):
    """Rank 1 globally is corpus; the gate deduplicates memory against memory."""
    conn = _index([900], 1000)
    try:
        _arm(monkeypatch, conn)
        hit = L._make_near_dup_probe()('x')
    finally:
        conn.close()

    assert hit[0] == 'mem_900'


def test_index_with_no_memory_rows_returns_none(monkeypatch):
    """Fail-soft: nothing to deduplicate against, so the engine inserts as new."""
    conn = _index([], 500)
    try:
        _arm(monkeypatch, conn)
        assert L._make_near_dup_probe()('x') is None
    finally:
        conn.close()
