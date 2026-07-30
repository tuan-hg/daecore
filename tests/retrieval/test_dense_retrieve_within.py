"""A dense ranking scoped to a row set, not a global ranking cut to its size.

`_dense_retrieve` ranks the whole corpus. A caller holding a small row set --
the near-duplicate gate holds the memory-projection rows -- cannot get its
nearest member out of that by requesting a depth equal to the set size: the
window is global, so on a corpus-dominated index every slot can be consumed by
rows outside the set before the set's own best one is reached, and the caller
concludes "no match" while a match existed. `_dense_retrieve_within` constrains
the KNN query itself, so the answer stops depending on how deep the set's rows
happen to sit globally.

Runs against the REAL sqlite-vec C extension (tests/conftest.py preloads it
before any module-level stub can win). Vectors are dim-8 synthetics: the tests
assert on ranking mechanics, not on embedding quality.
"""
from __future__ import annotations

import io
import math
import sqlite3
from contextlib import redirect_stderr

import pytest
import sqlite_vec

if not isinstance(sqlite_vec.serialize_float32([0.5]), bytes | bytearray):
    # A stubbed sqlite_vec (identity `serialize_float32`, no-op `load`) cannot
    # create a vec0 table; skip rather than fail with `no such module: vec0`.
    pytest.skip("sqlite_vec real C extension not available", allow_module_level=True)

from daecore.retrieval import searcher as searcher_mod
from daecore.retrieval.searcher import SemanticSearcher

DIM = 8
CORPUS = 5000
BATCH = searcher_mod._FETCH_ROWS_BATCH
_ANGLE_FLOOR = 0.05


def _vector(seed: int) -> list[float]:
    """Deterministic unit vector whose angle to `_query()` grows with `seed`.

    Sweeping one angle across a plane gives a strictly monotone cosine order,
    so a row's global rank is exactly its seed. That is what lets a test place
    a target at a chosen GLOBAL rank and then ask a scoped question about it.
    """
    angle = _ANGLE_FLOOR + (seed / (CORPUS + 1)) * (math.pi / 2 - _ANGLE_FLOOR)
    return [math.cos(angle), math.sin(angle)] + [0.0] * (DIM - 2)


def _query() -> list[float]:
    return [1.0] + [0.0] * (DIM - 1)


def _corpus_conn(zero_vector_rowid: int | None = None) -> sqlite3.Connection:
    conn = sqlite3.connect(":memory:")
    conn.enable_load_extension(True)
    sqlite_vec.load(conn)
    conn.enable_load_extension(False)
    conn.row_factory = sqlite3.Row
    conn.execute(
        f"CREATE VIRTUAL TABLE vec_chunks USING vec0("
        f"embedding float[{DIM}] distance_metric=cosine)"
    )
    conn.execute("CREATE TABLE chunks(id TEXT)")
    conn.executemany(
        "INSERT INTO vec_chunks(rowid, embedding) VALUES (?, ?)",
        [
            (
                seed,
                sqlite_vec.serialize_float32(
                    [0.0] * DIM if seed == zero_vector_rowid else _vector(seed)
                ),
            )
            for seed in range(1, CORPUS + 1)
        ],
    )
    conn.executemany(
        "INSERT INTO chunks(rowid, id) VALUES (?, ?)",
        [(seed, f"c{seed}") for seed in range(1, CORPUS + 1)],
    )
    conn.commit()
    return conn


def _searcher(conn: sqlite3.Connection) -> SemanticSearcher:
    """A searcher over `conn` with no drift verdict.

    `__new__` deliberately: a dim-8 fixture would fail the real `__init__`'s
    drift check against the configured embedder's dim, which suppresses the
    dense lane entirely and would mask whatever these tests assert.
    """
    instance = SemanticSearcher.__new__(SemanticSearcher)
    instance.conn = conn
    instance._drift = None
    return instance


@pytest.fixture
def corpus_searcher():
    conn = _corpus_conn()
    try:
        yield _searcher(conn)
    finally:
        conn.close()


# --- the regression --------------------------------------------------------

def test_deep_set_member_is_found_where_a_global_window_could_not(corpus_searcher):
    """The exact shape the near-duplicate gate hits on a corpus-dominated index."""
    members = [4600, 4700, 4800]

    # What the old depth-equals-set-size formulation saw: a GLOBAL ranking cut
    # to the set's size contains none of the set's rows at all.
    global_window = corpus_searcher._dense_retrieve(_query(), top_n=len(members))
    assert not {rowid for rowid, _ in global_window} & set(members)

    scoped = corpus_searcher._dense_retrieve_within(_query(), members, top_n=1)

    assert [rowid for rowid, _ in scoped] == [4600], "the set's nearest member"


def test_scoped_ranking_is_the_true_in_set_order(corpus_searcher):
    """Full depth returns every member, ranked, and nothing else."""
    members = [4800, 12, 4600, 900, 4700]

    scoped = corpus_searcher._dense_retrieve_within(_query(), members)

    assert [rowid for rowid, _ in scoped] == sorted(members), "monotone fixture"
    scores = [score for _, score in scoped]
    assert scores == sorted(scores, reverse=True)


def test_scores_match_the_global_ranking_for_the_same_rows(corpus_searcher):
    """Scoping changes WHICH rows are ranked, never what a row scores."""
    members = [3, 2500, 4900]
    globally = dict(corpus_searcher._dense_retrieve(_query(), top_n=CORPUS))

    scoped = corpus_searcher._dense_retrieve_within(_query(), members)

    assert all(score == pytest.approx(globally[rowid]) for rowid, score in scoped)


def test_rows_outside_the_set_never_surface(corpus_searcher):
    """Rank 1 globally must not appear in a set that excludes it."""
    scoped = corpus_searcher._dense_retrieve_within(_query(), [4000, 4001])

    assert {rowid for rowid, _ in scoped} == {4000, 4001}


# --- batching over the SQL parameter limit ---------------------------------

def test_set_larger_than_the_parameter_batch_still_ranks_as_one_set(corpus_searcher):
    """One SQL parameter per rowid: a big set spans statements, not rankings.

    The best member is placed INSIDE the second batch, so a per-batch answer
    that never merged would return the first batch's best instead.
    """
    members = [*range(3000, 3000 + BATCH), 7, *range(4000, 4300)]
    assert len(members) > BATCH
    assert members.index(7) >= BATCH, "the true best sits past the first batch"

    scoped = corpus_searcher._dense_retrieve_within(_query(), members, top_n=1)

    assert [rowid for rowid, _ in scoped] == [7]


def test_batched_set_returns_every_member_exactly_once(corpus_searcher):
    """Batching must not resegment, drop, or duplicate the set."""
    members = list(range(1, 2 * BATCH + 1))

    scoped = corpus_searcher._dense_retrieve_within(_query(), members)

    assert [rowid for rowid, _ in scoped] == members, "monotone fixture order"


def test_duplicate_rowids_do_not_duplicate_results(corpus_searcher):
    scoped = corpus_searcher._dense_retrieve_within(_query(), [55, 55, 12, 55])

    assert [rowid for rowid, _ in scoped] == [12, 55]


# --- the single-rowid lane -------------------------------------------------

def test_a_single_member_set_is_ranked(corpus_searcher):
    """One memory row in the workspace is the smallest real set, not an edge."""
    scoped = corpus_searcher._dense_retrieve_within(_query(), [4000])

    assert [rowid for rowid, _ in scoped] == [4000]
    globally = dict(corpus_searcher._dense_retrieve(_query(), top_n=CORPUS))
    assert scoped[0][1] == pytest.approx(globally[4000])


def test_a_set_of_repeats_of_one_rowid_is_ranked(corpus_searcher):
    """Collapsing duplicates must not leave a single-value IN list behind."""
    scoped = corpus_searcher._dense_retrieve_within(_query(), [4000, 4000, 4000])

    assert [rowid for rowid, _ in scoped] == [4000]


def test_a_single_missing_rowid_returns_empty(corpus_searcher):
    assert corpus_searcher._dense_retrieve_within(_query(), [CORPUS + 10]) == []


def test_a_single_zero_vector_member_is_excluded():
    """NULL distance is not a similarity, on the point-lookup lane either."""
    conn = _corpus_conn(zero_vector_rowid=4000)
    try:
        assert _searcher(conn)._dense_retrieve_within(_query(), [4000]) == []
    finally:
        conn.close()


def test_a_single_non_finite_distance_never_becomes_a_perfect_match():
    """A clamped NaN reads as similarity 1.0 -- the worst possible answer here.

    The near-duplicate gate compares this value against a ~0.93 bar, and a
    one-memory-row workspace always takes the point-lookup lane, so a NaN
    admitted there would suppress every legitimate write against that row.
    The extension emits NULL today; the bound holds if that ever changes.
    """
    class _Connection:
        def execute(self, sql, _params):
            assert '3.4028235e38' in sql, 'the finite bound must be in the SQL'
            return _Result()

    class _Result:
        def fetchall(self):
            return [{"rowid": 1, "dense_distance": float("nan")}]

    instance = SemanticSearcher.__new__(SemanticSearcher)
    instance.conn = _Connection()
    instance._drift = None

    scoped = instance._dense_retrieve_within(_query(), [1])

    assert scoped == [], 'a non-finite distance is absent, not an exact match'


def test_a_trailing_single_rowid_batch_is_ranked(corpus_searcher):
    """Batching can produce a one-rowid tail; it must not vanish silently."""
    members = [*range(2000, 2000 + BATCH), 9]
    assert len(members) % BATCH == 1, "the last batch holds exactly one rowid"

    scoped = corpus_searcher._dense_retrieve_within(_query(), members, top_n=1)

    assert [rowid for rowid, _ in scoped] == [9]


def test_knn_form_cannot_serve_a_single_rowid_constraint(corpus_searcher):
    """The extension behaviour the single-rowid lane exists for.

    SQLite rewrites `IN (<one value>)` to `rowid = ?`, and sqlite-vec answers
    an equality-constrained KNN query with no rows — silently, which is why
    the scoped ranking cannot be one uniform statement.
    """
    query = sqlite_vec.serialize_float32(_query())
    knn_sql = (
        "SELECT rowid FROM vec_chunks WHERE embedding MATCH ? AND k = ? "
        "AND rowid IN ({}) ORDER BY distance"
    )

    assert corpus_searcher.conn.execute(
        knn_sql.format("?"), (query, 1, 4000),
    ).fetchall() == []
    assert [
        row["rowid"] for row in corpus_searcher.conn.execute(
            knn_sql.format("?,?"), (query, 1, 4000, 4001),
        )
    ] == [4000], "two rowids take the working KNN path"


# --- a scoped query is not a truncated global pool -------------------------

def test_scoped_query_never_records_a_global_truncation_verdict(
    corpus_searcher, monkeypatch,
):
    """`dense_pool_truncated` states the GLOBAL pool was served short.

    A scoped ranking asks a different question and answers it completely, so
    claiming a truncated pool would misreport a complete result -- and would
    then propagate to every MCP response that renders the verdict.
    """
    monkeypatch.setenv("DAECORE_DENSE_EXACT_MAX_ROWS", "10")
    members = list(range(1, 2 * BATCH + 1))

    stderr = io.StringIO()
    with redirect_stderr(stderr):
        scoped = corpus_searcher._dense_retrieve_within(_query(), members)

    assert len(scoped) == len(members)
    assert corpus_searcher.dense_degradation is None
    assert searcher_mod.DENSE_POOL_TRUNCATED not in stderr.getvalue()


def test_a_prior_global_truncation_is_left_untouched(corpus_searcher, monkeypatch):
    """The scoped path must not clear another query's verdict either."""
    monkeypatch.setenv("DAECORE_DENSE_EXACT_MAX_ROWS", "10")
    with redirect_stderr(io.StringIO()):
        corpus_searcher._dense_retrieve(_query(), top_n=CORPUS)
        assert corpus_searcher.dense_degradation is not None

        corpus_searcher._dense_retrieve_within(_query(), [4000, 4001])

    assert corpus_searcher.dense_degradation.code == searcher_mod.DENSE_POOL_TRUNCATED


# --- degraded and empty inputs ---------------------------------------------

def test_empty_set_returns_empty(corpus_searcher):
    assert corpus_searcher._dense_retrieve_within(_query(), []) == []
    assert corpus_searcher._dense_retrieve_within(_query(), set()) == []


def test_non_positive_depth_returns_empty(corpus_searcher):
    assert corpus_searcher._dense_retrieve_within(_query(), [1, 2], top_n=0) == []


def test_missing_query_vector_returns_empty(corpus_searcher):
    """No embedding means the embedder is unavailable -- lexical lane only."""
    assert corpus_searcher._dense_retrieve_within(None, [1, 2]) == []


def test_no_connection_returns_empty():
    instance = SemanticSearcher.__new__(SemanticSearcher)
    instance.conn = None
    instance._drift = None

    assert instance._dense_retrieve_within(_query(), [1, 2]) == []


def test_drift_suppressed_dense_lane_returns_empty(corpus_searcher):
    """A wrong-shape / mismatched-vector verdict suppresses dense everywhere."""
    class _Drift:
        dense_usable = False

    corpus_searcher._drift = _Drift()

    assert corpus_searcher._dense_retrieve_within(_query(), [1, 2]) == []


def test_zero_vector_member_is_excluded_not_ranked_first():
    """sqlite-vec scores a zero vector NULL and SQLite sorts NULL first."""
    conn = _corpus_conn(zero_vector_rowid=4000)
    try:
        scoped = _searcher(conn)._dense_retrieve_within(_query(), [4000, 4001])
    finally:
        conn.close()

    assert [rowid for rowid, _ in scoped] == [4001]


def test_schema_shape_fault_abandons_the_whole_ranking():
    """Half a ranking reads as a genuine in-set order, so it must not return."""
    class _Connection:
        def __init__(self):
            self.calls = 0

        def execute(self, _sql, _params):
            self.calls += 1
            if self.calls > 1:
                raise sqlite3.OperationalError("no such column: embedding")
            return _Result()

    class _Result:
        def fetchall(self):
            return [{"rowid": rowid, "distance": 0.25} for rowid in range(1, 51)]

    instance = SemanticSearcher.__new__(SemanticSearcher)
    instance.conn = _Connection()
    instance._drift = None

    stderr = io.StringIO()
    with redirect_stderr(stderr):
        scoped = instance._dense_retrieve_within(_query(), list(range(1, BATCH + 51)))

    assert scoped == []
    assert instance.conn.calls == 2
    assert "index degraded" in stderr.getvalue()


def test_other_database_errors_propagate():
    """Only the missing-column shape is contained; the rest must surface."""
    class _Connection:
        def execute(self, _sql, _params):
            raise sqlite3.OperationalError("database is locked")

    instance = SemanticSearcher.__new__(SemanticSearcher)
    instance.conn = _Connection()
    instance._drift = None

    with pytest.raises(sqlite3.OperationalError, match="database is locked"):
        instance._dense_retrieve_within(_query(), [1, 2])


# --- guards on the mechanism itself ---------------------------------------

def test_batch_size_keeps_k_under_the_extension_knn_cap():
    """`k` is bounded by the batch, so the scoped path cannot exceed the cap."""
    assert BATCH <= searcher_mod._SQLITE_VEC_KNN_LIMIT


def test_rowid_constraint_is_applied_before_k(corpus_searcher):
    """The mechanism the scoped ranking rests on, pinned against the extension.

    If `k` selected globally and `rowid IN (...)` filtered afterwards, asking
    for one row out of a deep set would return nothing at all.
    """
    query = sqlite_vec.serialize_float32(_query())
    rows = corpus_searcher.conn.execute(
        "SELECT rowid FROM vec_chunks WHERE embedding MATCH ? AND k = ? "
        "AND rowid IN (?, ?) ORDER BY distance",
        (query, 1, 4600, 4700),
    ).fetchall()

    assert [row["rowid"] for row in rows] == [4600]
