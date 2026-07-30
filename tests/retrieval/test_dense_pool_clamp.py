"""Dense pools wider than sqlite-vec's KNN cap must stay complete and honest.

sqlite-vec refuses `k > 4096`, so the dense lane used to clamp any wider pool
request to the cap. Every full-corpus pool consumer post-filters (source,
facet, workspace, channel membership) AFTER the dense lane, so a matching row
ranked past the cap disappeared with no signal at all — the exact silent
filtered-recall loss these tests forbid.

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
CAP = searcher_mod._SQLITE_VEC_KNN_LIMIT
_ANGLE_FLOOR = 0.05


def _vector(seed: int) -> list[float]:
    """Deterministic unit vector whose angle to `_query()` grows with `seed`.

    Sweeping one angle across a plane gives a strictly monotone cosine order,
    so a row's rank is exactly its seed — which is what lets a test place a
    target at a chosen rank without sorting anything first. The sweep starts
    off-axis because cos is flat at 0: adjacent seeds there differ by less
    than float32 can represent near 1.0, and tied rows would make the rank
    assertions depend on how each query form happens to break ties.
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
    rows = []
    for seed in range(1, CORPUS + 1):
        vector = [0.0] * DIM if seed == zero_vector_rowid else _vector(seed)
        rows.append((seed, sqlite_vec.serialize_float32(vector)))
    conn.executemany("INSERT INTO vec_chunks(rowid, embedding) VALUES (?, ?)", rows)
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

def test_filtered_target_past_the_knn_cap_is_retrieved(corpus_searcher):
    """A row a filter admits, ranked past the cap, must survive the dense lane."""
    target = CAP + 500
    assert target <= CORPUS

    pairs = corpus_searcher._dense_retrieve(_query(), top_n=CORPUS)

    assert len(pairs) == CORPUS, "the full-corpus pool must not be clamped"
    rowids = [rowid for rowid, _ in pairs]
    assert rowids.index(target) == target - 1, "monotone fixture rank"
    # The post-dense structural filter `hybrid_search` / `fused_channel_search`
    # apply. Under the clamp this returned [] with no signal.
    survivors = corpus_searcher._filter_pairs_by_allowed(pairs, {target})
    assert [rowid for rowid, _ in survivors] == [target]
    assert corpus_searcher.dense_degradation is None


def test_ranking_is_exact_and_complete_past_the_cap(corpus_searcher):
    """The widened pool is the true cosine order, not a padded approximation."""
    pairs = corpus_searcher._dense_retrieve(_query(), top_n=CORPUS)

    scores = [score for _, score in pairs]
    assert scores == sorted(scores, reverse=True)
    assert len({rowid for rowid, _ in pairs}) == CORPUS
    assert all(-1.0 <= score <= 1.0 for score in scores)


def test_exact_scan_agrees_with_the_knn_operator_on_their_shared_head(corpus_searcher):
    """Widening changes only depth: the head is the same rows, same scores."""
    knn = corpus_searcher._dense_retrieve(_query(), top_n=CAP)
    scan = corpus_searcher._dense_retrieve(_query(), top_n=CORPUS)[:CAP]

    assert {rowid for rowid, _ in knn} == {rowid for rowid, _ in scan}
    knn_scores = dict(knn)
    assert all(knn_scores[rowid] == pytest.approx(score) for rowid, score in scan)


# --- the fast path is untouched -------------------------------------------

@pytest.mark.parametrize("top_n", [1, 20, CAP])
def test_pool_within_the_cap_still_uses_the_knn_operator(top_n):
    """Characterization: at or below the cap the emitted SQL is the old query."""
    class _Connection:
        def __init__(self):
            self.sql = ""
            self.params = None

        def execute(self, sql, params):
            self.sql = sql
            self.params = params
            return _Result()

    class _Result:
        def fetchall(self):
            return [{"rowid": 1, "distance": 0.25}]

    connection = _Connection()
    instance = SemanticSearcher.__new__(SemanticSearcher)
    instance.conn = connection
    instance._drift = None

    pairs = instance._dense_retrieve([1.0], top_n=top_n)

    assert pairs == [(1, 0.75)]
    assert "MATCH" in connection.sql
    assert "k = ?" in connection.sql
    assert "distance < 3.4028235e38" in connection.sql
    assert "vec_distance_cosine" not in connection.sql
    assert connection.params[1] == top_n, "k must be the caller's depth, unclamped"
    assert instance.dense_degradation is None


def test_small_pool_results_are_identical_to_the_exact_ranking(corpus_searcher):
    """The cheap KNN path and the exact scan agree on a small pool."""
    knn = corpus_searcher._dense_retrieve(_query(), top_n=50)
    exact = corpus_searcher._dense_retrieve(_query(), top_n=CORPUS)[:50]

    assert [rowid for rowid, _ in knn] == [rowid for rowid, _ in exact]
    assert [score for _, score in knn] == pytest.approx([s for _, s in exact])


def test_zero_vector_does_not_take_the_head_of_a_widened_pool():
    """sqlite-vec scores a zero vector NULL and SQLite sorts NULL first."""
    conn = _corpus_conn(zero_vector_rowid=1)
    try:
        pairs = _searcher(conn)._dense_retrieve(_query(), top_n=CORPUS)
    finally:
        conn.close()

    assert pairs[0][0] == 2, "the NULL-scored row must not rank first"
    assert 1 not in {rowid for rowid, _ in pairs}
    assert len(pairs) == CORPUS - 1


def test_non_finite_distances_never_become_matches():
    """A non-finite distance must be dropped BEFORE the similarity clamp.

    The clamp turns -inf into 1.0 — a perfect match at rank 1 — and the
    exact-scan SQL carries no finite upper bound (NULLS LAST relocates only
    NULL), so the filter has to live centrally in `_dense_pairs`.
    """
    rows = [
        {"rowid": 7, "dense_distance": float("-inf")},
        {"rowid": 8, "dense_distance": float("nan")},
        {"rowid": 9, "dense_distance": float("inf")},
        {"rowid": 10, "dense_distance": None},
        {"rowid": 11, "dense_distance": 0.25},
    ]

    assert searcher_mod._dense_pairs(rows, "dense_distance") == [(11, 0.75)]


def test_exact_scan_drops_a_corrupted_vectors_infinite_distance():
    """Through `_dense_retrieve`'s exact-scan branch: the corrupted row sorts
    first in SQL and would displace the genuine best hit as a fake 1.0."""
    class _Result:
        def __init__(self, rows=None):
            self._rows = rows or []

        def fetchall(self):
            return self._rows

        def fetchone(self):
            return {"n": 3}  # the corpus-size read behind `chunk_count`

    class _Connection:
        def execute(self, sql, params=()):
            if "vec_distance_cosine" in sql:
                return _Result(rows=[
                    {"rowid": 3, "dense_distance": float("-inf")},
                    {"rowid": 1, "dense_distance": 0.25},
                    {"rowid": 2, "dense_distance": 0.5},
                ])
            return _Result()

    instance = SemanticSearcher.__new__(SemanticSearcher)
    instance.conn = _Connection()
    instance._drift = None

    pairs = instance._dense_retrieve([1.0], top_n=CAP + 1)

    assert pairs == [(1, 0.75), (2, 0.5)]
    assert instance.dense_degradation is None


def test_shared_rank_basis_is_bounded_while_channel_access_stays_deep():
    """The shared fused ORDER key is bounded; candidate ACCESS is not.

    A structurally filtered channel must still reach rows arbitrarily deep in
    the corpus-length lanes, but the shared hybrid-rank basis those lanes
    also feed is a fallback comparison key — fusing corpus-length lists per
    variant grew the hottest serving path's cost with every refresh while
    buying no ordering anyone reads at that depth.
    """
    deep = searcher_mod._SHARED_RANK_BASIS_DEPTH + 500
    instance = SemanticSearcher.__new__(SemanticSearcher)
    instance.conn = object()
    instance._query_definitely_misses = lambda _q: False
    instance._dense_retrieve = lambda _emb, top_n: [
        (rid, 1.0 - rid * 1e-6) for rid in range(1, deep + 1)
    ]
    instance._bm25_retrieve_scored = lambda _q, top_n: []

    rankings, shared, dense_scores, _pd, _pb = instance._generate_candidates(
        "q", "emb",
        channel_rowids={"corpus": {deep}},  # only the DEEPEST row is admitted
        retrieval_top_n=deep,
        top_n=5,
        rrf_k=60,
        fusion="rrf",
        alpha=0.6,
        query_variants=[("q", "emb")],
    )

    assert len(shared[0]) == searcher_mod._SHARED_RANK_BASIS_DEPTH
    assert rankings["corpus"] == [[deep]], "access must survive the basis bound"
    assert deep in dense_scores, "the cosine fallback key stays corpus-wide"


# --- the residual ceiling is loud -----------------------------------------

def test_corpus_past_the_exact_scan_bound_truncates_loudly(corpus_searcher, monkeypatch):
    """Past the viability bound the lane truncates — but says so, typed."""
    monkeypatch.setenv("DAECORE_DENSE_EXACT_MAX_ROWS", "100")

    stderr = io.StringIO()
    with redirect_stderr(stderr):
        pairs = corpus_searcher._dense_retrieve(_query(), top_n=CORPUS)

    assert len(pairs) == CAP
    degradation = corpus_searcher.dense_degradation
    assert degradation is not None
    assert degradation.code == searcher_mod.DENSE_POOL_TRUNCATED
    assert (degradation.requested, degradation.served, degradation.corpus) == (
        CORPUS, CAP, CORPUS,
    )
    assert "DAECORE_DENSE_EXACT_MAX_ROWS=100" in degradation.reason
    assert searcher_mod.DENSE_POOL_TRUNCATED in stderr.getvalue()


def test_truncation_is_announced_once_but_the_record_stays_current(
    corpus_searcher, monkeypatch,
):
    """A permanently-oversized corpus must not print on every single query."""
    monkeypatch.setenv("DAECORE_DENSE_EXACT_MAX_ROWS", "100")

    stderr = io.StringIO()
    with redirect_stderr(stderr):
        corpus_searcher._dense_retrieve(_query(), top_n=CORPUS)
        corpus_searcher._dense_retrieve(_query(), top_n=CAP + 1)

    assert stderr.getvalue().count(searcher_mod.DENSE_POOL_TRUNCATED) == 1
    assert corpus_searcher.dense_degradation.requested == CAP + 1


def test_silenced_announcement_still_leaves_the_record_for_its_renderer(
    corpus_searcher, monkeypatch,
):
    """`announce_drift=False` moves the report, it must not remove it.

    The CLI opts out of the searcher's own stderr line so it can render the
    degradation through its own reporter; the record has to survive for that.
    """
    monkeypatch.setenv("DAECORE_DENSE_EXACT_MAX_ROWS", "100")
    corpus_searcher._announce_drift = False

    stderr = io.StringIO()
    with redirect_stderr(stderr):
        corpus_searcher._dense_retrieve(_query(), top_n=CORPUS)

    assert stderr.getvalue() == ""
    assert corpus_searcher.dense_degradation.code == searcher_mod.DENSE_POOL_TRUNCATED


def test_unbounded_setting_scans_a_corpus_of_any_size(corpus_searcher, monkeypatch):
    monkeypatch.setenv("DAECORE_DENSE_EXACT_MAX_ROWS", "0")

    pairs = corpus_searcher._dense_retrieve(_query(), top_n=CORPUS)

    assert len(pairs) == CORPUS
    assert corpus_searcher.dense_degradation is None


def test_negative_ceiling_fails_closed_to_the_registered_default(
    corpus_searcher, monkeypatch,
):
    """Invalid config must not remove the bound it meant to adjust.

    A negative value used to normalize to 0 — the explicit no-bound sentinel —
    so a typo'd override silently removed the latency guard entirely. Now it
    falls back to the registered default (patched small here so the 5k-row
    fixture sits past it and the decline is observable).
    """
    import dataclasses

    from daecore import envconf

    monkeypatch.setenv("DAECORE_DENSE_EXACT_MAX_ROWS", "-1")
    patched = dict(envconf.REGISTRY)
    patched["DAECORE_DENSE_EXACT_MAX_ROWS"] = dataclasses.replace(
        envconf.REGISTRY["DAECORE_DENSE_EXACT_MAX_ROWS"], default=100,
    )
    monkeypatch.setattr(envconf, "REGISTRY", patched)

    stderr = io.StringIO()
    with redirect_stderr(stderr):
        pairs = corpus_searcher._dense_retrieve(_query(), top_n=CORPUS)

    # Declined by the (defaulted) bound -> clamped KNN fallback, loudly.
    assert len(pairs) == CAP
    degradation = corpus_searcher.dense_degradation
    assert degradation is not None
    assert degradation.code == searcher_mod.DENSE_POOL_TRUNCATED


def test_non_numeric_ceiling_falls_back_instead_of_raising(
    corpus_searcher, monkeypatch,
):
    """`DAECORE_DENSE_EXACT_MAX_ROWS=32k` raises inside envconf's int
    coercion — before the isinstance guard could see it — and an uncaught
    raise takes every corpus-deep recall down. It must read as the
    registered default instead, exactly as the env-var help promises."""
    monkeypatch.setenv("DAECORE_DENSE_EXACT_MAX_ROWS", "32k")

    pairs = corpus_searcher._dense_retrieve(_query(), top_n=CORPUS)

    # 5k corpus under the 32k default: the exact scan is served in full.
    assert len(pairs) == CORPUS
    assert corpus_searcher.dense_degradation is None


def test_entry_points_reset_the_prior_querys_truncation_record():
    """A post-retrieval read must describe THIS query's pool.

    A record left by an earlier query — the transient locked-index scan
    failure especially — must not mark every later recall truncated for the
    life of the served generation.
    """
    def _stale_record():
        return searcher_mod.DenseDegradation(
            code=searcher_mod.DENSE_POOL_TRUNCATED,
            reason="exact scan failed (OperationalError: database is locked)",
            requested=CORPUS, served=CAP, corpus=CORPUS,
        )

    instance = SemanticSearcher.__new__(SemanticSearcher)
    instance.conn = None
    instance._drift = None

    instance._dense_degradation = _stale_record()
    instance.search([1.0])
    assert instance.dense_degradation is None

    instance._dense_degradation = _stale_record()
    instance.hybrid_search("q", [1.0])
    assert instance.dense_degradation is None


def test_scan_failure_falls_back_to_the_knn_operator_loudly():
    """An extension that cannot run the scan degrades loudly, never silently."""
    class _Connection:
        def __init__(self):
            self.sql = ""

        def execute(self, sql, params=()):
            if "vec_distance_cosine" in sql:
                raise sqlite3.OperationalError("no such function: vec_distance_cosine")
            self.sql = sql
            return _Result()

    class _Result:
        def fetchall(self):
            return [{"rowid": 7, "distance": 0.25}]

        def fetchone(self):
            return {"n": CORPUS}  # the corpus-size read behind `chunk_count`

    instance = SemanticSearcher.__new__(SemanticSearcher)
    instance.conn = _Connection()
    instance._drift = None

    stderr = io.StringIO()
    with redirect_stderr(stderr):
        pairs = instance._dense_retrieve([1.0], top_n=CORPUS)

    assert pairs == [(7, 0.75)]
    assert "MATCH" in instance.conn.sql
    degradation = instance.dense_degradation
    assert degradation.code == searcher_mod.DENSE_POOL_TRUNCATED
    assert "no such function" in degradation.reason
    assert searcher_mod.DENSE_POOL_TRUNCATED in stderr.getvalue()


def test_dense_degradation_is_thread_local_on_the_shared_searcher():
    """Concurrent tool calls share one singleton searcher; one query's
    entry-point reset must not erase another query's truncation record
    between its write and its post-retrieval read — and a record must not
    leak onto a query whose own pool fit."""
    import threading

    instance = SemanticSearcher.__new__(SemanticSearcher)
    record = searcher_mod.DenseDegradation(
        code=searcher_mod.DENSE_POOL_TRUNCATED, reason="this thread's query",
        requested=10, served=5, corpus=10,
    )
    instance._dense_degradation = record

    other_thread: dict[str, object] = {}

    def _concurrent_query():
        other_thread['saw'] = instance.dense_degradation
        instance._dense_degradation = None  # its own entry-point reset

    worker = threading.Thread(target=_concurrent_query)
    worker.start()
    worker.join()

    assert other_thread['saw'] is None, 'no leak onto the concurrent query'
    assert instance.dense_degradation is record, 'reset must not cross threads'


def test_reload_clears_a_stale_truncation_verdict(tmp_path):
    """The verdict is about one generation's corpus size, not the searcher."""
    instance = SemanticSearcher.__new__(SemanticSearcher)
    instance.db_path = str(tmp_path / "missing-index.db")
    instance.conn = None
    instance._drift = None
    instance._dense_degradation = searcher_mod.DenseDegradation(
        code=searcher_mod.DENSE_POOL_TRUNCATED, reason="stale",
        requested=CORPUS, served=CAP, corpus=CORPUS,
    )
    instance._dense_truncation_noted = True

    instance.reload()

    assert instance.dense_degradation is None
    assert instance._dense_truncation_noted is False


# --- guards on the mechanism itself ---------------------------------------

def test_knn_cap_matches_what_the_extension_actually_enforces(corpus_searcher):
    """Pin the constant to the extension, so a raised cap is a visible change."""
    query = sqlite_vec.serialize_float32(_query())
    knn_sql = (
        "SELECT rowid, distance FROM vec_chunks "
        "WHERE embedding MATCH ? AND k = ? ORDER BY distance"
    )

    assert len(corpus_searcher.conn.execute(knn_sql, (query, CAP)).fetchall()) == CAP
    with pytest.raises(sqlite3.OperationalError, match="k value in knn query too large"):
        corpus_searcher.conn.execute(knn_sql, (query, CAP + 1)).fetchall()


def test_corpus_sized_row_hydration_survives_the_sql_parameter_limit(corpus_searcher):
    """Widening the pool put corpus-sized rowid lists on the hydration path.

    One SQL parameter per rowid overruns SQLITE_MAX_VARIABLE_NUMBER on a large
    corpus, which raises rather than returning rows — the ranking paths that
    consume a full dense order would fail outright.
    """
    rowids = list(range(1, CORPUS + 1))

    rows = corpus_searcher._fetch_rows(rowids)

    assert [int(row["rowid"]) for row in rows] == rowids
    assert len(rowids) > searcher_mod._FETCH_ROWS_BATCH


def test_row_hydration_keeps_requested_order_across_batches(corpus_searcher):
    """Batching must not resegment, dedupe, or drop the caller's order."""
    requested = [1200, 3, 4500, 900, 901, 2, 4999, 3]

    rows = corpus_searcher._fetch_rows(requested)

    assert [int(row["rowid"]) for row in rows] == requested
    assert corpus_searcher._fetch_rows([CORPUS + 10]) == []


def test_row_hydration_abandons_everything_on_a_late_schema_degrade():
    """Half a row set reads as a short ranking — so it must not be returned."""
    class _Connection:
        def __init__(self):
            self.calls = 0

        def execute(self, _sql, _params):
            self.calls += 1
            if self.calls > 1:
                raise sqlite3.OperationalError("no such column: origin_subtype")
            return _Result()

    class _Result:
        def fetchall(self):
            return [{"rowid": rowid} for rowid in range(1, 51)]

    instance = SemanticSearcher.__new__(SemanticSearcher)
    instance.conn = _Connection()

    stderr = io.StringIO()
    with redirect_stderr(stderr):
        rows = instance._fetch_rows(list(range(1, searcher_mod._FETCH_ROWS_BATCH + 51)))

    assert rows == []
    assert instance.conn.calls == 2
    assert "index degraded" in stderr.getvalue()


def test_exact_scan_bound_is_registered():
    """An unregistered DAECORE_* var raises in `get` and trips the doctor."""
    from daecore import envconf

    assert envconf.REGISTRY["DAECORE_DENSE_EXACT_MAX_ROWS"].type_ is int
    # ~13us/row x up to 4 scans per query (2 variants x 2 lanes): 50k bounds
    # worst-case dense time to ~2.6s inside the 5s p95 operation budget.
    # Raising this is a latency decision, not a tweak.
    assert envconf.get("DAECORE_DENSE_EXACT_MAX_ROWS") == 50_000
