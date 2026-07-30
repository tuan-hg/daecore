"""The workspace reorder decides on two columns, so it must read two columns.

`_scope_reorder` classifies EVERY candidate rowid the fused/paraphrase paths
hand it -- up to the whole corpus, because those paths pass the full filtered
dense order with no cut -- but the only thing it reads off a row is the pair
`_row_is_local` inspects. Hydrating full rows for that carries `content` for
the entire pool to answer a two-column question; the rows that survive are
hydrated in full afterwards, from the bounded working window.

The change must be invisible in the output, so these tests are differential:
the pre-change classification (full `_fetch_rows` hydration) is replayed
inline as an oracle and the live path must agree with it exactly -- same rows,
same order -- across the postures that make the reorder do anything.

Runs against the REAL sqlite-vec C extension (tests/conftest.py preloads it).
"""
from __future__ import annotations

import io
import sqlite3
from contextlib import redirect_stderr

import pytest

from daecore.retrieval import searcher as searcher_mod
from daecore.retrieval.searcher import SemanticSearcher

BATCH = searcher_mod._FETCH_ROWS_BATCH
LOCAL = 'ws-local'
FOREIGN = 'ws-foreign'


def _conn(rows):
    """`rows` is [(rowid, memory_id, workspace_id)]; content is deliberately fat."""
    conn = sqlite3.connect(":memory:")
    conn.row_factory = sqlite3.Row
    conn.execute(
        "CREATE TABLE chunks("
        "id TEXT, content TEXT, source TEXT, memory_id TEXT, workspace_id TEXT)"
    )
    conn.executemany(
        "INSERT INTO chunks(rowid, id, content, source, memory_id, workspace_id) "
        "VALUES (?, ?, ?, 'docs', ?, ?)",
        [
            (rowid, f"c{rowid}", f"body {rowid} " * 40, memory_id, workspace_id)
            for rowid, memory_id, workspace_id in rows
        ],
    )
    conn.commit()
    return conn


def _searcher(conn, *, early_exit=0.30):
    instance = SemanticSearcher.__new__(SemanticSearcher)
    instance.conn = conn
    instance._drift = None
    instance._early_exit_threshold = early_exit
    return instance


def _oracle_reorder(searcher, rowids, dense_score_by_rowid, *,
                    local_workspace_ids, foreign_floor):
    """`_scope_reorder`'s pre-change body, over FULL hydrated rows.

    Kept verbatim in structure so any divergence is attributable to the
    projection change and nothing else.
    """
    from daecore import envconf

    resolved_floor = searcher._resolved_foreign_floor(foreign_floor)
    if not local_workspace_ids and resolved_floor is None:
        return rowids
    n = len(rowids)
    if n == 0:
        return rowids
    rows_by_id = {int(r['rowid']): r for r in searcher._fetch_rows(list(rowids))}
    boost = float(envconf.get('DAECORE_RECALL_LOCAL_BOOST'))
    scored = []
    for index, rid in enumerate(rowids):
        rid = int(rid)
        pseudo = (n - index) / n
        row = rows_by_id.get(rid)
        klass = (
            searcher._row_is_local(row, local_workspace_ids)
            if row is not None else 'null'
        )
        if klass == 'foreign' and resolved_floor is not None:
            score = dense_score_by_rowid.get(rid)
            if score is None or score < resolved_floor:
                continue
        if klass == 'local':
            pseudo += boost
        scored.append((-pseudo, index, rid))
    scored.sort()
    return [rid for _neg, _idx, rid in scored]


def _mixed_pool(size):
    """A pool cycling local / foreign / null-workspace corpus and memory rows."""
    rows = []
    for rowid in range(1, size + 1):
        bucket = rowid % 4
        if bucket == 0:
            rows.append((rowid, f"mem_{rowid}", None))
        elif bucket == 1:
            rows.append((rowid, None, LOCAL))
        elif bucket == 2:
            rows.append((rowid, None, FOREIGN))
        else:
            rows.append((rowid, None, None))
    return rows


def _scores(size):
    """Dense scores straddling the foreign floor, plus unscored (BM25-only) rows."""
    return {
        rowid: None if rowid % 7 == 0 else (rowid % 10) / 10.0
        for rowid in range(1, size + 1)
        if rowid % 5 != 0
    }


@pytest.fixture
def pool():
    rows = _mixed_pool(300)
    conn = _conn(rows)
    try:
        yield _searcher(conn), [rowid for rowid, _m, _w in rows]
    finally:
        conn.close()


# --- differential equivalence ----------------------------------------------

@pytest.mark.parametrize(
    "local_workspace_ids,foreign_floor",
    [
        (None, None),               # scoping inactive: provable no-op
        ((LOCAL,), None),           # boost only
        (None, 0.45),               # floor only
        ((LOCAL,), 0.45),           # both
        ((LOCAL,), -1.0),           # sentinel -> embedder-calibrated floor
        ((LOCAL, FOREIGN), 0.45),   # both workspaces active
        ((), 0.0),                  # empty tuple + admit-everything floor
    ],
)
def test_narrow_projection_reproduces_full_hydration_exactly(
    pool, local_workspace_ids, foreign_floor,
):
    searcher, rowids = pool
    scores = _scores(len(rowids))

    live = searcher._scope_reorder(
        rowids, scores,
        local_workspace_ids=local_workspace_ids, foreign_floor=foreign_floor,
    )
    expected = _oracle_reorder(
        searcher, rowids, scores,
        local_workspace_ids=local_workspace_ids, foreign_floor=foreign_floor,
    )

    assert live == expected


def test_equivalence_holds_across_hydration_batches(pool):
    """A pool wider than one statement's parameter budget."""
    searcher, _rowids = pool
    rows = _mixed_pool(2 * BATCH + 37)
    conn = _conn(rows)
    try:
        searcher = _searcher(conn)
        rowids = [rowid for rowid, _m, _w in rows]
        scores = _scores(len(rowids))

        live = searcher._scope_reorder(
            rowids, scores, local_workspace_ids=(LOCAL,), foreign_floor=0.45,
        )
        expected = _oracle_reorder(
            searcher, rowids, scores,
            local_workspace_ids=(LOCAL,), foreign_floor=0.45,
        )
    finally:
        conn.close()

    assert len(rowids) > BATCH
    assert live == expected


def _full_hydration_scope_rows(searcher):
    """The pre-change projection: full rows, keyed the way the caller keys them."""
    def _fetch(rowids):
        return {int(r['rowid']): r for r in searcher._fetch_rows(list(rowids))}
    return _fetch


@pytest.mark.parametrize("oci_limit", [None, 5, 50])
def test_built_results_are_identical_through_the_real_consumer(
    pool, monkeypatch, oci_limit,
):
    """`_build_results` is what the fused and paraphrase routers actually call.

    Both hand it the FULL filtered dense order, so the reorder's hydration is
    the corpus-sized read. Comparing the built results -- rows and order --
    against the full-hydration projection is the end-to-end statement that the
    narrowing is invisible, not just an equivalence between two classifiers.
    """
    searcher, rowids = pool
    scores = _scores(len(rowids))
    kwargs = dict(
        top_k=20, dense_threshold=0.25, oci_limit=oci_limit,
        local_workspace_ids=(LOCAL,), foreign_floor=0.45,
    )

    live = searcher._build_results(rowids, scores, **kwargs)
    monkeypatch.setattr(
        searcher, '_fetch_scope_rows', _full_hydration_scope_rows(searcher),
    )
    expected = searcher._build_results(rowids, scores, **kwargs)

    assert live, "sanity: the pool must produce results at all"
    assert [r['chunk_id'] for r in live] == [r['chunk_id'] for r in expected]
    assert live == expected


def test_the_reorder_actually_does_something_on_this_pool(pool):
    """Guard on the fixture: equivalence over a no-op would prove nothing."""
    searcher, rowids = pool
    scores = _scores(len(rowids))

    reordered = searcher._scope_reorder(
        rowids, scores, local_workspace_ids=(LOCAL,), foreign_floor=0.45,
    )

    assert reordered != rowids, "boost must permute"
    assert len(reordered) < len(rowids), "floor must drop foreign rows"


# --- the projection itself -------------------------------------------------

def test_reorder_does_not_hydrate_content(pool):
    """The point of the change: the decision must not read the corpus text."""
    searcher, rowids = pool
    statements = []
    real_execute = searcher.conn.execute
    searcher.conn = type(
        "_Recording", (), {
            "execute": lambda _self, sql, params=(): (
                statements.append(sql), real_execute(sql, params),
            )[1],
        },
    )()

    searcher._scope_reorder(
        rowids, _scores(len(rowids)),
        local_workspace_ids=(LOCAL,), foreign_floor=0.45,
    )

    assert statements, "sanity: the reorder queried at all"
    assert not any('*' in sql for sql in statements), "no full-row hydration"
    for sql in statements:
        assert 'content' not in sql


def test_an_empty_dense_lane_admits_foreign_rows_instead_of_collapsing_scope(pool):
    """With NO dense measurements at all (embedder outage, drift-suppressed
    lane) the foreign floor is unevaluable, not unmet: dropping every
    foreign row regardless of BM25 strength silently collapses a
    global-posture recall to local + NULL-workspace rows — the hard
    isolation the caller explicitly opted out of."""
    searcher, rowids = pool

    reordered = searcher._scope_reorder(
        list(rowids), {}, local_workspace_ids=(LOCAL,), foreign_floor=0.45,
    )

    assert set(reordered) == set(rowids), (
        'no row may be dropped by a floor with nothing to measure it against'
    )


def test_a_live_dense_lane_still_drops_unmeasured_foreign_rows(pool):
    """Per-row semantics unchanged while the lane runs: a foreign BM25-only
    hit cannot clear a dense floor and gets no benefit of the doubt."""
    searcher, rowids = pool

    reordered = searcher._scope_reorder(
        list(rowids), dict(_scores(len(rowids))),
        local_workspace_ids=(LOCAL,), foreign_floor=0.45,
    )

    assert set(rowids) - set(reordered), (
        'the floor must still gate foreign rows on a live lane'
    )


def test_projection_reads_only_the_classifier_columns():
    rows = [(1, None, LOCAL), (2, 'mem_2', None)]
    conn = _conn(rows)
    try:
        fetched = _searcher(conn)._fetch_scope_rows([1, 2])
    finally:
        conn.close()

    assert set(fetched) == {1, 2}
    assert set(fetched[1].keys()) == {'rowid', 'memory_id', 'workspace_id'}


def test_projection_batches_and_drops_missing_rowids():
    rows = _mixed_pool(BATCH + 10)
    conn = _conn(rows)
    try:
        fetched = _searcher(conn)._fetch_scope_rows(
            [*range(1, BATCH + 11), BATCH + 999],
        )
    finally:
        conn.close()

    assert len(fetched) == BATCH + 10
    assert BATCH + 999 not in fetched


def test_projection_on_an_empty_list_or_closed_index_is_empty():
    conn = _conn([(1, None, LOCAL)])
    try:
        assert _searcher(conn)._fetch_scope_rows([]) == {}
    finally:
        conn.close()
    instance = SemanticSearcher.__new__(SemanticSearcher)
    instance.conn = None
    assert instance._fetch_scope_rows([1]) == {}


# --- degrade posture parity -------------------------------------------------

def test_schema_shape_fault_degrades_to_the_same_admitted_order():
    """Naming the columns can fault where `SELECT rowid, *` would not.

    The outcome still has to match: an empty mapping classifies every row
    `null`, and so does a hydrated row missing those columns -- both are the
    admitted, floor-exempt, unboosted disposition, so order is preserved.
    """
    class _Connection:
        def execute(self, _sql, _params):
            raise sqlite3.OperationalError("no such column: workspace_id")

    instance = SemanticSearcher.__new__(SemanticSearcher)
    instance.conn = _Connection()
    instance._early_exit_threshold = 0.30
    rowids = [5, 4, 3, 2, 1]

    stderr = io.StringIO()
    with redirect_stderr(stderr):
        reordered = instance._scope_reorder(
            rowids, {rid: 0.9 for rid in rowids},
            local_workspace_ids=(LOCAL,), foreign_floor=0.45,
        )

    assert reordered == rowids, "incoming order, nothing boosted or dropped"
    assert "index degraded" in stderr.getvalue()


def test_other_database_errors_still_propagate():
    class _Connection:
        def execute(self, _sql, _params):
            raise sqlite3.OperationalError("database is locked")

    instance = SemanticSearcher.__new__(SemanticSearcher)
    instance.conn = _Connection()
    instance._early_exit_threshold = 0.30

    with pytest.raises(sqlite3.OperationalError, match="database is locked"):
        instance._scope_reorder(
            [1, 2], {}, local_workspace_ids=(LOCAL,), foreign_floor=None,
        )
