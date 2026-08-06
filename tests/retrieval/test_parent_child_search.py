from __future__ import annotations

import sqlite3

from daecore.retrieval.channel_fusion import RerankChannel
from daecore.retrieval.searcher import SemanticSearcher


def _searcher() -> SemanticSearcher:
    return SemanticSearcher.__new__(SemanticSearcher)


def _parent_connection(parents: dict[int, str]) -> sqlite3.Connection:
    conn = sqlite3.connect(":memory:")
    conn.row_factory = sqlite3.Row
    conn.execute("CREATE TABLE chunks (rowid INTEGER PRIMARY KEY, parent_id TEXT NOT NULL)")
    conn.executemany(
        "INSERT INTO chunks(rowid, parent_id) VALUES (?, ?)",
        sorted(parents.items()),
    )
    return conn


def _chunk_rows(rowids, parents: dict[int, str]):
    return [
        {
            "rowid": rowid,
            "id": f"chunk-{rowid}",
            "parent_id": parents[rowid],
            "content": f"content-{rowid}",
            "source": "lessons",
            "source_path": "one.md",
            "section_path": None,
            "date": None,
            "type": None,
            "title": None,
        }
        for rowid in rowids
    ]


def test_parent_siblings_collapse_after_ranking_and_top_up() -> None:
    searcher = _searcher()

    def _rows(rowids):
        parents = {1: "parent-a", 2: "parent-a", 3: "parent-b"}
        return [
            {
                "rowid": rowid,
                "id": f"c-{rowid}",
                "parent_id": parents[rowid],
                "content": f"chunk-{rowid}",
                "source": "lessons",
                "source_path": f"file-{rowid}.md",
                "section_path": None,
                "date": None,
                "type": None,
                "title": None,
            }
            for rowid in rowids
        ]

    searcher._fetch_rows = _rows
    results = searcher._build_results(
        [1, 2, 3],
        {1: 0.9, 2: 0.8, 3: 0.7},
        top_k=2,
        dense_threshold=None,
    )

    assert [result["chunk_id"] for result in results] == ["c-1", "c-3"]


def test_dense_rowid_dedup_stops_after_filling_distinct_parents() -> None:
    searcher = _searcher()
    searcher.conn = _parent_connection({1: "p-1", 2: "p-1", 3: "p-2"})

    assert searcher._dedupe_ranked_rowids([1, 2, 3], limit=2) == [1, 3]


def test_dense_search_widens_only_when_siblings_underfill_parent_budget() -> None:
    class _CrowdedSearcher(SemanticSearcher):
        @property
        def chunk_count(self) -> int:
            return 100

    searcher = _CrowdedSearcher.__new__(_CrowdedSearcher)
    searcher._dense_degradation = None
    requested_depths: list[int] = []
    parents = {
        rowid: ("crowded-parent" if rowid <= 45 else f"parent-{rowid}")
        for rowid in range(1, 101)
    }
    searcher.conn = _parent_connection(parents)

    def _dense_retrieve(_embedding, *, top_n):
        requested_depths.append(top_n)
        return [(rowid, 0.9) for rowid in range(1, top_n + 1)]

    searcher._dense_retrieve = _dense_retrieve
    searcher._fetch_rows = lambda rowids: [
        {
            "rowid": rowid,
            "id": f"chunk-{rowid}",
            "parent_id": parents[rowid],
            "content": f"content-{rowid}",
            "source": "lessons",
            "source_path": f"file-{rowid}.md",
            "section_path": None,
            "date": None,
            "type": None,
            "title": None,
        }
        for rowid in rowids
    ]
    searcher._attach_parent_context = lambda results: results
    searcher._maybe_adaptive_expand = lambda results, **_kwargs: results

    results = searcher.search([1.0], threshold=0.35, max_results=10)

    assert requested_depths == [50, 100]
    assert len(results) == 10
    assert len({row["parent_id"] for row in results}) == 10


def test_dense_search_bounds_retry_when_siblings_never_fill_parent_budget() -> None:
    class _LargeSearcher(SemanticSearcher):
        @property
        def chunk_count(self) -> int:
            return 1_000_000

    searcher = _LargeSearcher.__new__(_LargeSearcher)
    searcher._dense_degradation = None
    searcher.conn = _parent_connection({rowid: "one-parent" for rowid in range(1, 101)})
    requested_depths: list[int] = []

    def _dense_retrieve(_embedding, *, top_n):
        requested_depths.append(top_n)
        return [(rowid, 0.9) for rowid in range(1, min(top_n, 100) + 1)]

    searcher._dense_retrieve = _dense_retrieve
    searcher._fetch_rows = lambda rowids: [
        {
            "rowid": rowid,
            "id": f"chunk-{rowid}",
            "parent_id": "one-parent",
            "content": f"content-{rowid}",
            "source": "lessons",
            "source_path": "one.md",
            "section_path": None,
            "date": None,
            "type": None,
            "title": None,
        }
        for rowid in rowids
    ]
    searcher._attach_parent_context = lambda results: results
    searcher._maybe_adaptive_expand = lambda results, **_kwargs: results

    results = searcher.search([1.0], threshold=0.35, max_results=10)

    assert requested_depths == [50, 100]
    assert len(results) == 1


def test_dense_search_keeps_distinct_rows_when_retry_returns_empty() -> None:
    class _Searcher(SemanticSearcher):
        @property
        def chunk_count(self) -> int:
            return 100

    searcher = _Searcher.__new__(_Searcher)
    searcher._dense_degradation = None
    parents = {1: "p-1", 2: "p-1", 3: "p-2"}
    searcher.conn = _parent_connection(parents)
    calls = 0

    def _dense_retrieve(_embedding, *, top_n):
        nonlocal calls
        calls += 1
        return [(1, 0.9), (2, 0.8), (3, 0.7)] if calls == 1 else []

    searcher._dense_retrieve = _dense_retrieve
    searcher._fetch_rows = lambda rowids: [
        {
            "rowid": rowid,
            "id": f"chunk-{rowid}",
            "parent_id": parents[rowid],
            "content": f"content-{rowid}",
            "source": "lessons",
            "source_path": "one.md",
            "section_path": None,
            "date": None,
            "type": None,
            "title": None,
        }
        for rowid in rowids
    ]
    searcher._attach_parent_context = lambda results: results
    searcher._maybe_adaptive_expand = lambda results, **_kwargs: results

    results = searcher.search([1.0], threshold=0.35, max_results=3)

    assert [row["chunk_id"] for row in results] == ["chunk-1", "chunk-3"]


def test_dense_search_returns_before_scanning_an_empty_source_filter() -> None:
    class _Searcher(SemanticSearcher):
        @property
        def chunk_count(self) -> int:
            return 100

    searcher = _Searcher.__new__(_Searcher)
    searcher._dense_degradation = None
    searcher._rowids_for_source = lambda _source: set()
    searcher._dense_retrieve = lambda *_args, **_kwargs: (_ for _ in ()).throw(
        AssertionError("an empty filter must not scan the corpus")
    )
    searcher._maybe_adaptive_expand = lambda results, **_kwargs: results

    assert searcher.search([1.0], source_filter="missing") == []


def test_hybrid_threshold_keeps_a_later_eligible_sibling() -> None:
    class _Searcher(SemanticSearcher):
        @property
        def chunk_count(self) -> int:
            return 3

    searcher = _Searcher.__new__(_Searcher)
    searcher._dense_degradation = None
    parents = {1: "parent-a", 2: "parent-a", 3: "parent-b"}
    searcher.conn = _parent_connection(parents)
    searcher._query_definitely_misses = lambda _query: False
    searcher._dense_retrieve = lambda _embedding, *, top_n: [
        (1, 0.1),
        (2, 0.9),
        (3, 0.8),
    ][:top_n]
    searcher._bm25_retrieve_scored = lambda _query, *, top_n: []
    searcher._apply_paraphrase_router = lambda **_kwargs: None
    searcher._fetch_rows = lambda rowids: [
        {
            "rowid": rowid,
            "id": f"chunk-{rowid}",
            "parent_id": parents[rowid],
            "content": f"content-{rowid}",
            "source": "lessons",
            "source_path": "one.md",
            "section_path": None,
            "date": None,
            "type": None,
            "title": None,
        }
        for rowid in rowids
    ]
    searcher._attach_parent_context = lambda results: results
    searcher._maybe_adaptive_expand = lambda results, **_kwargs: results

    results = searcher.hybrid_search(
        "query",
        [1.0],
        top_k=2,
        top_n=3,
        dense_threshold=0.5,
        rerank=False,
    )

    assert [row["chunk_id"] for row in results] == ["chunk-2", "chunk-3"]


def test_fused_threshold_keeps_a_later_eligible_sibling(monkeypatch) -> None:
    class _Searcher(SemanticSearcher):
        @property
        def chunk_count(self) -> int:
            return 3

    monkeypatch.setenv("DAECORE_RERANK_MODE", "off")
    monkeypatch.setenv("DAECORE_ADAPTIVE_TOPK", "off")
    searcher = _Searcher.__new__(_Searcher)
    searcher._dense_degradation = None
    parents = {1: "parent-a", 2: "parent-a", 3: "parent-b"}
    searcher.conn = _parent_connection(parents)
    searcher._query_definitely_misses = lambda _query: False
    searcher._dense_retrieve = lambda _embedding, *, top_n: [
        (1, 0.1),
        (2, 0.9),
        (3, 0.8),
    ][:top_n]
    searcher._bm25_retrieve_scored = lambda _query, *, top_n: []
    searcher._fetch_rows = lambda rowids: [
        {
            "rowid": rowid,
            "id": f"chunk-{rowid}",
            "parent_id": parents[rowid],
            "content": f"content-{rowid}",
            "source": "lessons",
            "source_path": "one.md",
            "section_path": None,
            "date": None,
            "type": None,
            "title": None,
        }
        for rowid in rowids
    ]
    searcher._attach_parent_context = lambda results: results

    out = searcher.fused_channel_search(
        "query",
        [1.0],
        channels=[
            RerankChannel(
                name="default",
                rowids={1, 2, 3},
                top_k=2,
                dense_threshold=0.5,
            )
        ],
        budget=2,
        top_n=3,
    )

    assert [row["chunk_id"] for row in out["default"]] == ["chunk-2", "chunk-3"]


def test_deep_channel_tail_order_is_independent_of_channel_order() -> None:
    shared = [1]
    dense_scores = {1: 0.95, 2: 0.9, 3: 0.2, 4: 0.8}
    forward = {"first": [1, 3], "second": [2, 4]}
    reverse = {"second": [2, 4], "first": [1, 3]}

    assert SemanticSearcher._merge_channel_candidates(
        shared,
        forward,
        dense_scores,
    ) == SemanticSearcher._merge_channel_candidates(
        shared,
        reverse,
        dense_scores,
    ) == [1, 2, 4, 3]


def test_filtered_hybrid_search_runs_one_bounded_corpus_scan() -> None:
    class _LargeSearcher(SemanticSearcher):
        @property
        def chunk_count(self) -> int:
            return 1_000_000

    searcher = _LargeSearcher.__new__(_LargeSearcher)
    searcher._dense_degradation = None
    parents = {rowid: "one-parent" for rowid in range(1, 401)}
    searcher.conn = _parent_connection(parents)
    calls: list[tuple[int, int]] = []

    def _generate(_query, _embedding, *, retrieval_top_n, top_n, **_kwargs):
        calls.append((retrieval_top_n, top_n))
        rowids = list(range(1, min(top_n, 400) + 1))
        pairs = [(rowid, 0.9) for rowid in rowids]
        return {"default": [rowids]}, {}, dict(pairs), pairs, []

    searcher._generate_candidates = _generate
    searcher._apply_paraphrase_router = lambda **_kwargs: None
    searcher._fetch_rows = lambda rowids: _chunk_rows(rowids, parents)
    searcher._attach_parent_context = lambda results: results
    searcher._maybe_adaptive_expand = lambda results, **_kwargs: results

    results = searcher.hybrid_search(
        "query",
        [1.0],
        top_k=10,
        rerank=False,
        facet_rowids=set(range(1, 401)),
    )

    assert calls == [(1_000_000, 100)]
    assert [row["chunk_id"] for row in results] == ["chunk-1"]


def test_hybrid_search_keeps_first_head_when_bounded_retry_is_empty() -> None:
    class _Searcher(SemanticSearcher):
        @property
        def chunk_count(self) -> int:
            return 100

    searcher = _Searcher.__new__(_Searcher)
    searcher._dense_degradation = None
    parents = {rowid: "one-parent" for rowid in range(1, 51)}
    searcher.conn = _parent_connection(parents)
    calls = 0

    def _generate(_query, _embedding, *, top_n, **_kwargs):
        nonlocal calls
        calls += 1
        rowids = list(range(1, 51)) if calls == 1 else []
        pairs = [(rowid, 0.9) for rowid in rowids]
        return {"default": [rowids]}, {}, dict(pairs), pairs, []

    searcher._generate_candidates = _generate
    searcher._apply_paraphrase_router = lambda **_kwargs: None
    searcher._fetch_rows = lambda rowids: _chunk_rows(rowids, parents)
    searcher._attach_parent_context = lambda results: results
    searcher._maybe_adaptive_expand = lambda results, **_kwargs: results

    results = searcher.hybrid_search("query", [1.0], top_k=10, rerank=False)

    assert calls == 2
    assert [row["chunk_id"] for row in results] == ["chunk-1"]


def test_parent_context_is_hydrated_only_for_overflow_children() -> None:
    class _Rows:
        @staticmethod
        def fetchall():
            return [{"id": "p-1", "content": "complete canonical parent"}]

    class _Connection:
        @staticmethod
        def execute(_sql, _params):
            return _Rows()

    searcher = _searcher()
    searcher.conn = _Connection()
    results = [
        {"chunk_id": "c-1", "parent_id": "p-1", "text": "canonical"},
        {"chunk_id": "c-2", "parent_id": "c-2", "text": "standalone"},
    ]

    searcher._attach_parent_context(results)

    assert results[0]["parent_excerpt"] == "complete canonical parent"
    assert results[1].get("parent_excerpt") is None


def test_parent_context_does_not_guess_between_identical_occurrences() -> None:
    passage = "repeated passage"
    parent = f"first {passage} middle {passage} second"

    excerpt = _searcher()._bounded_parent_excerpt(parent, passage)

    assert excerpt == passage


def test_parent_context_anchors_rendered_table_child_to_original_parent() -> None:
    parent = "context before\n| heading |\n| --- |\n| target row |\ncontext after"
    passage = (
        "| heading |\n| --- |\n"
        "<!-- table segment 1/2 rows 1-1 -->\n| target row |"
    )

    excerpt = _searcher()._bounded_parent_excerpt(parent, passage, limit=200)

    assert excerpt == parent
