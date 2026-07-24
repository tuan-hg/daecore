"""Current corpus facet routing and timeline contracts."""
from __future__ import annotations

import json
import sqlite3
from datetime import UTC, datetime
from types import SimpleNamespace

import pytest

import daecore.server as server
from daecore.config import FusionConfig
from daecore.memory import Attention, MemoryTier, Origin
from daecore.retrieval.searcher import SemanticSearcher
from daecore.server import search as server_search


@pytest.fixture
def facet_searcher():
    conn = sqlite3.connect(":memory:")
    conn.row_factory = sqlite3.Row
    conn.execute(
        "CREATE TABLE chunks ("
        "memory_id TEXT, served_to TEXT, invalid_at TEXT, "
        "content_types TEXT NOT NULL, corpus_state TEXT)"
    )
    rows = [
        (None, None, None, json.dumps(["trap", "mechanism"]), "live"),
        (None, None, None, json.dumps(["decision"]), "live"),
        (None, None, None, json.dumps(["trap"]), "sealed"),
        ("mem_1", None, None, json.dumps(["trap"]), None),
        (None, None, "2026-01-01", json.dumps(["trap"]), "live"),
        (None, "2026-01-02", None, json.dumps(["trap"]), "live"),
    ]
    conn.executemany(
        "INSERT INTO chunks(memory_id, served_to, invalid_at, content_types, corpus_state) "
        "VALUES (?, ?, ?, ?, ?)",
        rows,
    )
    searcher = SemanticSearcher.__new__(SemanticSearcher)
    searcher.conn = conn
    searcher._facet_rowids_cache = {}
    searcher._rowids_cache = {}
    searcher._workspace_rowids_cache = {}
    try:
        yield searcher
    finally:
        conn.close()


def test_no_facet_filter_returns_only_current_corpus_rows(facet_searcher) -> None:
    assert facet_searcher._rowids_for_facets(None) == {1, 2, 3}


def test_facet_filter_uses_multilabel_set_membership(facet_searcher) -> None:
    assert facet_searcher._rowids_for_facets(["trap"]) == {1, 3}
    assert facet_searcher._rowids_for_facets(["mechanism"]) == {1}
    assert facet_searcher._rowids_for_facets(["decision", "mechanism"]) == {1, 2}
    assert facet_searcher._rowids_for_facets(["procedure"]) == set()


def test_corpus_state_is_an_independent_optional_filter(facet_searcher) -> None:
    assert facet_searcher._rowids_for_facets(["trap"], corpus_state="live") == {1}
    assert facet_searcher._rowids_for_facets(["trap"], corpus_state="sealed") == {3}


def test_facet_cache_is_invalidated_after_index_change(facet_searcher) -> None:
    assert facet_searcher._rowids_for_facets(["decision"]) == {2}
    facet_searcher.conn.execute(
        "INSERT INTO chunks(memory_id, served_to, invalid_at, content_types, corpus_state) "
        "VALUES (NULL, NULL, NULL, ?, 'live')",
        (json.dumps(["decision"]),),
    )
    assert facet_searcher._rowids_for_facets(["decision"]) == {2}

    facet_searcher.invalidate_caches()

    assert facet_searcher._rowids_for_facets(["decision"]) == {2, 7}


class _SearchSpy:
    def __init__(self, rowids):
        self.rowids = set(rowids)
        self.requested_types = None
        self.requested_corpus_state = None
        self.hybrid_kwargs = None

    def _rowids_for_facets(self, content_types, *, corpus_state=None):
        self.requested_types = content_types
        self.requested_corpus_state = corpus_state
        return set(self.rowids)

    def _oci_rank_config(self, **_kwargs):
        return object()

    def hybrid_search(self, *_args, **kwargs):
        self.hybrid_kwargs = kwargs
        return [{"id": "chunk-1", "text": "matching corpus"}]


@pytest.fixture
def search_boundary(monkeypatch):
    config = SimpleNamespace(fusion=FusionConfig())
    monkeypatch.setattr(server, "_get_config", lambda: config)
    monkeypatch.setattr(server_search, "_query_variant_pairs", lambda *_args: [])
    monkeypatch.setattr(
        server_search,
        "attach_evidence",
        lambda rows, _config, pipeline: [dict(row, pipeline=pipeline) for row in rows],
    )


def test_operation_default_uses_full_corpus_pool_and_soft_facet(
    search_boundary, monkeypatch,
) -> None:
    spy = _SearchSpy({10, 20})
    monkeypatch.setattr(server, "_get_searcher", lambda: spy)

    results = server_search._search_corpus_by_facets(
        "deployment failure",
        [0.1],
        content_types=None,
        profile_facet="trap",
        tool_name="recall_risks",
        top_k=5,
        top_n=20,
        dense_threshold=0.2,
    )

    assert spy.requested_types is None
    assert spy.requested_corpus_state == "live"
    assert spy.hybrid_kwargs["facet_rowids"] == {10, 20}
    assert spy.hybrid_kwargs["oci_context"].facet == "trap"
    assert results[0]["pipeline"] == "facet_rerank"


def test_explicit_diagnostic_filter_is_forwarded_as_membership_gate(
    search_boundary, monkeypatch,
) -> None:
    spy = _SearchSpy({20})
    monkeypatch.setattr(server, "_get_searcher", lambda: spy)

    server_search._search_corpus_by_facets(
        "decision evidence",
        [0.1],
        content_types=["decision"],
        top_k=5,
        top_n=20,
        dense_threshold=0.2,
    )

    assert spy.requested_types == ["decision"]
    assert spy.requested_corpus_state == "live"
    assert spy.hybrid_kwargs["facet_rowids"] == {20}
    assert spy.hybrid_kwargs["oci_context"].facet == "decision"


def test_empty_facet_membership_short_circuits_before_hybrid_search(
    search_boundary, monkeypatch,
) -> None:
    spy = _SearchSpy(set())
    monkeypatch.setattr(server, "_get_searcher", lambda: spy)

    results = server_search._search_corpus_by_facets(
        "missing facet",
        [0.1],
        content_types=["procedure"],
        top_k=5,
        top_n=20,
        dense_threshold=0.2,
    )

    assert results == []
    assert spy.hybrid_kwargs is None


def test_timeline_ordering_filters_window_and_undated_rows() -> None:
    rows = [
        {"id": "old", "corpus_date": "2026-01-01"},
        {"id": "new", "corpus_date": "2026-03-01"},
        {"id": "middle", "corpus_date": "2026-02-01"},
        {"id": "undated", "corpus_date": None},
    ]

    assert [row["id"] for row in server_search._order_timeline_hits(
        rows,
        since="2026-01-15",
        until="2026-03-01",
        order="asc",
        max_results=5,
    )] == ["middle", "new"]


@pytest.mark.parametrize(
    ("valid_at", "observed_at", "created_at", "expected"),
    [
        (datetime(2026, 3, 1, tzinfo=UTC), datetime(2026, 2, 1, tzinfo=UTC), datetime(2026, 1, 1, tzinfo=UTC), "2026-03-01"),
        (None, datetime(2026, 2, 1, tzinfo=UTC), datetime(2026, 1, 1, tzinfo=UTC), "2026-02-01"),
        (None, None, datetime(2026, 1, 1, tzinfo=UTC), "2026-01-01"),
    ],
)
def test_memory_timeline_date_uses_bitemporal_precedence(
    valid_at, observed_at, created_at, expected,
) -> None:
    record = SimpleNamespace(
        valid_at=valid_at,
        observed_at=observed_at,
        created_at=created_at,
    )
    assert server_search._memory_timeline_date(record) == expected


def test_memory_timeline_is_read_only_and_uses_current_coordinate_labels(monkeypatch) -> None:
    record = SimpleNamespace(
        id="mem_current",
        content="Deployment failure root cause.",
        tags=["deployment"],
        metadata={},
        valid_at=datetime(2026, 2, 1, tzinfo=UTC),
        observed_at=datetime(2026, 2, 2, tzinfo=UTC),
        created_at=datetime(2026, 2, 3, tzinfo=UTC),
        origin=Origin.AUTHORED,
        origin_subtype="codex",
        attention=Attention.ESTABLISHED,
        tier=MemoryTier.LONG,
    )

    class _Store:
        def list_records(self, *, include_inactive):
            assert include_inactive is True
            return [record]

        def activate(self, *_args, **_kwargs):
            raise AssertionError("timeline retrieval must not activate memory")

    monkeypatch.setattr(server, "_get_memory_store", lambda: _Store())

    items = server_search._memory_timeline_items(
        "deployment failure",
        since=None,
        until=None,
        max_results=5,
    )

    assert len(items) == 1
    assert items[0]["memory_id"] == "mem_current"
    assert items[0]["origin"] == "authored"
    assert items[0]["standing"] == "provisional"
    assert items[0]["attention"] == "established"


def test_memory_timeline_defaults_to_candidates_and_supports_explicit_filter(
    monkeypatch,
) -> None:
    candidate = SimpleNamespace(
        id="mem_candidate",
        content="Deployment candidate timeline fact.",
        tags=["deployment"],
        metadata={},
        valid_at=datetime(2026, 2, 1, tzinfo=UTC),
        observed_at=datetime(2026, 2, 2, tzinfo=UTC),
        created_at=datetime(2026, 2, 3, tzinfo=UTC),
        origin=Origin.AUTHORED,
        origin_subtype="codex",
        attention=Attention.CANDIDATE,
        tier=MemoryTier.LONG,
    )
    monkeypatch.setattr(
        server,
        "_get_memory_store",
        lambda: SimpleNamespace(
            list_records=lambda *, include_inactive: [candidate],
        ),
    )

    default_items = server_search._memory_timeline_items(
        "deployment candidate",
        since=None,
        until=None,
        max_results=5,
    )
    filtered_items = server_search._memory_timeline_items(
        "deployment candidate",
        since=None,
        until=None,
        max_results=5,
        include_candidates=False,
    )

    assert [item["memory_id"] for item in default_items] == ["mem_candidate"]
    assert filtered_items == []
