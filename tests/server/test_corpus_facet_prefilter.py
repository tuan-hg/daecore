"""Corpus facet prefilter and timeline contracts."""
from __future__ import annotations

import json
import sqlite3
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import pytest

import daecore.server as server
from daecore.memory.lifecycle import TierMode
from daecore.memory.schema import utc_now
from daecore.retrieval.searcher import SemanticSearcher
from daecore.server import search as server_search
from tests._helpers.records import make_record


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


def test_memory_timeline_is_read_only_and_uses_current_coordinate_labels(
    monkeypatch,
) -> None:
    record = make_record(
        "Deployment failure root cause.",
        id="mem_current",
        tags=["deployment"],
        tier_mode=TierMode.PINNED_LONG,
        valid_at=datetime(2026, 2, 1, tzinfo=UTC),
        observed_at=datetime(2026, 2, 2, tzinfo=UTC),
        created_at=datetime(2026, 2, 3, tzinfo=UTC),
        origin_subtype="codex",
        dormant_at=utc_now() + timedelta(days=30),
    )

    class _Store:
        def list_records(self, *, include_inactive):
            assert include_inactive is True, (
                "a timeline is historical: retired revisions belong in it"
            )
            return [record]

        def record_assessment(self, *_args, **_kwargs):
            raise AssertionError("timeline retrieval must not credit memory")

    monkeypatch.setattr(server, "_get_memory_store", lambda: _Store())

    items = server_search._memory_timeline_items(
        "deployment failure",
        since=None,
        until=None,
        max_results=5,
    )

    assert len(items) == 1
    assert items[0]["memory_id"] == "mem_current"
    assert items[0]["kind"] == "owned_memory"
    assert items[0]["origin"] == "authored"
    assert items[0]["standing"] == "provisional"
    assert items[0]["attention"] == "active"
    assert items[0]["tier"] == "long"


def test_memory_timeline_keeps_dormant_records_unless_explicitly_excluded(
    monkeypatch,
) -> None:
    """A timeline is a chronology, so dormancy narrows it only on request."""
    dormant = make_record(
        "Deployment dormant timeline fact.",
        id="mem_dormant",
        tags=["deployment"],
        valid_at=datetime(2026, 2, 1, tzinfo=UTC),
        observed_at=datetime(2026, 2, 2, tzinfo=UTC),
        created_at=datetime(2026, 2, 3, tzinfo=UTC),
        dormant_at=utc_now() - timedelta(days=1),
    )
    monkeypatch.setattr(
        server,
        "_get_memory_store",
        lambda: SimpleNamespace(
            list_records=lambda *, include_inactive: [dormant],
        ),
    )

    default_items = server_search._memory_timeline_items(
        "deployment dormant",
        since=None,
        until=None,
        max_results=5,
    )
    filtered_items = server_search._memory_timeline_items(
        "deployment dormant",
        since=None,
        until=None,
        max_results=5,
        include_dormant=False,
    )

    assert [item["memory_id"] for item in default_items] == ["mem_dormant"]
    assert default_items[0]["attention"] == "dormant"
    assert filtered_items == []
