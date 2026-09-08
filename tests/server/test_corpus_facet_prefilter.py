"""Corpus facet prefilter and timeline contracts."""
from __future__ import annotations

import json
import sqlite3

import pytest

from daecore.retrieval.searcher import SemanticSearcher
from daecore.retrieval.selection import ChunkSelection
from tests._helpers.evidence_ids import mem_ref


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
        (mem_ref("1"), None, None, json.dumps(["trap"]), None),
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


def _members(searcher, content_types, *, state=None):
    selection = ChunkSelection.corpus(state=state, content_types=content_types)
    return {row[0] for row in searcher.conn.execute(
        f'SELECT c.rowid FROM chunks c WHERE {selection.sql}', selection.parameters,
    )}


def test_no_facet_filter_returns_only_current_corpus_rows(facet_searcher) -> None:
    assert _members(facet_searcher, None) == {1, 2, 3}


def test_facet_filter_uses_multilabel_set_membership(facet_searcher) -> None:
    assert _members(facet_searcher, ["trap"]) == {1, 3}
    assert _members(facet_searcher, ["mechanism"]) == {1}
    assert _members(facet_searcher, ["decision", "mechanism"]) == {1, 2}
    assert _members(facet_searcher, ["procedure"]) == set()


def test_corpus_state_is_an_independent_optional_filter(facet_searcher) -> None:
    assert _members(facet_searcher, ["trap"], state="live") == {1}
    assert _members(facet_searcher, ["trap"], state="sealed") == {3}


def test_membership_reads_committed_index_changes(facet_searcher) -> None:
    assert _members(facet_searcher, ["decision"]) == {2}
    facet_searcher.conn.execute(
        "INSERT INTO chunks(memory_id, served_to, invalid_at, content_types, corpus_state) "
        "VALUES (NULL, NULL, NULL, ?, 'live')",
        (json.dumps(["decision"]),),
    )
    assert _members(facet_searcher, ["decision"]) == {2, 7}
