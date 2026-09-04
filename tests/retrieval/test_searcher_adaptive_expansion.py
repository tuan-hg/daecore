"""Tests that exercise `SemanticSearcher`'s adaptive top-k wiring.

The tests avoid building a real SQLite + sqlite_vec fixture (a 30-minute
hidden cost) by instantiating `SemanticSearcher` via `__new__` and
overriding the underlying retrieval entry points with canned data.
This isolates the wiring contract — policy invocation, one-shot cap,
expansion_metadata shape, env opt-out — from the heavy retrieval stack.
The retrieval stack itself is already covered by
`tests/indexing/test_integration_sqlite_vec.py`.

The adaptive ladder is 3 → 5 → 8 → 13 → 21 → 34 → 55, off by default and
enabled with DAECORE_ADAPTIVE_TOPK=on.
"""
from __future__ import annotations

from typing import Any

# ---------------------------------------------------------------------------
# Stub builder: skips SemanticSearcher.__init__ (which opens a SQLite handle)
# and installs a fake `hybrid_search` that records calls. The
# `_maybe_adaptive_expand` method-under-test is exercised directly.
# ---------------------------------------------------------------------------


def _make_stub_searcher(initial_results: list[dict[str, Any]],
                        expanded_results: list[dict[str, Any]] | None = None,
                        known_zones: frozenset[str] = frozenset()):
    """Return a `SemanticSearcher` instance whose recursion is faked.

    The stub records every call to `hybrid_search` so a test can assert
    one-shot cap (single recursive expansion call) and inspect the
    `top_k` the recursive call was invoked with.
    """
    from daecore.retrieval.searcher import SearchResults, SemanticSearcher

    searcher = SemanticSearcher.__new__(SemanticSearcher)
    searcher.conn = None
    searcher._vocab_cache = None
    searcher._rowids_cache = {}
    searcher._known_zones_cache = known_zones
    searcher._reranker = None
    searcher._reranker_init_attempted = False
    searcher._reranker_failed_at = None
    searcher._embedder_model = None
    searcher._reranker_model = None
    searcher.db_path = ":memory:"

    calls: list[dict[str, Any]] = []

    def fake_hybrid_search(query_text, query_embedding, *,
                          source_filter=None, top_k=5, top_n=20,
                          rrf_k=60, dense_threshold=None,
                          fusion='rrf', alpha=0.6,
                          graph_expand_max=0, query_variants=None,
                          expand_if_weak=False, _already_expanded=False,
                          facet_rowids=None, workspace_rowids=None,
                          local_workspace_ids=None, foreign_floor=None):
        calls.append({
            'query_text': query_text,
            'top_k': top_k,
            'top_n': top_n,
            'source_filter': source_filter,
            'facet_rowids': facet_rowids,
            'workspace_rowids': workspace_rowids,
            'local_workspace_ids': local_workspace_ids,
            'foreign_floor': foreign_floor,
            'expand_if_weak': expand_if_weak,
            '_already_expanded': _already_expanded,
        })
        payload = expanded_results if expanded_results is not None else initial_results
        return SearchResults(payload)

    searcher.hybrid_search = fake_hybrid_search  # type: ignore[assignment]
    return searcher, calls


# ---------------------------------------------------------------------------
# One test per expansion trigger.
# ---------------------------------------------------------------------------


def test_expansion_fires_on_low_confidence(monkeypatch):
    """Top-1 cosine below 0.55 triggers `low_confidence` and expands."""
    from daecore.retrieval.searcher import SearchResults

    monkeypatch.setenv("DAECORE_ADAPTIVE_TOPK", "on")
    searcher, calls = _make_stub_searcher(
        initial_results=[{"score": 0.42, "memory_id": "m1"}],
    )

    initial = SearchResults([{"score": 0.42, "memory_id": "m1"}])
    result = searcher._maybe_adaptive_expand(
        initial,
        kind="hybrid",
        query_text="how does auth retry work",
        query_embedding=[0.1] * 8,
        source_filter=None,
        original_top_k=5,
        already_expanded=False,
        expand_if_weak=False,
        hybrid_kwargs={},
    )
    assert result.expansion_metadata is not None
    assert "low_confidence" in result.expansion_metadata["triggers"]
    assert result.expansion_metadata["original_max_results"] == 5
    assert result.expansion_metadata["expanded_max_results"] == 8  # next ladder rung
    assert len(calls) == 1


def test_low_diversity_trigger_removed(monkeypatch):
    """`low_diversity` was structurally dead on corpus rows (zone /
    epistemic_class never present) and is REMOVED — it must not fire even
    when synthetic results carry the keys. Re-entry requires result rows
    that actually carry those columns, as a new trigger with its own
    retirement criteria — not a revert."""
    from daecore.retrieval.searcher import SearchResults

    monkeypatch.setenv("DAECORE_ADAPTIVE_TOPK", "on")
    searcher, calls = _make_stub_searcher(initial_results=[])

    payload = [
        {"score": 0.9, "zone": "auth", "epistemic_class": "rule"},
        {"score": 0.85, "zone": "auth", "epistemic_class": "rule"},
        {"score": 0.8, "zone": "auth", "epistemic_class": "rule"},
    ]
    initial = SearchResults(payload)
    result = searcher._maybe_adaptive_expand(
        initial,
        kind="hybrid",
        query_text="auth question",
        query_embedding=[0.1] * 8,
        source_filter=None,
        original_top_k=3,
        already_expanded=False,
        expand_if_weak=False,
        hybrid_kwargs={},
    )
    assert result.expansion_metadata is None
    assert len(calls) == 0


def test_expansion_fires_on_insufficient_zone_coverage(monkeypatch):
    """Query mentions ≥2 known zones but results cover only one."""
    from daecore.retrieval.searcher import SearchResults

    monkeypatch.setenv("DAECORE_ADAPTIVE_TOPK", "on")
    # Inject a dynamic zone vocabulary so the searcher's `_known_zones`
    # returns the tokens mentioned in the query.
    searcher, calls = _make_stub_searcher(
        initial_results=[],
        known_zones=frozenset({"auth", "storage", "memory"}),
    )

    payload = [
        {"score": 0.9, "zone": "auth"},
        {"score": 0.85, "zone": "auth"},
    ]
    initial = SearchResults(payload)
    result = searcher._maybe_adaptive_expand(
        initial,
        kind="hybrid",
        query_text="how do auth and storage interact",
        query_embedding=[0.1] * 8,
        source_filter=None,
        original_top_k=5,
        already_expanded=False,
        expand_if_weak=False,
        hybrid_kwargs={},
    )
    assert result.expansion_metadata is not None
    assert "insufficient_zone_coverage" in result.expansion_metadata["triggers"]
    assert len(calls) == 1


def test_hypothesis_dominance_trigger_removed(monkeypatch):
    """`hypothesis_dominance` was structurally dead on corpus rows
    (validation_status never present) and is REMOVED — it must not fire
    even when synthetic results carry the key."""
    from daecore.retrieval.searcher import SearchResults

    monkeypatch.setenv("DAECORE_ADAPTIVE_TOPK", "on")
    searcher, calls = _make_stub_searcher(initial_results=[])

    payload = [
        {"score": 0.9, "validation_status": "hypothesis"},
        {"score": 0.85, "validation_status": "hypothesis"},
        {"score": 0.8, "validation_status": "validated"},
    ]
    initial = SearchResults(payload)
    result = searcher._maybe_adaptive_expand(
        initial,
        kind="hybrid",
        query_text="some query",
        query_embedding=[0.1] * 8,
        source_filter=None,
        original_top_k=5,
        already_expanded=False,
        expand_if_weak=False,
        hybrid_kwargs={},
    )
    assert result.expansion_metadata is None
    assert len(calls) == 0


def test_expansion_fires_on_explicit_expand_if_weak(monkeypatch):
    """Caller-set `expand_if_weak=True` always triggers expansion."""
    from daecore.retrieval.searcher import SearchResults

    monkeypatch.setenv("DAECORE_ADAPTIVE_TOPK", "on")
    searcher, calls = _make_stub_searcher(initial_results=[])

    # A high-confidence single result that would NOT otherwise expand.
    payload = [{"score": 0.95}]
    initial = SearchResults(payload)
    result = searcher._maybe_adaptive_expand(
        initial,
        kind="hybrid",
        query_text="confident query",
        query_embedding=[0.1] * 8,
        source_filter=None,
        original_top_k=5,
        already_expanded=False,
        expand_if_weak=True,  # explicit override
        hybrid_kwargs={},
    )
    assert result.expansion_metadata is not None
    assert "explicit_expand_if_weak" in result.expansion_metadata["triggers"]
    assert len(calls) == 1


# ---------------------------------------------------------------------------
# Env opt-out, one-shot cap, metadata shape.
# ---------------------------------------------------------------------------


def test_env_opt_out_disables_expansion(monkeypatch):
    """`DAECORE_ADAPTIVE_TOPK=off` short-circuits the policy."""
    from daecore.retrieval.searcher import SearchResults

    monkeypatch.setenv("DAECORE_ADAPTIVE_TOPK", "off")
    searcher, calls = _make_stub_searcher(initial_results=[])

    # A weak-confidence payload that WOULD trigger if the policy was on.
    initial = SearchResults([{"score": 0.1}])
    result = searcher._maybe_adaptive_expand(
        initial,
        kind="hybrid",
        query_text="x",
        query_embedding=[0.1] * 8,
        source_filter=None,
        original_top_k=5,
        already_expanded=False,
        expand_if_weak=False,
        hybrid_kwargs={},
    )
    assert result.expansion_metadata is None
    assert len(calls) == 0, "env opt-out must not invoke the recursive call"


def test_one_shot_cap_no_recursion(monkeypatch):
    """Even if the expanded results would re-trigger, expansion runs once.

    The stub returns the same weak-confidence payload on the recursive
    call. The cap must hold — only one recursive `hybrid_search` call
    fires, and the recursive call is invoked with
    `_already_expanded=True`.
    """
    from daecore.retrieval.searcher import SearchResults

    monkeypatch.setenv("DAECORE_ADAPTIVE_TOPK", "on")
    # Recursive call returns the same weak payload that would normally
    # re-trigger `low_confidence`.
    weak = [{"score": 0.2, "memory_id": "m1"}]
    searcher, calls = _make_stub_searcher(
        initial_results=weak,
        expanded_results=weak,
    )

    initial = SearchResults(weak)
    _ = searcher._maybe_adaptive_expand(
        initial,
        kind="hybrid",
        query_text="weak query",
        query_embedding=[0.1] * 8,
        source_filter=None,
        original_top_k=5,
        already_expanded=False,
        expand_if_weak=False,
        hybrid_kwargs={},
    )
    assert len(calls) == 1, f"expected single expansion call, saw {len(calls)}"
    assert calls[0]["_already_expanded"] is True, (
        "the recursive call must set _already_expanded=True to break the loop"
    )


def test_expansion_metadata_shape(monkeypatch):
    """`expansion_metadata` is a dict with the documented keys."""
    from daecore.retrieval.searcher import SearchResults

    monkeypatch.setenv("DAECORE_ADAPTIVE_TOPK", "on")
    searcher, _ = _make_stub_searcher(initial_results=[{"score": 0.3}])

    initial = SearchResults([{"score": 0.3}])
    result = searcher._maybe_adaptive_expand(
        initial,
        kind="hybrid",
        query_text="weak query",
        query_embedding=[0.1] * 8,
        source_filter=None,
        original_top_k=5,
        already_expanded=False,
        expand_if_weak=False,
        hybrid_kwargs={},
    )
    md = result.expansion_metadata
    assert isinstance(md, dict)
    assert md.keys() == {
        "triggered",
        "triggers",
        "original_max_results",
        "expanded_max_results",
    }
    assert md["triggered"] is True
    assert isinstance(md["triggers"], list)
    assert md["original_max_results"] == 5
    assert md["expanded_max_results"] == 8  # next Fibonacci ladder rung
    # And when no expansion fires, metadata is None — verified by the
    # env-opt-out test above. SearchResults default constructor leaves
    # the attribute as None.
    empty = SearchResults()
    assert empty.expansion_metadata is None


def test_expansion_threads_source_filter_and_facet_rowids(monkeypatch):
    """The expansion re-invocation must preserve BOTH restrictions.

    `_maybe_adaptive_expand` widens top_k by re-running the underlying
    search. If it drops `facet_rowids` (or `source_filter`), the wider
    re-run runs unfiltered and leaks chunks outside the facet/source
    restriction into the final results. This pins the kwargs threading
    at the wiring level: revert either and the recursive call records
    the value as missing.
    """
    from daecore.retrieval.searcher import SearchResults

    monkeypatch.setenv("DAECORE_ADAPTIVE_TOPK", "on")
    searcher, calls = _make_stub_searcher(
        initial_results=[{"score": 0.42, "memory_id": "m1"}],
    )

    facet_set = {7, 11, 13}
    initial = SearchResults([{"score": 0.42, "memory_id": "m1"}])
    result = searcher._maybe_adaptive_expand(
        initial,
        kind="hybrid",
        query_text="how does auth retry work",
        query_embedding=[0.1] * 8,
        source_filter="docs",
        original_top_k=5,
        already_expanded=False,
        expand_if_weak=False,
        facet_rowids=facet_set,
        hybrid_kwargs={},
    )
    assert result.expansion_metadata is not None  # the ladder fired
    assert len(calls) == 1
    # Both restrictions must reach the expanded re-run unchanged.
    assert calls[0]["source_filter"] == "docs"
    assert calls[0]["facet_rowids"] == facet_set


def test_expansion_is_off_by_default(monkeypatch):
    """With the flag unset the policy is off: the results pass through, no rerun."""
    from daecore.retrieval.searcher import SearchResults

    monkeypatch.delenv("DAECORE_ADAPTIVE_TOPK", raising=False)
    searcher, calls = _make_stub_searcher(
        initial_results=[{"score": 0.42, "memory_id": "m1"}],
    )

    initial = SearchResults([{"score": 0.42, "memory_id": "m1"}])
    result = searcher._maybe_adaptive_expand(
        initial,
        kind="hybrid",
        query_text="how does auth retry work",
        query_embedding=[0.1] * 8,
        source_filter=None,
        original_top_k=5,
        already_expanded=False,
        expand_if_weak=False,
        hybrid_kwargs={},
    )
    assert result is initial
    assert getattr(result, "expansion_metadata", None) is None
    assert calls == []
