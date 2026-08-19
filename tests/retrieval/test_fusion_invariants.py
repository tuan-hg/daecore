"""Property + unit tests for fusion and result-shaping invariants.

Defect classes targeted:

  FUSION DETERMINISM  — same ranked-list inputs always produce the same
    fused order (guards dict/set iteration nondeterminism).

  RANKING INVARIANTS  — algebraic properties the real source guarantees:
    closure (no docs invented/dropped), single-list identity, co-occurrence
    advantage, and k-direction for RRF; lane-order dominance and bm25-
    negation correctness for TM2C2.

  RESULT SHAPE        — _to_result key contract, alias correctness, and
    score rounding.

Skipped as already covered:
  RrfFuseTests (test_searcher.py) covers basic/head-agreement/union-of-
  singletons/empty/k_canonical unit cases.
  BuildResultsTests covers the filter-then-slice threshold contract.
"""
from __future__ import annotations

import sys
import types
import unittest
from pathlib import Path

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / 'src'
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

# sqlite_vec is a native extension that is not installed in the test venv;
# stub it out before importing searcher, mirroring test_searcher.py.
if 'sqlite_vec' not in sys.modules:
    _m = types.ModuleType('sqlite_vec')
    _m.load = lambda _c: None  # noqa: E731
    _m.serialize_float32 = lambda v: v  # noqa: E731
    sys.modules['sqlite_vec'] = _m

from daecore.retrieval import searcher  # noqa: E402

_PROFILE = settings(max_examples=40, deadline=2000)

# ---------------------------------------------------------------------------
# Hypothesis strategies
# ---------------------------------------------------------------------------

# Distinct non-negative integer ids; no intra-list duplication to match
# production rowid lists and avoid spurious dedup-induced failures.
_ROWIDS = st.lists(
    st.integers(min_value=0, max_value=999),
    min_size=1,
    max_size=20,
    unique=True,
)

_SCORE = st.floats(
    min_value=-100.0, max_value=100.0,
    allow_nan=False, allow_infinity=False,
)

_SCORED_PAIRS = st.lists(
    st.tuples(st.integers(min_value=0, max_value=999), _SCORE),
    min_size=0,
    max_size=20,
    unique_by=lambda p: p[0],
)

_ALPHA = st.floats(
    min_value=0.0, max_value=1.0,
    allow_nan=False, allow_infinity=False,
)


# ===========================================================================
# RRF — _rrf_fuse
# ===========================================================================

@pytest.mark.property
class RrfDeterminismTests(unittest.TestCase):
    """Same ranked-list input → identical output list on two calls."""

    @_PROFILE
    @given(lists=st.lists(_ROWIDS, min_size=1, max_size=4))
    def test_rrf_fuse_is_deterministic(self, lists: list[list[int]]) -> None:
        fn = searcher.SemanticSearcher._rrf_fuse
        first = fn(lists, k=60)
        second = fn(lists, k=60)
        self.assertEqual(first, second)


@pytest.mark.property
class RrfClosureTests(unittest.TestCase):
    """Output ids == union of input ids; nothing invented, nothing dropped."""

    @_PROFILE
    @given(lists=st.lists(_ROWIDS, min_size=1, max_size=4))
    def test_rrf_output_ids_equal_input_union(self, lists: list[list[int]]) -> None:
        fn = searcher.SemanticSearcher._rrf_fuse
        expected = set()
        for L in lists:
            expected.update(L)
        result = fn(lists, k=60)
        self.assertEqual(set(result), expected)

    @_PROFILE
    @given(lists=st.lists(_ROWIDS, min_size=1, max_size=4))
    def test_rrf_output_no_duplicates(self, lists: list[list[int]]) -> None:
        fn = searcher.SemanticSearcher._rrf_fuse
        result = fn(lists, k=60)
        self.assertEqual(len(result), len(set(result)))


@pytest.mark.property
class RrfSingleListIdentityTests(unittest.TestCase):
    """_rrf_fuse([L]) == L for any list of distinct ids.

    With a single ranking, rank-i gets score 1/(k+i+1). Scores are
    strictly decreasing in i, so sorting desc recovers the original order.
    """

    @_PROFILE
    @given(L=_ROWIDS)
    def test_single_list_identity(self, L: list[int]) -> None:
        result = searcher.SemanticSearcher._rrf_fuse([L], k=60)
        self.assertEqual(result, L)


class RrfUnitInvariantTests(unittest.TestCase):
    """Unit cases that pin algebraic invariants more directly than the
    property tests above."""

    def test_co_occurrence_advantage(self) -> None:
        """A doc appearing in both lists must outrank a doc that is ranked
        above it in only one list.

        Setup: Y is rank-0 in list1; X is rank-1 in list1 AND rank-0 in
        list2. X's two-list score must exceed Y's one-list score.
        """
        X, Y = 10, 20
        fused = searcher.SemanticSearcher._rrf_fuse([[Y, X], [X]], k=60)
        x_pos = fused.index(X)
        y_pos = fused.index(Y)
        self.assertLess(x_pos, y_pos, f'X(pos={x_pos}) should outrank Y(pos={y_pos})')

    def test_k_direction_large_k_promotes_co_occurrence(self) -> None:
        """k controls how much co-occurrence matters.

        At very small k (k=1) the winner of list1 (id=10) has a large
        lead via rank-0 advantage. At large k (k=60) the per-rank gap
        shrinks and co-occurrence in both lists (id=20) wins.

        list1 = [10, 11, 12, 20]   (20 is rank-3 in list1)
        list2 = [13, 14, 15, 20]   (20 is rank-3 in list2, but appears in both)

        At k=1: score(10) = 1/(1+0+1)=0.500; score(20)=1/(1+3+1)+1/(1+3+1)=0.400
          → 10 precedes 20.
        At k=60: score(10) = 1/61 ≈ 0.0164; score(20)=1/64+1/64 ≈ 0.0313
          → 20 precedes 10.
        """
        list1 = [10, 11, 12, 20]
        list2 = [13, 14, 15, 20]
        fn = searcher.SemanticSearcher._rrf_fuse

        fused_small_k = fn([list1, list2], k=1)
        fused_large_k = fn([list1, list2], k=60)

        # small k: 10 before 20
        self.assertLess(
            fused_small_k.index(10), fused_small_k.index(20),
            'small k: single-list rank-0 winner should lead',
        )
        # large k: 20 before 10 (co-occurrence wins)
        self.assertLess(
            fused_large_k.index(20), fused_large_k.index(10),
            'large k: co-occurrence doc should lead',
        )

    def test_empty_rankings_list_returns_empty(self) -> None:
        self.assertEqual(searcher.SemanticSearcher._rrf_fuse([], k=60), [])


# ===========================================================================
# TM2C2 — _tm2c2_fuse
# ===========================================================================

@pytest.mark.property
class Tm2c2DeterminismTests(unittest.TestCase):
    """Same dense/bm25 pair inputs → identical output list on two calls.

    Guards the `set(dense_dict) | set(bm25_dict)` iteration — the
    iteration order over a Python set is deterministic within a process
    but could surface a latent ordering bug if the implementation ever
    traverses candidates in set order rather than sorting.
    """

    @_PROFILE
    @given(dense=_SCORED_PAIRS, bm25=_SCORED_PAIRS, alpha=_ALPHA)
    def test_tm2c2_fuse_is_deterministic(
        self,
        dense: list[tuple[int, float]],
        bm25: list[tuple[int, float]],
        alpha: float,
    ) -> None:
        fn = searcher.SemanticSearcher._tm2c2_fuse
        first = fn(dense, bm25, alpha=alpha)
        second = fn(dense, bm25, alpha=alpha)
        self.assertEqual(first, second)


@pytest.mark.property
class Tm2c2ClosureTests(unittest.TestCase):
    """Output ids == dense-union-bm25 rowid set."""

    @_PROFILE
    @given(dense=_SCORED_PAIRS, bm25=_SCORED_PAIRS, alpha=_ALPHA)
    def test_tm2c2_output_ids_equal_input_union(
        self,
        dense: list[tuple[int, float]],
        bm25: list[tuple[int, float]],
        alpha: float,
    ) -> None:
        fn = searcher.SemanticSearcher._tm2c2_fuse
        expected = {rid for rid, _ in dense} | {rid for rid, _ in bm25}
        result = fn(dense, bm25, alpha=alpha)
        self.assertEqual(set(result), expected)

    @_PROFILE
    @given(dense=_SCORED_PAIRS, bm25=_SCORED_PAIRS, alpha=_ALPHA)
    def test_tm2c2_output_no_duplicates(
        self,
        dense: list[tuple[int, float]],
        bm25: list[tuple[int, float]],
        alpha: float,
    ) -> None:
        fn = searcher.SemanticSearcher._tm2c2_fuse
        result = fn(dense, bm25, alpha=alpha)
        self.assertEqual(len(result), len(set(result)))


class Tm2c2UnitInvariantTests(unittest.TestCase):
    """Unit cases for tm2c2 lane-dominance and edge-cases."""

    def test_empty_both_lanes_returns_empty(self) -> None:
        self.assertEqual(searcher.SemanticSearcher._tm2c2_fuse([], []), [])

    def test_alpha_1_dense_only_order(self) -> None:
        """alpha=1.0 → result is purely ordered by dense score (desc).

        Any bm25 candidates not in dense get d_n=0.0 and can tie at the
        tail; the dense-present docs must appear in dense-score order at
        the head.
        """
        dense = [(1, 0.9), (2, 0.5), (3, 0.1)]
        # Pass no bm25 so only dense contributes; tie-breaking absent.
        result = searcher.SemanticSearcher._tm2c2_fuse(dense, [], alpha=1.0)
        self.assertEqual(result, [1, 2, 3])

    def test_alpha_0_bm25_only_order(self) -> None:
        """alpha=0.0 → result ordered by bm25 lane only.

        FTS5 emits negative scores; more-negative = better match.
        The implementation negates bm25 scores so larger-after-negation
        = higher score.  bm25=[(3,-50.),(1,-1.)] → negated {3:50, 1:1}
        → after normalization, 3 ranks above 1.
        """
        bm25 = [(3, -50.0), (1, -1.0)]
        result = searcher.SemanticSearcher._tm2c2_fuse([], bm25, alpha=0.0)
        # 3 must rank above 1
        self.assertLess(result.index(3), result.index(1))

    def test_bm25_negation_correct_direction(self) -> None:
        """Dense is empty; verify the negation sign is applied correctly.

        bm25=[(7,-50.),(8,-1.)] — raw FTS5 convention: more negative =
        stronger match. After negation: {7:50, 8:1}. The candidate with
        the larger negated value (7) must come first.
        """
        result = searcher.SemanticSearcher._tm2c2_fuse([], [(7, -50.0), (8, -1.0)])
        self.assertEqual(result[0], 7, 'more-negative raw bm25 = better match')
        self.assertLess(result.index(7), result.index(8))

    def test_degenerate_single_value_dense_lane(self) -> None:
        """Single-item dense lane normalizes to 1.0 (degenerate min-max branch).

        The production comment documents the degenerate-range guard:
        a unique value uses v_min-1/1.0 scaling so it normalizes to 1.0
        rather than 0.0. Without the guard, a strong dense-only candidate
        with no competition would score 0 in fusion.
        """
        result = searcher.SemanticSearcher._tm2c2_fuse([(42, 0.95)], [], alpha=1.0)
        self.assertEqual(result, [42])


# ===========================================================================
# _to_result — contract / key shape
# ===========================================================================

class ToResultContractTests(unittest.TestCase):
    """_to_result must always emit the documented key set, with correct
    aliases and rounding.  Tests are cheap (pure dict construction; no
    index, no DB).
    """

    def _searcher(self):
        return searcher.SemanticSearcher.__new__(searcher.SemanticSearcher)

    def _row(self, **overrides):
        base = {
            'id': 'chunk-abc',
            'content': 'The quick brown fox.',
            'source': 'lessons',
            'source_path': 'docs/lessons.md',
            'section_path': '## Section',
            'date': '2025-01-15',
            'type': 'lesson',
            'title': 'A lesson',
        }
        base.update(overrides)
        return base

    def test_required_keys_present(self) -> None:
        s = self._searcher()
        result = s._to_result(self._row(), score=0.75)
        expected_keys = {
            'chunk_id', 'text', 'content', 'source', 'source_path',
            'section_path', 'date', 'type', 'title', 'score',
            # Facet columns — nullable, surfaced for facet routing.
            'content_type', 'content_types', 'facet_confidence',
            'facet_posteriors',
            # Coordinate provenance — origin channel plus its derived
            # standing/governance coordinates; read by the evidence contract.
            'origin', 'origin_subtype', 'standing', 'governance',
            # No 'attention': it is derived from the owned record's dormancy
            # deadline, so it is not a chunk column and a retrieval result
            # cannot carry it. Composition reads it off the hydrated record.
            'corpus_state', 'overload',
            # Identity columns — nullable, projected by the current schema.
            'memory_id', 'qrel_target_id', 'source_uid', 'revision_occurrence_id', 'content_revision_id',
            'content_blob_id', 'atom_identity', 'passage_content_hash',
            'correction_revision_identity', 'geometry_version', 'parent_id',
            'parent_qrel_target_id', 'passage_ordinal', 'passage_count', 'parent_excerpt',
            # Memory provenance — nullable additions.
            'zone', 'valid_at', 'invalid_at',
            # Origin workspace for relevance-first scoped recall (nullable).
            'workspace_id',
            # Per-document temporal stamp — nullable, surfaced for timeline order.
            'corpus_date',
        }
        self.assertEqual(set(result.keys()), expected_keys)

    def test_facet_columns_default_none_and_pass_through(self) -> None:
        s = self._searcher()
        # A minimal row (no facet keys) → facets None, not a KeyError; the
        # provenance coordinates degrade to None the same way.
        bare = s._to_result(self._row(), score=0.5)
        self.assertIsNone(bare['content_type'])
        self.assertIsNone(bare['origin'])
        self.assertIsNone(bare['standing'])
        self.assertIsNone(bare['governance'])
        self.assertFalse(bare['overload'])
        # When the row carries facets, they pass through (and standing /
        # governance derive from the origin provenance).
        full = s._to_result(
            self._row(content_type='decision', origin='declared', origin_subtype=None),
            score=0.5,
        )
        self.assertEqual(full['content_type'], 'decision')
        self.assertEqual(full['origin'], 'declared')
        self.assertEqual(full['standing'], 'canonical')
        self.assertEqual(full['governance'], 'mirrored')

    def test_text_aliases_content(self) -> None:
        s = self._searcher()
        row = self._row(content='Some text.')
        result = s._to_result(row, score=0.5)
        self.assertEqual(result['text'], 'Some text.')
        self.assertEqual(result['content'], 'Some text.')

    def test_chunk_id_from_row_id(self) -> None:
        s = self._searcher()
        row = self._row(id='chunk-xyz-789')
        result = s._to_result(row, score=0.5)
        self.assertEqual(result['chunk_id'], 'chunk-xyz-789')

    def test_score_rounded_to_4_places(self) -> None:
        s = self._searcher()
        result = s._to_result(self._row(), score=0.123456)
        self.assertEqual(result['score'], 0.1235)

    def test_score_none_passes_through(self) -> None:
        s = self._searcher()
        result = s._to_result(self._row(), score=None)
        self.assertIsNone(result['score'])

    def test_nullable_fields_pass_through(self) -> None:
        """section_path, date, type, title may legitimately be None."""
        s = self._searcher()
        row = self._row(section_path=None, date=None, type=None, title=None)
        result = s._to_result(row, score=0.3)
        self.assertIsNone(result['section_path'])
        self.assertIsNone(result['date'])
        self.assertIsNone(result['type'])
        self.assertIsNone(result['title'])


if __name__ == '__main__':  # pragma: no cover
    unittest.main()
