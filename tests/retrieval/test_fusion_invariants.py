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
# _to_result — contract / key shape
# ===========================================================================

class ToResultContractTests(unittest.TestCase):
    """_to_result must always emit the documented key set, with correct
    aliases and full score precision. Tests are cheap (pure dict construction; no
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
            "search_text_id", "provenance", "provenance_count",
            'chunk_id', 'text', 'content', 'source', 'source_path',
            'section_path', 'date', 'type', 'title', 'score',
            # Facet columns — nullable, surfaced for facet routing.
            'content_type', 'content_types', 'facet_confidence',
            'facet_posteriors',
            # Coordinate provenance — origin channel plus its derived
            # governance coordinate; read by the evidence contract.
            'origin', 'origin_subtype', 'governance',
            # No 'attention': it is derived from the owned record's dormancy
            # deadline, so it is not a chunk column and a retrieval result
            # cannot carry it. Composition reads it off the hydrated record.
            'corpus_state', 'overload',
            # Identity columns — nullable, projected by the current schema.
            'memory_id', 'qrel_target_id', 'source_uid', 'revision_occurrence_id', 'content_revision_id',
            'content_blob_id', 'atom_identity', 'passage_content_hash',
            'correction_revision_identity', 'geometry_version', 'parent_id',
            'parent_qrel_target_id', 'passage_ordinal', 'passage_count',
            # Memory provenance — nullable additions.
            'zone', 'valid_at', 'invalid_at',
            # Origin workspace for relevance-first scoped recall (nullable).
            'workspace_id',
            # Per-document temporal stamp — nullable, surfaced for timeline order.
            'corpus_date',
            'served_from', 'served_to',
        }
        self.assertEqual(set(result.keys()), expected_keys)

    def test_facet_columns_default_none_and_pass_through(self) -> None:
        s = self._searcher()
        # A minimal row (no facet keys) → facets None, not a KeyError; the
        # provenance coordinates degrade to None the same way.
        bare = s._to_result(self._row(), score=0.5)
        self.assertIsNone(bare['content_type'])
        self.assertIsNone(bare['origin'])
        self.assertIsNone(bare['governance'])
        self.assertFalse(bare['overload'])
        # When the row carries facets, they pass through (and governance
        # derives from the origin provenance).
        full = s._to_result(
            self._row(content_type='decision', origin='declared', origin_subtype=None),
            score=0.5,
        )
        self.assertEqual(full['content_type'], 'decision')
        self.assertEqual(full['origin'], 'declared')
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

    def test_score_retains_ranking_precision(self) -> None:
        s = self._searcher()
        result = s._to_result(self._row(), score=0.123456)
        self.assertEqual(result['score'], 0.123456)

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
