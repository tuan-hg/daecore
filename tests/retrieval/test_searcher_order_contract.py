"""Metadata-neutral result ordering and memory posture SQL contracts."""
from __future__ import annotations

import sys
import types
import unittest

if 'sqlite_vec' not in sys.modules:
    _sqlite_vec = types.ModuleType('sqlite_vec')
    _sqlite_vec.load = lambda _c: None
    _sqlite_vec.serialize_float32 = lambda value: value
    sys.modules['sqlite_vec'] = _sqlite_vec

from daecore.retrieval import searcher  # noqa: E402


class MemoryRowidPostureTests(unittest.TestCase):
    def test_candidate_query_mirrors_candidate_and_dormant_flags(self):
        attentions = {1: 'established', 2: 'candidate', 3: 'dormant'}

        class _Result:
            def __init__(self, rows):
                self._rows = rows

            def fetchall(self):
                return self._rows

        class _Connection:
            def execute(self, _sql, params):
                return _Result([
                    {'rowid': rowid}
                    for rowid, attention in attentions.items()
                    if attention in tuple(params)
                ])

        instance = searcher.SemanticSearcher.__new__(searcher.SemanticSearcher)
        instance.conn = _Connection()
        instance._facet_rowids_cache = {}

        self.assertEqual(instance._rowids_for_memory(), {1, 2})
        self.assertEqual(instance._rowids_for_memory(include_dormant=True), {1, 2, 3})
        self.assertEqual(
            instance._rowids_for_memory(
                include_candidates=False,
                include_dormant=True,
            ),
            {1, 3},
        )


class RelevanceOnlyOrderTests(unittest.TestCase):
    def _searcher_with_rows(self, metadata_by_rowid):
        instance = searcher.SemanticSearcher.__new__(searcher.SemanticSearcher)
        instance._fetch_rows = lambda rowids: [
            {
                'rowid': rowid,
                'id': f'c-{rowid}',
                'content': f'chunk-{rowid}',
                'source': 'decisions',
                'source_path': f'file-{rowid}.md',
                'section_path': None,
                'date': None,
                'type': None,
                'title': None,
                **(metadata_by_rowid.get(rowid) or {}),
            }
            for rowid in rowids
        ]
        return instance

    @staticmethod
    def _today() -> str:
        from datetime import UTC, datetime
        return datetime.now(UTC).date().isoformat()

    def test_incoming_order_is_emitted_unchanged(self):
        instance = self._searcher_with_rows({})
        out = instance._build_results([3, 1, 2], {}, top_k=5, dense_threshold=None)
        self.assertEqual([row['chunk_id'] for row in out], ['c-3', 'c-1', 'c-2'])

    def test_metadata_cannot_change_the_eligible_order(self):
        bare = self._searcher_with_rows({})
        saturated = self._searcher_with_rows({
            2: {
                'corpus_date': self._today(),
                'facet_posteriors': '{"decision": 0.99}',
                'zone': 'src',
                'attention': 'established',
                'origin': 'declared',
            },
            3: {
                'corpus_date': '2020-01-01',
                'facet_posteriors': '{"decision": 0.01}',
                'attention': 'dormant',
                'origin': 'imported',
            },
        })
        rowids, scores = [1, 2, 3], {1: 0.9, 2: 0.8, 3: 0.7}
        self.assertEqual(
            [row['chunk_id'] for row in bare._build_results(
                rowids, scores, top_k=5, dense_threshold=None,
            )],
            [row['chunk_id'] for row in saturated._build_results(
                rowids, scores, top_k=5, dense_threshold=None,
            )],
        )

    def test_a_top_k_cut_keeps_the_incoming_head(self):
        instance = self._searcher_with_rows({
            2: {'corpus_date': self._today(), 'facet_posteriors': '{"decision": 0.99}'},
        })
        out = instance._build_results([1, 2], {}, top_k=1, dense_threshold=None)
        self.assertEqual([row['chunk_id'] for row in out], ['c-1'])

    def test_results_carry_only_the_retrieval_score(self):
        instance = self._searcher_with_rows({1: {'corpus_date': self._today()}})
        out = instance._build_results([1], {1: 0.8}, top_k=5, dense_threshold=None)
        self.assertNotIn('oci', out[0])
        self.assertEqual(out[0]['score'], 0.8)
