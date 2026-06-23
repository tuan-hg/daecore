"""Tests for recall_history: format_history_results, _search_history_merged,
_recent_memory_items, and the tool registration assertion in test_server.py.
"""
from __future__ import annotations

import types
import unittest
from datetime import UTC, datetime
from unittest.mock import patch

from tests._server_test_helpers import _stub_deps

_stub_deps()


# ---------------------------------------------------------------------------
# format_history_results
# ---------------------------------------------------------------------------

class FormatHistoryResultsTests(unittest.TestCase):
    def _fmt(self, items):
        from daecore.server.formatting import format_history_results
        return format_history_results(items)

    def test_empty_returns_empty_list(self):
        self.assertEqual(self._fmt([]), [])

    def test_header_contains_count(self):
        item = {
            'title': 'memory:abc123',
            'text': 'some content',
            'source_path': 'generated_memory',
            'memory_class': 'written',
            'memory_id': 'abc123',
            'lifecycle_state': 'active',
            'last_modified': '2026-06-20T14:32:00+00:00',
        }
        parts = self._fmt([item])
        header = parts[0]
        self.assertIn('1 items', header)
        self.assertIn('newest first', header)

    def test_timestamp_formatted_as_YYYY_MM_DD_HH_MM(self):
        item = {
            'title': 'memory:x1',
            'text': 'content',
            'source_path': 'generated_memory',
            'memory_class': 'written',
            'memory_id': 'x1',
            'lifecycle_state': None,
            'last_modified': '2026-06-15T09:45:33+00:00',
        }
        parts = self._fmt([item])
        heading = parts[1]
        # Truncated to minute precision, T replaced with space
        self.assertIn('2026-06-15 09:45', heading)

    def test_memory_class_tagged_in_heading(self):
        item = {
            'title': 'memory:wr1',
            'text': 'x',
            'source_path': 'generated_memory',
            'memory_class': 'written',
            'memory_id': 'wr1',
            'lifecycle_state': 'active',
            'last_modified': '2026-06-10T00:00:00+00:00',
        }
        parts = self._fmt([item])
        heading = parts[1]
        self.assertIn('[written]', heading)

    def test_memory_id_in_suffix(self):
        item = {
            'title': 'memory:wr2',
            'text': 'y',
            'source_path': 'generated_memory',
            'memory_class': 'written',
            'memory_id': 'wr2',
            'lifecycle_state': 'active',
            'last_modified': '2026-06-10T00:00:00+00:00',
        }
        parts = self._fmt([item])
        # suffix line is after the corpus-excerpt line; find it
        combined = '\n'.join(parts)
        self.assertIn('memory_id=wr2', combined)

    def test_corpus_item_no_memory_id_suffix(self):
        item = {
            'title': 'docs/design/foo.md',
            'text': 'doc content',
            'source_path': 'docs/design/foo.md',
            'memory_class': 'corpus',
            'memory_id': None,
            'lifecycle_state': None,
            'last_modified': '2026-05-01T00:00:00+00:00',
        }
        parts = self._fmt([item])
        combined = '\n'.join(parts)
        self.assertNotIn('memory_id=', combined)

    def test_multiple_items_ordered_as_given(self):
        items = [
            {
                'title': 'memory:first',
                'text': 'first',
                'source_path': 'generated_memory',
                'memory_class': 'written',
                'memory_id': 'first',
                'lifecycle_state': None,
                'last_modified': '2026-06-22T10:00:00+00:00',
            },
            {
                'title': 'memory:second',
                'text': 'second',
                'source_path': 'generated_memory',
                'memory_class': 'imported',
                'memory_id': 'second',
                'lifecycle_state': None,
                'last_modified': '2026-06-21T08:00:00+00:00',
            },
        ]
        parts = self._fmt(items)
        combined = '\n'.join(parts)
        self.assertLess(combined.index('2026-06-22'), combined.index('2026-06-21'))


# ---------------------------------------------------------------------------
# _search_history_merged ordering and filtering
# ---------------------------------------------------------------------------

class SearchHistoryMergedTests(unittest.TestCase):
    def _call(self, memory_items, corpus_items, max_results=25):
        from daecore.server.search import _search_history_merged
        with (
            patch('daecore.server.search._recent_memory_items', return_value=memory_items),
            patch('daecore.server.search._recent_corpus_items', return_value=corpus_items),
        ):
            return _search_history_merged(max_results)

    def _item(self, last_modified, memory_class='written', title='t'):
        return {
            'title': title,
            'text': 'x',
            'source_path': 'generated_memory',
            'memory_class': memory_class,
            'memory_id': None,
            'last_modified': last_modified,
        }

    def test_merged_sorted_newest_first(self):
        mem = [self._item('2026-06-22T10:00:00+00:00', title='newest')]
        corp = [self._item('2026-06-20T00:00:00+00:00', memory_class='corpus', title='older')]
        result = self._call(mem, corp)
        self.assertEqual(result[0]['title'], 'newest')
        self.assertEqual(result[1]['title'], 'older')

    def test_items_without_last_modified_dropped(self):
        mem = [
            {'title': 'no_ts', 'text': 'x', 'source_path': 'gm', 'memory_class': 'written', 'last_modified': None},
            self._item('2026-06-22T00:00:00+00:00', title='has_ts'),
        ]
        result = self._call(mem, [])
        titles = [r['title'] for r in result]
        self.assertIn('has_ts', titles)
        self.assertNotIn('no_ts', titles)

    def test_capped_at_max_results(self):
        mem = [self._item(f'2026-06-{10 + i:02d}T00:00:00+00:00', title=f'm{i}') for i in range(20)]
        corp = [self._item(f'2026-05-{10 + i:02d}T00:00:00+00:00', memory_class='corpus', title=f'c{i}') for i in range(20)]
        result = self._call(mem, corp, max_results=10)
        self.assertEqual(len(result), 10)

    def test_empty_both_surfaces_returns_empty(self):
        self.assertEqual(self._call([], []), [])


# ---------------------------------------------------------------------------
# _recent_memory_items: derived exclusion + updated_at ordering
# ---------------------------------------------------------------------------

class RecentMemoryItemsTests(unittest.TestCase):
    def _make_record(self, record_id, updated_at, epistemic_class, state_value='active'):
        """Build a SimpleNamespace that looks like a MemoryRecord."""
        return types.SimpleNamespace(
            id=record_id,
            content=f'content of {record_id}',
            updated_at=updated_at,
            state=types.SimpleNamespace(value=state_value),
            epistemic_class=epistemic_class,
            # memory_class_for_record only reads epistemic_class, so that's sufficient
        )

    def test_derived_record_excluded(self):
        """Derived epistemic classes must not appear in the result."""
        from daecore.server.search import _recent_memory_items

        t1 = datetime(2026, 6, 22, 10, 0, 0, tzinfo=UTC)
        t2 = datetime(2026, 6, 21, 10, 0, 0, tzinfo=UTC)

        written_rec = self._make_record('w1', t1, 'agent_authored')
        derived_rec = self._make_record('d1', t2, 'derived_synthesis')

        fake_store = types.SimpleNamespace(
            list_records=lambda include_inactive=False: [written_rec, derived_rec],
        )

        with (
            patch('daecore.server.search._s', create=True),
            patch('daecore.memory.MemoryStore', return_value=fake_store),
        ):
            import daecore.server.search as _search_mod
            orig_get_config = getattr(_search_mod, '_get_config_ref', None)

            # Patch via the lazy import path used inside _recent_memory_items
            import daecore.server as _sv
            orig_gc = _sv._get_config
            orig_store = None
            import daecore.memory as _dm
            orig_store_cls = _dm.MemoryStore

            fake_config = types.SimpleNamespace()
            _sv._get_config = lambda: fake_config
            _dm.MemoryStore = lambda cfg: fake_store

            try:
                results = _recent_memory_items(25)
            finally:
                _sv._get_config = orig_gc
                _dm.MemoryStore = orig_store_cls

        ids = [r['memory_id'] for r in results]
        self.assertIn('w1', ids)
        self.assertNotIn('d1', ids)

    def test_updated_at_ordering_newest_first(self):
        """Records are sorted newest updated_at first."""
        from daecore.server.search import _recent_memory_items

        t_old = datetime(2026, 6, 10, 0, 0, 0, tzinfo=UTC)
        t_new = datetime(2026, 6, 22, 0, 0, 0, tzinfo=UTC)
        t_mid = datetime(2026, 6, 15, 0, 0, 0, tzinfo=UTC)

        recs = [
            self._make_record('old', t_old, 'agent_authored'),
            self._make_record('new', t_new, 'agent_authored'),
            self._make_record('mid', t_mid, 'imported'),
        ]
        fake_store = types.SimpleNamespace(
            list_records=lambda include_inactive=False: recs,
        )

        import daecore.server as _sv
        import daecore.memory as _dm
        orig_gc = _sv._get_config
        orig_store_cls = _dm.MemoryStore
        _sv._get_config = lambda: types.SimpleNamespace()
        _dm.MemoryStore = lambda cfg: fake_store

        try:
            results = _recent_memory_items(25)
        finally:
            _sv._get_config = orig_gc
            _dm.MemoryStore = orig_store_cls

        ids = [r['memory_id'] for r in results]
        self.assertEqual(ids, ['new', 'mid', 'old'])

    def test_naive_updated_at_emits_utc_offset_sort_key(self):
        """A tz-naive updated_at must still emit an offset-bearing ISO key, or
        the merged recency sort mis-orders it against an offset-bearing corpus
        item on the same date (a shorter naive string sorts first)."""
        from daecore.server.search import _recent_memory_items

        naive = datetime(2026, 6, 22, 15, 0, 0)  # no tzinfo
        rec = self._make_record('naive', naive, 'agent_authored')
        fake_store = types.SimpleNamespace(
            list_records=lambda include_inactive=False: [rec],
        )
        import daecore.server as _sv
        import daecore.memory as _dm
        orig_gc, orig_store_cls = _sv._get_config, _dm.MemoryStore
        _sv._get_config = lambda: types.SimpleNamespace()
        _dm.MemoryStore = lambda cfg: fake_store
        try:
            results = _recent_memory_items(25)
        finally:
            _sv._get_config = orig_gc
            _dm.MemoryStore = orig_store_cls

        self.assertEqual(len(results), 1)
        lm = results[0]['last_modified']
        self.assertTrue(lm.endswith('+00:00'), f'expected UTC offset, got {lm!r}')

    def test_all_derived_epistemic_classes_excluded(self):
        """All three derived epistemic classes (derived_synthesis, generated_synth,
        advisory_synth) are excluded from results."""
        from daecore.server.search import _recent_memory_items

        t = datetime(2026, 6, 22, 0, 0, 0, tzinfo=UTC)
        recs = [
            self._make_record('ds', t, 'derived_synthesis'),
            self._make_record('gs', t, 'generated_synth'),
            self._make_record('as_', t, 'advisory_synth'),
            self._make_record('w', t, 'agent_authored'),
        ]
        fake_store = types.SimpleNamespace(
            list_records=lambda include_inactive=False: recs,
        )

        import daecore.server as _sv
        import daecore.memory as _dm
        orig_gc = _sv._get_config
        orig_store_cls = _dm.MemoryStore
        _sv._get_config = lambda: types.SimpleNamespace()
        _dm.MemoryStore = lambda cfg: fake_store

        try:
            results = _recent_memory_items(25)
        finally:
            _sv._get_config = orig_gc
            _dm.MemoryStore = orig_store_cls

        ids = [r['memory_id'] for r in results]
        self.assertEqual(ids, ['w'])


# ---------------------------------------------------------------------------
# _recent_memory_items: scope isolation (strict / relaxed / all)
#
# A strict-scope workspace must never leak another project's records onto its
# recency browse. Mirrors the policy `_memory_timeline_items` enforces. The
# 'all' case proves the fix is NON-REGRESSIVE for the shipped global-recency
# default (operator-locked relevance-first posture).
# ---------------------------------------------------------------------------

class RecentMemoryItemsScopeTests(unittest.TestCase):
    SCOPE_A = 'https://github.com/acme/project-a.git'
    SCOPE_B = 'https://github.com/acme/project-b.git'

    def _make_record(self, record_id, scope):
        """MemoryRecord-like namespace carrying scope + metadata.

        `_scope_matches` reads `record.scope` AND `(record.metadata or {})`, so
        both fields must exist or it raises AttributeError on the SimpleNamespace.
        """
        return types.SimpleNamespace(
            id=record_id,
            content=f'content of {record_id}',
            updated_at=datetime(2026, 6, 22, 10, 0, 0, tzinfo=UTC),
            state=types.SimpleNamespace(value='active'),
            epistemic_class='agent_authored',
            scope=scope,
            metadata=None,
        )

    def _run(self, scope_mode):
        """Invoke `_recent_memory_items` with config.scope.mode=scope_mode and
        `_detect_scope` pinned to SCOPE_A, over three records: A / foreign B /
        unscoped. Returns the surfaced memory_id list."""
        from daecore.server.search import _recent_memory_items

        recs = [
            self._make_record('a', self.SCOPE_A),
            self._make_record('b', self.SCOPE_B),
            self._make_record('unscoped', ''),
        ]
        fake_store = types.SimpleNamespace(
            list_records=lambda include_inactive=False: recs,
        )
        # repo_root must exist on the config: the code evaluates
        # Path(config.repo_root) BEFORE calling the (mocked) _detect_scope.
        fake_config = types.SimpleNamespace(
            scope=types.SimpleNamespace(mode=scope_mode),
            repo_root='/tmp/project-a',
        )

        import daecore.server as _sv
        import daecore.memory as _dm
        orig_gc = _sv._get_config
        orig_store_cls = _dm.MemoryStore
        orig_detect = _sv._detect_scope
        _sv._get_config = lambda: fake_config
        _dm.MemoryStore = lambda cfg: fake_store
        _sv._detect_scope = lambda p=None: self.SCOPE_A

        try:
            results = _recent_memory_items(25)
        finally:
            _sv._get_config = orig_gc
            _dm.MemoryStore = orig_store_cls
            _sv._detect_scope = orig_detect

        return [r['memory_id'] for r in results]

    def test_strict_excludes_foreign_and_unscoped(self):
        """strict: only the current-scope record A; foreign B AND unscoped excluded."""
        ids = self._run('strict')
        self.assertIn('a', ids)
        self.assertNotIn('b', ids)
        self.assertNotIn('unscoped', ids)

    def test_relaxed_admits_current_and_unscoped_excludes_foreign(self):
        """relaxed: current scope A + unscoped; foreign B excluded."""
        ids = self._run('relaxed')
        self.assertIn('a', ids)
        self.assertIn('unscoped', ids)
        self.assertNotIn('b', ids)

    def test_all_spans_every_scope_non_regressive(self):
        """all (shipped global-recency default): every record surfaces — proves
        the fix does not regress the operator-locked relevance-first posture."""
        ids = self._run('all')
        self.assertEqual(set(ids), {'a', 'b', 'unscoped'})


if __name__ == '__main__':
    unittest.main()
