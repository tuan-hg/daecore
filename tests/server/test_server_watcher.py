"""Unit tests for daecore.server watcher helpers.

Covers:
  - _is_excluded_by_globs: glob-exclusion edge cases
  - _resolve_watch_specs: file / dir / path_glob source shapes
  - _enqueue_event: debounce coalescing (rapid events for same path -> one entry)
  - _drain_pending_events: empties buffer and calls _apply_delta_event per path
  - _apply_delta_event: cache-invalidation on insert/delete; outside-repo skip;
    exclude_globs pre-filter; error path
"""
from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from tests._server_test_helpers import (  # noqa: E402
    _cancel_debounce,
    _load_server_with_config,
    _stub_deps,
)

_stub_deps()


def _make_config(
    repo_root: Path,
    sources_raw: list[dict],
    *,
    live_reindex_enabled: bool = False,
):
    """Build a minimal Config with the given source dicts and repo_root."""
    from daecore.config import (
        DEFAULT_EMBED_MODEL,
        DEFAULT_RERANKER_MODEL,
        Config,
        FusionConfig,
        GraphConfig,
        LiveReindexConfig,
        SourceConfig,
    )

    source_objs = tuple(
        SourceConfig(
            name=s.get('name', 'src'),
            path=s.get('path'),
            path_glob=s.get('path_glob'),
            recursive=s.get('recursive', False),
            exclude_globs=tuple(s.get('exclude_globs', [])),
        )
        for s in sources_raw
    )

    return Config(
        repo_root=repo_root,
        config_path=None,
        index_path=repo_root / '.daecore' / 'index.db',
        embedder_model=DEFAULT_EMBED_MODEL,
        reranker_model=DEFAULT_RERANKER_MODEL,
        sources=source_objs,
        fusion=FusionConfig(),
        graph=GraphConfig(),
        prepare_context_patterns=(),
        live_reindex=LiveReindexConfig(enabled=live_reindex_enabled),
    )


# ---------------------------------------------------------------------------
# _is_excluded_by_globs
# ---------------------------------------------------------------------------

class GlobExclusionTests(unittest.TestCase):
    """Tests for _is_excluded_by_globs."""

    def setUp(self):
        self.server, self.toml_path = _load_server_with_config(
            'schema_version = 1\n'
            '[[sources]]\n'
            'name = "docs"\n'
            'path = "docs"\n'
            'recursive = true\n'
        )

    def tearDown(self):
        _cancel_debounce(self.server)
        try:
            os.unlink(self.toml_path)
        except OSError:
            pass

    def test_empty_globs_never_excludes(self):
        result = self.server._is_excluded_by_globs('docs/lessons.md', ())
        self.assertFalse(result)

    def test_matching_glob_excludes(self):
        result = self.server._is_excluded_by_globs(
            'docs/drafts/scratch.md', ('docs/drafts/*',)
        )
        self.assertTrue(result)

    def test_non_matching_glob_allows(self):
        result = self.server._is_excluded_by_globs(
            'docs/lessons.md', ('docs/drafts/*',)
        )
        self.assertFalse(result)

    def test_glob_star_star_matches_deep_path(self):
        result = self.server._is_excluded_by_globs(
            'docs/archive/2024/old.md', ('docs/archive/**',)
        )
        self.assertTrue(result)

    def test_first_matching_glob_stops_early(self):
        """Multiple globs -- first match is sufficient."""
        result = self.server._is_excluded_by_globs(
            'tmp/scratch.md',
            ('tmp/*', 'other/*'),
        )
        self.assertTrue(result)

    def test_case_sensitive(self):
        """fnmatchcase is used -- case must match exactly."""
        result = self.server._is_excluded_by_globs(
            'Docs/Lessons.md', ('docs/*',)
        )
        self.assertFalse(result)


# ---------------------------------------------------------------------------
# _resolve_watch_specs
# ---------------------------------------------------------------------------

class ResolveWatchSpecsTests(unittest.TestCase):
    """Tests for _resolve_watch_specs."""

    def setUp(self):
        self.tmpdir = Path(tempfile.mkdtemp())
        # Load a throwaway server module; the test calls _resolve_watch_specs
        # directly with hand-built Config objects.
        self.server, self.toml_path = _load_server_with_config(
            'schema_version = 1\n'
            '[[sources]]\nname = "s"\npath = "docs"\n'
        )

    def tearDown(self):
        _cancel_debounce(self.server)
        try:
            os.unlink(self.toml_path)
        except OSError:
            pass
        import shutil
        shutil.rmtree(self.tmpdir, ignore_errors=True)

    def test_file_source_watches_parent_non_recursive(self):
        """A source pointing at a file -> parent dir, non-recursive."""
        docs_dir = self.tmpdir / 'docs'
        docs_dir.mkdir()
        file_path = docs_dir / 'lessons.md'
        file_path.write_text('# test')

        cfg = _make_config(self.tmpdir, [{'name': 's', 'path': 'docs/lessons.md'}])
        specs = self.server._resolve_watch_specs(cfg)

        dirs = [p for p, _r in specs]
        self.assertIn(docs_dir.resolve(), dirs)
        idx = dirs.index(docs_dir.resolve())
        self.assertFalse(specs[idx][1])

    def test_dir_source_watches_dir_with_recursive_flag(self):
        """A source pointing at a dir -> that dir, recursive=True."""
        docs_dir = self.tmpdir / 'docs'
        docs_dir.mkdir()

        cfg = _make_config(self.tmpdir, [{'name': 's', 'path': 'docs', 'recursive': True}])
        specs = self.server._resolve_watch_specs(cfg)

        dirs = [p for p, _r in specs]
        self.assertIn(docs_dir.resolve(), dirs)
        idx = dirs.index(docs_dir.resolve())
        self.assertTrue(specs[idx][1])

    def test_dir_source_non_recursive(self):
        """A dir source with recursive=False -> non-recursive watch."""
        docs_dir = self.tmpdir / 'docs'
        docs_dir.mkdir()

        cfg = _make_config(self.tmpdir, [{'name': 's', 'path': 'docs', 'recursive': False}])
        specs = self.server._resolve_watch_specs(cfg)

        dirs = [p for p, _r in specs]
        self.assertIn(docs_dir.resolve(), dirs)
        idx = dirs.index(docs_dir.resolve())
        self.assertFalse(specs[idx][1])

    def test_path_glob_with_doublestar_is_recursive(self):
        """path_glob containing ** -> recursive watch at inferred prefix."""
        docs_dir = self.tmpdir / 'docs'
        docs_dir.mkdir()

        cfg = _make_config(self.tmpdir, [{'name': 's', 'path_glob': 'docs/**/*.md'}])
        specs = self.server._resolve_watch_specs(cfg)

        dirs = [p for p, _r in specs]
        self.assertIn(docs_dir.resolve(), dirs)
        idx = dirs.index(docs_dir.resolve())
        self.assertTrue(specs[idx][1])

    def test_path_glob_single_star_non_recursive(self):
        """path_glob with single * (no **) -> non-recursive watch."""
        docs_dir = self.tmpdir / 'docs'
        docs_dir.mkdir()

        cfg = _make_config(self.tmpdir, [{'name': 's', 'path_glob': 'docs/*.md'}])
        specs = self.server._resolve_watch_specs(cfg)

        dirs = [p for p, _r in specs]
        self.assertIn(docs_dir.resolve(), dirs)
        idx = dirs.index(docs_dir.resolve())
        self.assertFalse(specs[idx][1])

    def test_nonexistent_path_dropped(self):
        """Source pointing at a path that doesn't exist -> omitted from results."""
        cfg = _make_config(self.tmpdir, [{'name': 's', 'path': 'nonexistent_dir'}])
        specs = self.server._resolve_watch_specs(cfg)
        self.assertEqual(specs, [])

    def test_duplicate_dirs_folded_recursive_wins(self):
        """Two sources targeting the same dir: recursive wins over non-recursive."""
        docs_dir = self.tmpdir / 'docs'
        docs_dir.mkdir()

        cfg = _make_config(self.tmpdir, [
            {'name': 's1', 'path': 'docs', 'recursive': True},
            {'name': 's2', 'path': 'docs', 'recursive': False},
        ])
        specs = self.server._resolve_watch_specs(cfg)

        dirs = [p for p, _r in specs]
        self.assertEqual(dirs.count(docs_dir.resolve()), 1)
        matched = next((r for p, r in specs if p == docs_dir.resolve()), None)
        self.assertTrue(matched)

    def test_consented_native_memory_source_is_watched(self):
        """Consented Claude/Codex native-memory dirs are live-sync watch targets."""
        fake_home = self.tmpdir / 'home'
        codex_home = fake_home / '.codex'
        codex_memory = codex_home / 'memories'
        codex_memory.mkdir(parents=True)
        (codex_memory / 'raw_memories.md').write_text('Native memory for watcher.')
        daecore_home = fake_home / '.daecore'

        with patch.dict(os.environ, {
            'CODEX_HOME': str(codex_home),
            'DAECORE_HOME': str(daecore_home),
        }):
            from daecore.memory.native_import import (
                discover_native_memory_sources,
                record_consent,
            )
            source = discover_native_memory_sources(fake_home)[0]
            record_consent(source)
            cfg = _make_config(self.tmpdir, [], live_reindex_enabled=True)
            specs = self.server._resolve_watch_specs(cfg)

        dirs = [p for p, _r in specs]
        self.assertIn(codex_memory.resolve(), dirs)
        matched = next((r for p, r in specs if p == codex_memory.resolve()), None)
        self.assertTrue(matched)

    def test_periodic_native_memory_sync_thread_starts_once(self):
        """The retention-prune sync loop is daemon-scoped and idempotent."""
        cfg = _make_config(self.tmpdir, [], live_reindex_enabled=True)
        started = []

        class FakeThread:
            def __init__(self, *, target, name, daemon):
                started.append({
                    'target': target,
                    'name': name,
                    'daemon': daemon,
                    'started': False,
                })

            def start(self):
                started[-1]['started'] = True

        with patch.object(self.server.threading, 'Thread', FakeThread):
            self.server._state._native_memory_sync_thread_started = False
            try:
                self.server._start_periodic_native_memory_sync(cfg)
                self.server._start_periodic_native_memory_sync(cfg)
            finally:
                self.server._state._native_memory_sync_thread_started = False

        self.assertEqual(len(started), 1)
        self.assertEqual(started[0]['name'], 'daecore-native-memory-sync')
        self.assertTrue(started[0]['daemon'])
        self.assertTrue(started[0]['started'])


# ---------------------------------------------------------------------------
# _enqueue_event (debounce coalescing)
# ---------------------------------------------------------------------------

class EnqueueEventDebounceTests(unittest.TestCase):
    """Tests for _enqueue_event debounce coalescing.

    Use a very large debounce_ms so the timer is scheduled but won't fire
    during the test. Verify coalescing and timer scheduling structurally
    rather than waiting for the timer to drain.
    """

    _TOML = (
        'schema_version = 1\n'
        '[live_reindex]\n'
        'enabled = true\n'
        'debounce_ms = 60000\n'
        '[[sources]]\n'
        'name = "docs"\n'
        'path = "docs"\n'
    )

    def setUp(self):
        self.server, self.toml_path = _load_server_with_config(self._TOML)
        with self.server._pending_events_lock:
            self.server._pending_events.clear()
        _cancel_debounce(self.server)

    def tearDown(self):
        _cancel_debounce(self.server)
        with self.server._pending_events_lock:
            self.server._pending_events.clear()
        try:
            os.unlink(self.toml_path)
        except OSError:
            pass

    def test_single_enqueue_adds_path(self):
        self.server._enqueue_event('/repo/docs/lessons.md')
        with self.server._pending_events_lock:
            keys = list(self.server._pending_events.keys())
        self.assertIn('/repo/docs/lessons.md', keys)

    def test_rapid_events_same_path_coalesce(self):
        """Ten rapid events for the same path -> exactly one entry."""
        path = '/repo/docs/lessons.md'
        for _ in range(10):
            self.server._enqueue_event(path)
        with self.server._pending_events_lock:
            count = len(self.server._pending_events)
        self.assertEqual(count, 1)

    def test_rapid_events_different_paths_all_present(self):
        """Events for distinct paths are all buffered."""
        paths = [f'/repo/docs/file{i}.md' for i in range(5)]
        for p in paths:
            self.server._enqueue_event(p)
        with self.server._pending_events_lock:
            buffered = set(self.server._pending_events.keys())
        for p in paths:
            self.assertIn(p, buffered)

    def test_timer_is_scheduled_after_enqueue(self):
        self.server._enqueue_event('/repo/docs/lessons.md')
        # _debounce_timer is reassigned state; read via _state after extraction.
        self.assertIsNotNone(self.server._state._debounce_timer)

    def test_repeated_enqueue_reschedules_timer(self):
        """Each enqueue cancels the previous timer and creates a new one."""
        self.server._enqueue_event('/repo/docs/a.md')
        first_timer = self.server._state._debounce_timer
        self.server._enqueue_event('/repo/docs/b.md')
        second_timer = self.server._state._debounce_timer
        self.assertIsNot(first_timer, second_timer)


# ---------------------------------------------------------------------------
# _drain_pending_events
# ---------------------------------------------------------------------------

class DrainPendingEventsTests(unittest.TestCase):
    """Tests for _drain_pending_events."""

    _TOML = (
        'schema_version = 1\n'
        '[[sources]]\n'
        'name = "docs"\n'
        'path = "docs"\n'
    )

    def setUp(self):
        self.server, self.toml_path = _load_server_with_config(self._TOML)
        with self.server._pending_events_lock:
            self.server._pending_events.clear()
        _cancel_debounce(self.server)

    def tearDown(self):
        _cancel_debounce(self.server)
        with self.server._pending_events_lock:
            self.server._pending_events.clear()
        try:
            os.unlink(self.toml_path)
        except OSError:
            pass

    def test_drain_calls_apply_for_each_path(self):
        """_drain_pending_events calls _apply_delta_event for every buffered path."""
        paths = ['/repo/docs/a.md', '/repo/docs/b.md']
        with self.server._pending_events_lock:
            for p in paths:
                self.server._pending_events[p] = 'event'

        called_with = []
        # _drain_pending_events and _apply_delta_event are co-located in
        # daecore.server.watcher; patch the watcher module so the call is
        # intercepted at the call site.
        with patch('daecore.server.watcher._apply_delta_event',
                   side_effect=lambda p: called_with.append(p)):
            self.server._drain_pending_events()

        self.assertEqual(len(called_with), 2)
        # _drain wraps each key in Path(), so normalize for comparison.
        self.assertCountEqual(
            [Path(p) for p in called_with],
            [Path(p) for p in paths],
        )

    def test_drain_empties_pending_dict(self):
        """After drain, _pending_events is empty."""
        with self.server._pending_events_lock:
            self.server._pending_events['/repo/docs/a.md'] = 'event'

        with patch('daecore.server.watcher._apply_delta_event', return_value=None):
            self.server._drain_pending_events()

        with self.server._pending_events_lock:
            self.assertEqual(len(self.server._pending_events), 0)

    def test_drain_empty_buffer_is_noop(self):
        """Draining an empty buffer doesn't error and calls apply zero times."""
        called = []
        with patch('daecore.server.watcher._apply_delta_event',
                   side_effect=lambda p: called.append(p)):
            self.server._drain_pending_events()
        self.assertEqual(called, [])


# ---------------------------------------------------------------------------
# _apply_delta_event -- cache-invalidation + boundary cases
# ---------------------------------------------------------------------------

class ApplyDeltaEventTests(unittest.TestCase):
    """Tests for _apply_delta_event cache-invalidation and boundary cases."""

    _TOML = (
        'schema_version = 1\n'
        '[[sources]]\n'
        'name = "docs"\n'
        'path = "docs"\n'
        'recursive = true\n'
    )

    def setUp(self):
        self.tmpdir = Path(tempfile.mkdtemp())
        self.server, self.toml_path = _load_server_with_config(self._TOML)
        _cancel_debounce(self.server)
        # Point config at the tmpdir so relative_to() checks work.
        self._patch_config()

    def _patch_config(self):
        """Replace the singleton config so repo_root == self.tmpdir."""
        from daecore.config import (
            DEFAULT_EMBED_MODEL,
            DEFAULT_RERANKER_MODEL,
            Config,
            FusionConfig,
            GraphConfig,
            LiveReindexConfig,
            SourceConfig,
        )
        source = SourceConfig(
            name='docs',
            path='docs',
            recursive=True,
            exclude_globs=(),
        )
        cfg = Config(
            repo_root=self.tmpdir,
            config_path=None,
            index_path=self.tmpdir / '.daecore' / 'index.db',
            embedder_model=DEFAULT_EMBED_MODEL,
            reranker_model=DEFAULT_RERANKER_MODEL,
            sources=(source,),
            fusion=FusionConfig(),
            graph=GraphConfig(),
            prepare_context_patterns=(),
            live_reindex=LiveReindexConfig(enabled=False),
        )
        with self.server._singleton_lock:
            self.server._state._config = cfg

    def tearDown(self):
        _cancel_debounce(self.server)
        with self.server._pending_events_lock:
            self.server._pending_events.clear()
        with self.server._singleton_lock:
            self.server._state._config = None
            self.server._state._searcher = None
        try:
            os.unlink(self.toml_path)
        except OSError:
            pass
        import shutil
        shutil.rmtree(self.tmpdir, ignore_errors=True)

    def _make_delta_result(
        self, inserted=0, deleted=0, unchanged=0, facets_restamped=False,
    ):
        return {
            'action': 'modified',
            'source_path': 'docs/lessons.md',
            'inserted': inserted,
            'deleted': deleted,
            'unchanged': unchanged,
            'chunk_count': inserted + unchanged,
            'inserted_ids': [],
            'deleted_ids': [],
            'facets_restamped': facets_restamped,
        }

    def _make_test_file(self, rel='docs/lessons.md') -> Path:
        p = self.tmpdir / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text('# test')
        return p

    def test_cache_cleared_on_insert(self):
        """When delta returns inserted>0, _cache_clear is called."""
        test_file = self._make_test_file()
        with patch('daecore.retrieval.indexer.delta_update_for_file',
                   return_value=self._make_delta_result(inserted=1)), \
             patch.object(self.server, '_cache_clear') as mock_clear, \
             patch('daecore.server.watcher._append_reindex_event'):
            self.server._apply_delta_event(test_file)
        mock_clear.assert_called_once()

    def test_cache_cleared_on_delete(self):
        """When delta returns deleted>0, _cache_clear is called."""
        test_file = self._make_test_file()
        with patch('daecore.retrieval.indexer.delta_update_for_file',
                   return_value=self._make_delta_result(deleted=1)), \
             patch.object(self.server, '_cache_clear') as mock_clear, \
             patch('daecore.server.watcher._append_reindex_event'):
            self.server._apply_delta_event(test_file)
        mock_clear.assert_called_once()

    def test_cache_not_cleared_on_unchanged(self):
        """When delta returns inserted=0 and deleted=0, _cache_clear is NOT called."""
        test_file = self._make_test_file()
        with patch('daecore.retrieval.indexer.delta_update_for_file',
                   return_value=self._make_delta_result(unchanged=3)), \
             patch.object(self.server, '_cache_clear') as mock_clear, \
             patch('daecore.server.watcher._append_reindex_event'):
            self.server._apply_delta_event(test_file)
        mock_clear.assert_not_called()

    def test_cache_cleared_on_facets_restamped_with_zero_inserts(self):
        """A frontmatter facet flip (inserted=0, deleted=0, facets_restamped=True)
        must still clear the cache — the facet-rowid cache would otherwise serve
        a stale rowid set. inserted/deleted counts alone miss this."""
        test_file = self._make_test_file()
        with patch('daecore.retrieval.indexer.delta_update_for_file',
                   return_value=self._make_delta_result(
                       unchanged=2, facets_restamped=True)), \
             patch.object(self.server, '_cache_clear') as mock_clear, \
             patch('daecore.server.watcher._append_reindex_event'):
            self.server._apply_delta_event(test_file)
        mock_clear.assert_called_once()

    def test_searcher_invalidate_called_on_facets_restamped(self):
        """facets_restamped=True with a live searcher invalidates its caches
        (the facet-rowid cache lives on the searcher instance)."""
        test_file = self._make_test_file()
        mock_searcher = MagicMock()
        with self.server._singleton_lock:
            self.server._state._searcher = mock_searcher
        try:
            with patch('daecore.retrieval.indexer.delta_update_for_file',
                       return_value=self._make_delta_result(
                           unchanged=2, facets_restamped=True)), \
                 patch.object(self.server, '_cache_clear'), \
                 patch('daecore.server.watcher._append_reindex_event'):
                self.server._apply_delta_event(test_file)
            mock_searcher.invalidate_caches.assert_called_once()
        finally:
            with self.server._singleton_lock:
                self.server._state._searcher = None

    def test_searcher_invalidate_called_on_insert(self):
        """When inserted>0, _searcher.invalidate_caches() is called if searcher set."""
        test_file = self._make_test_file()
        mock_searcher = MagicMock()
        with self.server._singleton_lock:
            self.server._state._searcher = mock_searcher
        try:
            with patch('daecore.retrieval.indexer.delta_update_for_file',
                       return_value=self._make_delta_result(inserted=1)), \
                 patch.object(self.server, '_cache_clear'), \
                 patch('daecore.server.watcher._append_reindex_event'):
                self.server._apply_delta_event(test_file)
            mock_searcher.invalidate_caches.assert_called_once()
        finally:
            with self.server._singleton_lock:
                self.server._state._searcher = None

    def test_outside_repo_path_skips_delta(self):
        """A path outside repo_root is skipped -- delta never called."""
        outside_path = Path(tempfile.gettempdir()) / 'outside_repo' / 'file.md'
        with patch('daecore.retrieval.indexer.delta_update_for_file') as mock_delta, \
             patch('daecore.server.watcher._append_reindex_event'):
            self.server._apply_delta_event(outside_path)
        mock_delta.assert_not_called()

    def test_exclude_globs_pre_filter_skips_delta(self):
        """A path matching a source's exclude_globs -> delta not called."""
        from daecore.config import (
            DEFAULT_EMBED_MODEL,
            DEFAULT_RERANKER_MODEL,
            Config,
            FusionConfig,
            GraphConfig,
            LiveReindexConfig,
            SourceConfig,
        )
        # Replace config with a source that excludes 'docs/drafts/*'.
        source = SourceConfig(
            name='docs',
            path='docs',
            recursive=True,
            exclude_globs=('docs/drafts/*',),
        )
        cfg = Config(
            repo_root=self.tmpdir,
            config_path=None,
            index_path=self.tmpdir / '.daecore' / 'index.db',
            embedder_model=DEFAULT_EMBED_MODEL,
            reranker_model=DEFAULT_RERANKER_MODEL,
            sources=(source,),
            fusion=FusionConfig(),
            graph=GraphConfig(),
            prepare_context_patterns=(),
            live_reindex=LiveReindexConfig(enabled=False),
        )
        with self.server._singleton_lock:
            self.server._state._config = cfg

        excluded_file = self._make_test_file('docs/drafts/scratch.md')
        with patch('daecore.retrieval.indexer.delta_update_for_file') as mock_delta, \
             patch('daecore.server.watcher._append_reindex_event'):
            self.server._apply_delta_event(excluded_file)
        mock_delta.assert_not_called()

    def test_delta_exception_logs_error_event(self):
        """When delta_update_for_file raises, an error reindex event is appended."""
        test_file = self._make_test_file()
        appended: list[dict] = []
        # _apply_delta_event calls _append_reindex_event within watcher.py;
        # patch at the watcher module so the call is intercepted.
        with patch('daecore.retrieval.indexer.delta_update_for_file',
                   side_effect=RuntimeError('db locked')), \
             patch('daecore.server.watcher._append_reindex_event',
                   side_effect=lambda e: appended.append(e)):
            self.server._apply_delta_event(test_file)

        self.assertTrue(any(e.get('kind') == 'error' for e in appended))
        err = next(e for e in appended if e.get('kind') == 'error')
        self.assertIn('db locked', err.get('error', ''))


if __name__ == '__main__':
    unittest.main()
