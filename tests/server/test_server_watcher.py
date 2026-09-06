"""Unit tests for daecore.server watcher helpers.

Covers:
  - _is_excluded_by_globs: glob-exclusion edge cases
  - _resolve_watch_specs: one recursive root per registered workspace
  - _enqueue_event: bounded path coalescing and domain routing
  - _drain_pending_events: force-flush of bounded queues
  - _apply_delta_event: cache invalidation, skips, filters, and error handling
"""
from __future__ import annotations

import os
import sys
import tempfile
import unittest
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from tests._helpers.execution_profile import stamp_embedding_execution
from tests._server_test_helpers import (  # noqa: E402
    _cancel_debounce,
    _load_server_with_config,
    _stub_deps,
)

_stub_deps()


def _make_config(
    repo_root: Path,
    sources_raw: list[dict],
):
    """Build a minimal Config with the given source dicts and repo_root."""
    from daecore.config import (
        DEFAULT_EMBED_MODEL,
        DEFAULT_RERANKER_MODEL,
        Config,
        FusionConfig,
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
        live_reindex=LiveReindexConfig(),
    )


# ---------------------------------------------------------------------------
# _is_excluded_by_globs
# ---------------------------------------------------------------------------

class GlobExclusionTests(unittest.TestCase):
    """Tests for _is_excluded_by_globs."""

    def setUp(self):
        self.server, self.toml_path = _load_server_with_config(
            'schema_version = 2\n'
            '[[workspace."ws-test".sources]]\n'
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

    def test_case_behavior_matches_declared_source_expansion(self):
        result = self.server._is_excluded_by_globs(
            'Docs/Lessons.md', ('docs/*',)
        )
        self.assertEqual(
            result,
            os.path.normcase('Docs/Lessons.md')
            == os.path.normcase('docs/Lessons.md'),
        )

    def test_single_star_preserves_legacy_subtree_exclusion(self):
        result = self.server._is_excluded_by_globs(
            'docs/drafts/deep/scratch.md', ('docs/drafts/*',)
        )
        self.assertTrue(result)


# ---------------------------------------------------------------------------
# _resolve_watch_specs
# ---------------------------------------------------------------------------

class ResolveWatchSpecsTests(unittest.TestCase):
    """Corpus and native observers have separate, bounded watch roots."""

    def setUp(self):
        self.tmpdir = Path(tempfile.mkdtemp())
        # Load a throwaway server module; the test calls _resolve_watch_specs
        # directly with hand-built Config objects.
        self.server, self.toml_path = _load_server_with_config(
            'schema_version = 2\n'
            '[[workspace."ws-test".sources]]\nname = "s"\npath = "docs"\n'
        )

    def tearDown(self):
        _cancel_debounce(self.server)
        try:
            os.unlink(self.toml_path)
        except OSError:
            pass
        import shutil
        shutil.rmtree(self.tmpdir, ignore_errors=True)

    def test_corpus_watches_workspace_root_once_regardless_of_source_shape(self):
        (self.tmpdir / 'docs').mkdir()
        cfg = _make_config(self.tmpdir, [
            {'name': 'file', 'path': 'docs/lessons.md'},
            {'name': 'dir', 'path': 'docs', 'recursive': False},
            {'name': 'glob', 'path_glob': 'docs/**/*.md'},
        ])

        with patch('daecore.server.watcher._workspace_config_map', return_value={}):
            specs = self.server._resolve_watch_specs(cfg)
        self.assertEqual(specs, [(self.tmpdir.resolve(), True)])

    def test_missing_workspace_root_is_not_scheduled(self):
        missing = self.tmpdir / 'missing'
        cfg = _make_config(missing, [])
        with patch('daecore.server.watcher._workspace_config_map', return_value={}):
            self.assertEqual(self.server._resolve_watch_specs(cfg), [])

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
            )
            from daecore.sync.consent import grant_install_sources
            source = discover_native_memory_sources(fake_home)[0]
            grant_install_sources([source])
            cfg = _make_config(self.tmpdir, [])
            corpus_specs = self.server._resolve_watch_specs(cfg)
            native_specs = self.server._resolve_native_watch_specs(cfg)

        self.assertNotIn(codex_memory.resolve(), [p for p, _r in corpus_specs])
        self.assertIn(codex_memory.resolve(), [p for p, _r in native_specs])
        self.assertTrue(next(r for p, r in native_specs if p == codex_memory.resolve()))

    def test_periodic_native_memory_sync_thread_starts_once(self):
        """The retention-prune sync loop is daemon-scoped and idempotent."""
        cfg = _make_config(self.tmpdir, [])
        started = []

        class FakeThread:
            def __init__(self, *, target, args=(), name, daemon):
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
    """Integration coverage for routing into the bounded corpus queue."""

    _TOML = (
        'schema_version = 2\n'
        '[live_reindex]\n'
        'quiet_window_ms = 60000\n'
        'max_wait_ms = 60000\n'
        '[[workspace."ws-test".sources]]\n'
        'name = "docs"\n'
        'path = "docs"\n'
    )

    def setUp(self):
        self.server, self.toml_path = _load_server_with_config(self._TOML)
        _cancel_debounce(self.server)
        self.config = self.server._get_config()

    def tearDown(self):
        _cancel_debounce(self.server)
        try:
            os.unlink(self.toml_path)
        except OSError:
            pass

    def test_rapid_events_same_path_coalesce(self):
        """Rapid repeats retain one bounded path and one fixed worker."""
        path = '/repo/docs/lessons.md'
        with (
            patch('daecore.server.watcher._config_for_event_path', return_value=self.config),
            patch('daecore.server.watcher._matching_native_memory_source', return_value=None),
        ):
            for _ in range(10):
                self.server._enqueue_event(path)
        snapshot = self.server._change_queue_snapshot()['corpus']
        self.assertEqual(snapshot.pending_paths, 1)
        self.assertTrue(snapshot.worker_running)

    def test_distinct_paths_share_the_same_worker(self):
        with (
            patch('daecore.server.watcher._config_for_event_path', return_value=self.config),
            patch('daecore.server.watcher._matching_native_memory_source', return_value=None),
        ):
            for index in range(5):
                self.server._enqueue_event(f'/repo/docs/{index}.md')
        snapshot = self.server._change_queue_snapshot()['corpus']
        self.assertEqual(snapshot.pending_paths, 5)
        self.assertTrue(snapshot.worker_running)

    def test_unowned_path_is_not_queued(self):
        with (
            patch('daecore.server.watcher._config_for_event_path', return_value=None),
            patch('daecore.server.watcher._matching_native_memory_source', return_value=None),
        ):
            self.server._enqueue_event('/outside/no-owner.md')
        self.assertIsNone(self.server._change_queue_snapshot()['corpus'])


# ---------------------------------------------------------------------------
# _drain_pending_events
# ---------------------------------------------------------------------------

class DrainPendingEventsTests(unittest.TestCase):
    """Force-flush drains the bounded domain queues."""

    _TOML = (
        'schema_version = 2\n'
        '[[workspace."ws-test".sources]]\n'
        'name = "docs"\n'
        'path = "docs"\n'
    )

    def setUp(self):
        self.server, self.toml_path = _load_server_with_config(self._TOML)
        _cancel_debounce(self.server)
        self.config = self.server._get_config()

    def tearDown(self):
        _cancel_debounce(self.server)
        try:
            os.unlink(self.toml_path)
        except OSError:
            pass

    def test_drain_pending_events_flushes_all_paths(self):
        """Force-flush applies every coalesced path exactly once."""
        paths = ['/repo/docs/a.md', '/repo/docs/b.md']
        called_with = []
        with (
            patch('daecore.server.watcher._config_for_event_path', return_value=self.config),
            patch('daecore.server.watcher._matching_native_memory_source', return_value=None),
            patch('daecore.server.watcher._apply_delta_event',
                  side_effect=lambda p, _config=None: called_with.append(p) or True),
            patch('daecore.server.watcher.read_corpus_pause', create=True, return_value=None),
        ):
            for path in paths:
                self.server._enqueue_event(path)
            self.server._drain_pending_events()

        self.assertCountEqual(
            [Path(p) for p in called_with],
            [Path(p) for p in paths],
        )
        self.assertEqual(self.server._change_queue_snapshot()['corpus'].pending_paths, 0)

    def test_single_enqueued_path_drains_through_the_corpus_queue(self):
        from daecore.server.change_queue import QueueOutcome

        with (
            patch('daecore.server.watcher._matching_native_memory_source', return_value=None),
            patch('daecore.server.watcher._config_for_event_path', return_value=self.config),
            patch('daecore.server.watcher._apply_corpus_queued_event',
                  return_value=QueueOutcome.APPLIED) as apply,
        ):
            self.server._enqueue_event('/repo/docs/a.md')
            self.server._drain_pending_events()
        apply.assert_called_once()
        self.assertEqual(Path(apply.call_args.args[0]), Path('/repo/docs/a.md'))

    def test_drain_pending_events_empty_buffer_is_noop(self):
        """Force-flushing an empty buffer doesn't error and applies zero times."""
        called = []
        with patch('daecore.server.watcher._apply_delta_event',
                   side_effect=lambda p, _config=None: called.append(p)):
            self.server._drain_pending_events()
        self.assertEqual(called, [])


# ---------------------------------------------------------------------------
# _apply_delta_event -- cache-invalidation + boundary cases
# ---------------------------------------------------------------------------

class ApplyDeltaEventTests(unittest.TestCase):
    """Tests for _apply_delta_event cache-invalidation and boundary cases."""

    _TOML = (
        'schema_version = 2\n'
        '[[workspace."ws-test".sources]]\n'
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
        """Replace the singleton config so repo_root == self.tmpdir.

        Also patches _config_for_event_path to return the config directly,
        bypassing the workspace registry lookup. In the global-only world,
        _config_for_event_path requires a registered workspace; these unit tests
        exercise _apply_delta_event in isolation (delta + cache behaviour), not
        the registry dispatch, so patching the resolver is the right seam.
        """
        from daecore.config import (
            DEFAULT_EMBED_MODEL,
            DEFAULT_RERANKER_MODEL,
            Config,
            FusionConfig,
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
            live_reindex=LiveReindexConfig(),
        )
        with self.server._singleton_lock:
            self.server._state._config = cfg
        # Patch _config_for_event_path so it returns cfg without hitting the
        # workspace registry (these tests isolate _apply_delta_event's cache
        # and delta behaviour, not the global dispatch seam).
        self._config_for_event_path_patcher = patch(
            'daecore.server.watcher._config_for_event_path',
            return_value=cfg,
        )
        self._config_for_event_path_patcher.start()

    def tearDown(self):
        _cancel_debounce(self.server)
        with self.server._singleton_lock:
            self.server._state._config = None
            self.server._state._searcher = None
        if hasattr(self, '_config_for_event_path_patcher'):
            self._config_for_event_path_patcher.stop()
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

    def test_searcher_invalidate_called_on_delete(self):
        """deleted>0 invalidates too — an insert-only check misses removals."""
        test_file = self._make_test_file()
        mock_searcher = MagicMock()
        with self.server._singleton_lock:
            self.server._state._searcher = mock_searcher
        try:
            with patch('daecore.retrieval.indexer.delta_update_for_file',
                       return_value=self._make_delta_result(deleted=1)), \
                 patch('daecore.server.watcher._append_reindex_event'):
                self.server._apply_delta_event(test_file)
            mock_searcher.invalidate_caches.assert_called_once()
        finally:
            with self.server._singleton_lock:
                self.server._state._searcher = None

    def test_searcher_not_invalidated_when_nothing_moved(self):
        """The negative case: a pure no-op delta must not invalidate.

        Without this, an unconditional invalidate would pass every positive
        test above while throwing away the searcher's warm facet-rowid state
        on every unchanged file event.
        """
        test_file = self._make_test_file()
        mock_searcher = MagicMock()
        with self.server._singleton_lock:
            self.server._state._searcher = mock_searcher
        try:
            with patch('daecore.retrieval.indexer.delta_update_for_file',
                       return_value=self._make_delta_result(unchanged=3)), \
                 patch('daecore.server.watcher._append_reindex_event'):
                self.server._apply_delta_event(test_file)
            mock_searcher.invalidate_caches.assert_not_called()
        finally:
            with self.server._singleton_lock:
                self.server._state._searcher = None

    def test_unchanged_bytes_skip_the_delta_but_record_the_replay(self):
        """A file the index already projected is answered by the bytes check:
        no delta and no re-admission run, and the reindex row still carries
        the content flag so cold-start telemetry keeps its denominator."""
        test_file = self._make_test_file()
        no_op = {
            **self._make_delta_result(unchanged=3),
            'action': 'no_chunks',
            'content_unchanged': True,
        }
        events = []
        with patch('daecore.retrieval.indexer.unchanged_source_projection',
                   return_value=no_op), \
             patch('daecore.retrieval.indexer.delta_update_for_file',
                   side_effect=AssertionError('the delta must not run')), \
             patch('daecore.retrieval.indexer.delta_update_discovered_file',
                   side_effect=AssertionError('re-admission must not run')), \
             patch('daecore.server.watcher._append_reindex_event',
                   side_effect=events.append):
            self.assertTrue(self.server._apply_delta_event(test_file))
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0]['kind'], 'no_chunks')
        self.assertIs(events[0]['content_unchanged'], True)
        self.assertEqual(events[0]['unchanged'], 3)
        self.assertEqual((events[0]['inserted'], events[0]['deleted']), (0, 0))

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
            live_reindex=LiveReindexConfig(),
        )
        with self.server._singleton_lock:
            self.server._state._config = cfg

        excluded_file = self._make_test_file('docs/drafts/scratch.md')
        # setUp patched _config_for_event_path to the no-exclude config; this test
        # needs ITS exclude_globs config to reach the delta path, so override it.
        with patch('daecore.retrieval.indexer.delta_update_for_file') as mock_delta, \
             patch('daecore.server.watcher._config_for_event_path', return_value=cfg), \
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

    def test_a_sweep_enqueued_path_is_tagged_as_a_replay_once(self):
        """The startup sweep's paths are attributed on apply, then forgotten."""
        test_file = self._make_test_file()
        key = os.path.normcase(str(test_file))
        appended: list[dict] = []
        result = {**self._make_delta_result(unchanged=3), 'content_unchanged': True}
        with patch.object(
            self.server._state, '_startup_replay_pending', {key: 'ws-a'},
        ), patch('daecore.retrieval.indexer.delta_update_for_file',
                 return_value=result), \
             patch('daecore.server.watcher._append_reindex_event',
                   side_effect=lambda e: appended.append(e)):
            self.server._apply_delta_event(test_file)
            self.assertNotIn(key, self.server._state._startup_replay_pending)
            self.server._apply_delta_event(test_file)

        replayed, live = appended
        self.assertIs(replayed.get('replay'), True)
        self.assertIs(replayed.get('content_unchanged'), True)
        self.assertNotIn('replay', live)
        self.assertIs(live.get('content_unchanged'), True)

    def test_a_replay_claim_is_consumed_on_its_first_attempt_even_when_it_retries(self):
        """A claim never outlives the attempt that first reaches the worker.

        A failed attempt returns the retry signal, but the claim is already
        consumed: leaving it pending would let a bounded retry that is later
        exhausted keep the claim for the daemon's whole life and tag a live
        edit of the same path hours later as replay work. The retry counting
        as live work undercounts the cold-start rule; a leaked claim would
        corrupt it.
        """
        test_file = self._make_test_file()
        key = os.path.normcase(str(test_file))
        appended: list[dict] = []
        result = {**self._make_delta_result(unchanged=1), 'content_unchanged': True}
        with patch.object(
            self.server._state, '_startup_replay_pending', {key: 'ws-a'},
        ), patch('daecore.retrieval.indexer.delta_update_for_file',
                 side_effect=[RuntimeError('db locked'), result]), \
             patch('daecore.server.watcher._append_reindex_event',
                   side_effect=lambda e: appended.append(e)):
            self.assertFalse(self.server._apply_delta_event(test_file))
            self.assertNotIn(key, self.server._state._startup_replay_pending)
            self.assertTrue(self.server._apply_delta_event(test_file))

        error, applied = appended
        self.assertEqual(error['kind'], 'error')
        self.assertNotIn('replay', applied)

    def test_a_claim_whose_path_never_reaches_the_worker_is_released_at_routing(self):
        """Every early return in event routing is terminal for the claim."""
        from daecore.server import watcher

        test_file = self._make_test_file()
        key = os.path.normcase(str(test_file))
        with patch.object(
            self.server._state, '_startup_replay_pending', {key: 'ws-a'},
        ), patch('daecore.server.watcher._get_config', return_value=None), \
             patch('daecore.server.watcher._automatic_sync_state',
                   return_value=(False, None)):
            watcher._enqueue_event(str(test_file))
            self.assertNotIn(key, self.server._state._startup_replay_pending)

    def test_a_scope_that_collapses_or_blocks_releases_only_its_own_claims(self):
        """A scope recovery applies its inventory one path at a time and
        consumes those claims itself; whatever it did not reach (a deleted
        path, a path absorbed while the scope was blocked) is released with
        the scope, and another workspace's claims are untouched."""
        from daecore.server import watcher

        with patch.object(
            self.server._state, '_startup_replay_pending',
            {'a': 'ws-a', 'b': 'ws-a', 'c': 'ws-b'},
        ):
            watcher._release_replay_claims('ws-a')
            self.assertEqual(self.server._state._startup_replay_pending, {'c': 'ws-b'})
            with patch('daecore.server.watcher._corpus_index_identity', return_value=None), \
                 patch('daecore.server.watcher._append_reindex_event'):
                watcher._corpus_queue_exhausted('ws-b', 3, 'still failing')
            self.assertEqual(self.server._state._startup_replay_pending, {})

    def test_an_unprojected_delta_carries_no_content_flag(self):
        test_file = self._make_test_file()
        appended: list[dict] = []
        result = {**self._make_delta_result(deleted=2), 'content_unchanged': None}
        with patch('daecore.retrieval.indexer.delta_update_for_file',
                   return_value=result), \
             patch('daecore.server.watcher._append_reindex_event',
                   side_effect=lambda e: appended.append(e)):
            self.server._apply_delta_event(test_file)

        self.assertNotIn('content_unchanged', appended[0])
        self.assertNotIn('replay', appended[0])


class GlobalWatcherDispatchTests(unittest.TestCase):
    """The live watcher must be WORKSPACE-AWARE in global multi-workspace mode.

    In global mode the daemon config is daecore's OWN config (repo_root=
    ~/.daecore). A file event under an absorbed workspace's root must resolve to
    THAT workspace's config (right repo_root + sources + workspace_id) so the
    per-chunk delta scopes to the correct workspace's rows in the shared index —
    not be misattributed to daecore's own corpus or silently dropped.
    """

    def setUp(self):
        self.tmpdir = Path(tempfile.mkdtemp())
        self.home = self.tmpdir / 'home'
        self.home.mkdir()
        # Two absorbed workspaces, each with a docs/ source dir.
        self.repo_a = self.tmpdir / 'alpha'
        self.repo_b = self.tmpdir / 'beta'
        for repo in (self.repo_a, self.repo_b):
            (repo / 'docs').mkdir(parents=True)
            (repo / 'daecore.toml').write_text(
                'schema_version = 1\n\n[[sources]]\nname = "docs"\n'
                'path = "docs"\nrecursive = true\nglob = "*.md"\n',
                encoding='utf-8',
            )
        self.server, self.toml_path = _load_server_with_config(
            'schema_version = 2\n'
            '[[workspace."ws-test".sources]]\nname = "docs"\npath = "docs"\n'
        )
        # Reset the per-process workspace-config cache between tests.
        with self.server._state._singleton_lock:
            self.server._state._watcher_workspace_configs = None

    def tearDown(self):
        _cancel_debounce(self.server)
        with self.server._state._singleton_lock:
            self.server._state._config = None
            self.server._state._watcher_workspace_configs = None
        try:
            os.unlink(self.toml_path)
        except OSError:
            pass
        import shutil
        shutil.rmtree(self.tmpdir, ignore_errors=True)

    def _register_workspaces(self):
        from daecore.workspace import identity as ident
        from daecore.workspace.registry import WorkspaceEntry, register_workspace
        from tests._authority_fixtures import (
            docs_source_stanza,
            sync_authority_with_registry,
        )
        ids = {}
        for repo in (self.repo_a, self.repo_b):
            resolved = ident.normalize_root(repo)
            workspace_id = ident.mint_workspace_id(ids.values())
            register_workspace(WorkspaceEntry(
                workspace_id=workspace_id,
                display_name=ident.default_display_name(resolved),
                root_path=str(resolved),
                added_at='2026-06-20T00:00:00Z',
            ))
            ids[repo] = workspace_id
        # Each workspace's declared docs source lives in its authority
        # stanza (the repo daecore.toml written above is inert).
        sync_authority_with_registry(
            {wsid: docs_source_stanza(wsid) for wsid in ids.values()},
            home=self.home,
        )
        return ids

    def _global_daemon_cfg(self):
        """A daemon-style GLOBAL config: daecore's own repo_root + shared index."""
        from daecore.config import (
            DEFAULT_EMBED_MODEL,
            DEFAULT_RERANKER_MODEL,
            Config,
            FusionConfig,
            LiveReindexConfig,
        )
        return Config(
            repo_root=self.home,
            config_path=None,
            index_path=self.home / 'index.db',
            embedder_model=DEFAULT_EMBED_MODEL,
            reranker_model=DEFAULT_RERANKER_MODEL,
            sources=(),
            fusion=FusionConfig(),
            live_reindex=LiveReindexConfig(),
            is_global=True,
        )

    def test_config_for_event_path_resolves_owning_workspace(self):
        """A file under workspace A resolves to A's config: A's repo_root +
        A's workspace_id + the SHARED global index path."""
        from unittest.mock import patch
        ids = None
        with patch.dict(os.environ, {'DAECORE_HOME': str(self.home)}):
            ids = self._register_workspaces()
            global_cfg = self._global_daemon_cfg()
            with self.server._state._singleton_lock:
                self.server._state._config = global_cfg
                self.server._state._watcher_workspace_configs = None
            file_a = self.repo_a / 'docs' / 'notes.md'
            file_a.write_text('# A')
            cfg_a = self.server._config_for_event_path(file_a)

        self.assertIsNotNone(cfg_a)
        self.assertEqual(cfg_a.workspace_id, ids[self.repo_a])
        # Pinned to the SHARED global index, not the repo-local one.
        self.assertEqual(Path(cfg_a.index_path), self.home / 'index.db')
        self.assertEqual(Path(cfg_a.repo_root).resolve(), self.repo_a.resolve())
        self.assertTrue(cfg_a.is_global)

    def test_config_for_event_path_distinguishes_two_workspaces(self):
        """Same-relative-path files in A and B resolve to DIFFERENT workspace
        configs (different workspace_id + repo_root)."""
        from unittest.mock import patch
        with patch.dict(os.environ, {'DAECORE_HOME': str(self.home)}):
            ids = self._register_workspaces()
            with self.server._state._singleton_lock:
                self.server._state._config = self._global_daemon_cfg()
                self.server._state._watcher_workspace_configs = None
            cfg_a = self.server._config_for_event_path(
                self.repo_a / 'docs' / 'notes.md'
            )
            cfg_b = self.server._config_for_event_path(
                self.repo_b / 'docs' / 'notes.md'
            )
        self.assertEqual(cfg_a.workspace_id, ids[self.repo_a])
        self.assertEqual(cfg_b.workspace_id, ids[self.repo_b])
        self.assertNotEqual(cfg_a.workspace_id, cfg_b.workspace_id)

    def test_config_for_event_path_unowned_path_returns_none(self):
        """A path under no registered workspace resolves to None (skip), never
        misattributed to daecore's own corpus."""
        from unittest.mock import patch
        with patch.dict(os.environ, {'DAECORE_HOME': str(self.home)}):
            self._register_workspaces()
            with self.server._state._singleton_lock:
                self.server._state._config = self._global_daemon_cfg()
                self.server._state._watcher_workspace_configs = None
            stray = self.tmpdir / 'unrelated' / 'x.md'
            stray.parent.mkdir(parents=True)
            stray.write_text('# stray')
            cfg = self.server._config_for_event_path(stray)
        self.assertIsNone(cfg)

    def test_resolve_watch_specs_enumerates_all_workspaces(self):
        """In global mode the watch specs must cover EVERY registered
        workspace's source dir, not just daecore's own."""
        from unittest.mock import patch
        with patch.dict(os.environ, {'DAECORE_HOME': str(self.home)}):
            self._register_workspaces()
            with self.server._state._singleton_lock:
                self.server._state._config = self._global_daemon_cfg()
                self.server._state._watcher_workspace_configs = None
            specs = self.server._resolve_watch_specs(self._global_daemon_cfg())
        watched = {p.resolve() for p, _r in specs}
        self.assertIn(self.repo_a.resolve(), watched)
        self.assertIn(self.repo_b.resolve(), watched)

    def test_apply_delta_event_scopes_edit_to_owning_workspace(self):
        """END-TO-END: a live file event under workspace A re-indexes ONLY A's
        rows in the shared global index — B's same-relative-path chunk survives.

        This closes the glue between resolution (_config_for_event_path) and the
        workspace-aware delta (delta_update_for_file) on the real watcher entry
        point. A revert of _apply_delta_event to the daemon _get_config() would
        clobber B's chunk and fail here.
        """
        from unittest.mock import patch

        from daecore import storage
        from daecore.retrieval import indexer

        class _FakeEmbedder:
            def embed(self, texts, batch_size=None, parallel=None):  # noqa: ARG002
                for _ in texts:
                    yield [0.0] * 768

        with patch.dict(os.environ, {'DAECORE_HOME': str(self.home)}):
            ids = self._register_workspaces()
            global_cfg = self._global_daemon_cfg()
            shared_index = self.home / 'index.db'
            global_cfg = global_cfg.__class__(
                **{**global_cfg.__dict__, 'index_path': shared_index}
            )
            with self.server._state._singleton_lock:
                self.server._state._config = global_cfg
                self.server._state._watcher_workspace_configs = None

            from tests._helpers.ingestion import seed_indexed_document

            conn = storage.open_db(str(shared_index))
            try:
                storage.init_schema(conn, embed_dim=768)
                from tests._helpers.chunk_geometry import (
                    character_geometry,
                    stamp_geometry_meta,
                )
                geometry = character_geometry()
                stamp_geometry_meta(conn, geometry)
                stamp_embedding_execution(conn)
                for repo, wsid, head in (
                    (self.repo_a, ids[self.repo_a], 'Alpha'),
                    (self.repo_b, ids[self.repo_b], 'Beta'),
                ):
                    content = (
                        f"## {head}\n\nSection body long enough to clear the "
                        f"chunking threshold for {head}."
                    )
                    document = repo / 'docs' / 'notes.md'
                    workspace_config = self.server._config_for_event_path(document)
                    self.assertIsNotNone(workspace_config)
                    source = next(
                        item
                        for item in workspace_config.sources
                        if item.origin == 'declared'
                    )
                    seed_indexed_document(
                        conn,
                        config=workspace_config,
                        source=source,
                        document=document,
                        content=content,
                        section_path=head,
                        workspace_id=wsid,
                    )
                conn.commit()
            finally:
                conn.close()

            def _b_row():
                c = storage.open_db(str(shared_index))
                try:
                    return c.execute(
                        "SELECT id, content FROM chunks "
                        "WHERE source_path = ? AND workspace_id = ?",
                        ('docs/notes.md', ids[self.repo_b]),
                    ).fetchall()
                finally:
                    c.close()

            b_before = _b_row()
            self.assertEqual(len(b_before), 1)

            # Edit A's file and fire the real watcher entry point.
            file_a = self.repo_a / 'docs' / 'notes.md'
            file_a.write_text(
                "## Alpha2\n\nReplacement body content long enough to clear the "
                "chunking threshold after the edit."
            )
            with patch(
                'daecore.server.lifecycle._resident_delta_embedder',
                return_value=_FakeEmbedder(),
            ), patch.object(
                indexer, '_load_ingest_classifier', return_value=None,
            ), patch(
                'daecore.retrieval.build.identity.passage_geometry_for_config',
                return_value=geometry,
            ), patch(
                'daecore.server.watcher._append_reindex_event'
            ):
                self.server._apply_delta_event(file_a)

            # A's chunk was replaced (new content present); B is byte-identical.
            c = storage.open_db(str(shared_index))
            try:
                a_rows = c.execute(
                    "SELECT content FROM chunks "
                    "WHERE source_path = ? AND workspace_id = ?",
                    ('docs/notes.md', ids[self.repo_a]),
                ).fetchall()
            finally:
                c.close()
            self.assertTrue(any('Alpha2' in r[0] for r in a_rows))
            self.assertEqual(_b_row(), b_before)

    def test_unabsorbed_path_returns_none(self):
        """Single-repo mode is gone. A file under a path that is NOT in the
        workspace registry resolves to None — un-absorbed edits are not indexed."""
        from unittest.mock import patch
        # No workspaces registered (empty DAECORE_HOME) -> any path returns None.
        with patch.dict(os.environ, {'DAECORE_HOME': str(self.home)}):
            with self.server._state._singleton_lock:
                self.server._state._config = self._global_daemon_cfg()
                self.server._state._watcher_workspace_configs = None
            cfg = self.server._config_for_event_path(self.repo_a / 'docs' / 'x.md')
        self.assertIsNone(cfg)


# ---------------------------------------------------------------------------
# _native_sync_event -- schema-valid emission
# ---------------------------------------------------------------------------
class NativeSyncEventShapeTests(unittest.TestCase):
    """The built event must pass the reindex_events schema.

    The validator drops a non-conforming event silently by design, so the
    schema fit is pinned here at the builder rather than downstream.
    """

    @staticmethod
    def _report():
        from types import SimpleNamespace
        return SimpleNamespace(
            records_imported=1,
            records_updated=2,
            records_withdrawn=0,
            records_pending_removal=0,
            transient_unavailable_sources=0,
            skipped_unchanged=3,
            errors=[],
            stage_ms={'read': 1.25, 'parse': 0.5, 'compare': 2.0},
            unchanged_replays=1,
        )

    def test_count_reports_produce_schema_valid_events(self):
        from daecore.observability.semconv import validate_event_record

        event = self.server_module()._native_sync_event(
            self._report(), 'native-memory', 5,
        )
        full = {'ts': '2026-07-29T00:00:00.000Z', **event}
        issues = validate_event_record(
            'reindex_events', full, file='reindex_events.jsonl',
        )
        self.assertEqual([issue.message for issue in issues], [])
        # Substage telemetry rides the same event, content-free.
        self.assertEqual(event['substages'], {'compare': 2.0, 'parse': 0.5, 'read': 1.25})
        self.assertEqual(event['unchanged_replays'], 1)

    def test_watcher_queue_pause_and_native_lifecycle_events_are_schema_valid(self):
        from daecore.observability.semconv import validate_event_record

        cases = [
            {
                'kind': 'watcher_overflow', 'scope': 'ws-a',
                'dropped_paths': 4, 'recovery': 'workspace-inventory-rescan',
            },
            {
                'kind': 'watcher_recovered', 'scope': 'ws-a',
                'recovery': 'workspace-inventory-rescan', 'path_count': 12,
            },
            {
                'kind': 'native_watcher_overflow', 'scope': 'native-a',
                'dropped_paths': 2, 'recovery': 'native-source-reconciliation',
            },
            {
                'kind': 'native_watcher_recovered', 'scope': 'native-a',
                'recovery': 'native-source-reconciliation',
            },
            {
                'kind': 'watcher_paused', 'scope': 'ws-a',
                'reason': 'passage_geometry_drift',
                'detail': 'geometry changed',
                'required_action': 'daecore refresh --all', 'pid': 42,
            },
            {
                'kind': 'native_watcher_started', 'pid': 42,
                'watch_count': 1, 'requested_watch_count': 2,
            },
            {'kind': 'native_watcher_failed', 'pid': 42, 'error': 'stopped'},
        ]
        for event in cases:
            full = {'ts': '2026-08-06T00:00:00.000Z', **event}
            issues = validate_event_record(
                'reindex_events', full, file='reindex_events.jsonl',
            )
            self.assertEqual([issue.message for issue in issues], [], event)

    @staticmethod
    def server_module():
        from daecore.server import watcher
        return watcher


class ProductionWatcherArchitectureTests(unittest.TestCase):
    """Scale and authority contracts that the prior per-source design missed."""

    def setUp(self):
        self.tmpdir = Path(tempfile.mkdtemp())
        self.server, self.toml_path = _load_server_with_config(
            'schema_version = 2\n'
            '[[workspace."ws-test".sources]]\nname = "s"\npath = "docs"\n'
        )

    def tearDown(self):
        self.server._close_change_queues()
        _cancel_debounce(self.server)
        try:
            os.unlink(self.toml_path)
        except OSError:
            pass
        import shutil
        shutil.rmtree(self.tmpdir, ignore_errors=True)

    def test_watch_specs_scale_with_workspaces_not_source_directories(self):
        roots = [self.tmpdir / 'alpha', self.tmpdir / 'beta']
        configs = {}
        for index, root in enumerate(roots):
            for name in ('docs', 'notes', 'plans'):
                (root / name).mkdir(parents=True, exist_ok=True)
            cfg = _make_config(root, [
                {'name': 'docs', 'path': 'docs', 'recursive': True},
                {'name': 'notes', 'path': 'notes', 'recursive': True},
                {'name': 'plans', 'path': 'plans', 'recursive': True},
            ])
            configs[f'ws-{index}'] = replace(cfg, workspace_id=f'ws-{index}')

        with patch(
            'daecore.server.watcher._workspace_config_map', return_value=configs,
        ):
            specs = self.server._resolve_watch_specs(next(iter(configs.values())))

        self.assertEqual(
            specs,
            [(root.resolve(), True) for root in roots],
        )

    def test_enqueue_uses_one_fixed_queue_not_one_timer_per_path(self):
        root = self.tmpdir / 'workspace'
        root.mkdir()
        cfg = replace(_make_config(root, []), workspace_id='ws-a')

        with patch(
            'daecore.server.watcher._config_for_event_path', return_value=cfg,
        ), patch(
            'daecore.server.watcher._matching_native_memory_source', return_value=None,
        ), patch.object(
            self.server.threading,
            'Timer',
            side_effect=AssertionError('per-path timers are forbidden'),
        ):
            for index in range(100):
                self.server._enqueue_event(str(root / f'{index}.md'))

        snapshot = self.server._change_queue_snapshot()['corpus']
        self.assertEqual(snapshot.pending_paths, 100)
        self.assertTrue(snapshot.worker_running)

    def test_native_event_uses_native_authority_not_live_reindex_authority(self):
        source = object()
        admitted_names = []

        @contextmanager
        def _admit(name):
            admitted_names.append(name)
            yield True

        with patch(
            'daecore.daemon.maintenance.quiescence.background_mutation_unit',
            side_effect=_admit,
        ), patch(
            'daecore.server.watcher._apply_native_memory_event',
        ) as apply_native:
            self.server._apply_native_queued_event(
                'native.md',
                'native-source',
                source,
            )

        self.assertEqual(admitted_names, ['native-memory-sync'])
        apply_native.assert_called_once_with(Path('native.md'), source)

    def test_corpus_and_native_handlers_do_not_claim_each_others_events(self):
        corpus = self.server._make_watcher_handler()
        native = self.server._make_native_watcher_handler()
        with patch(
            'daecore.server.watcher._is_native_memory_event_path', return_value=True,
        ):
            self.assertFalse(corpus._accept('memory.md'))
            self.assertTrue(native._accept('memory.md'))

        with patch(
            'daecore.server.watcher._is_native_memory_event_path', return_value=False,
        ):
            self.assertFalse(native._accept('docs/guide.md'))


def test_reconcile_workspace_availability_requests_rebuild(
    monkeypatch, tmp_path,
):
    """`daecore enable <ws>` requests the canonical cache-aware rebuild.

    Watch coverage is extended only after that rebuild publishes, when the
    served routing view and authority agree.
    """
    from types import SimpleNamespace

    from daecore.server import _state, watcher

    root_a = tmp_path / "a"
    root_b = tmp_path / "b"
    root_a.mkdir()
    root_b.mkdir()

    entry_a = SimpleNamespace(
        workspace_id="ws-a", root_path=str(root_a), disabled=False,
    )
    entry_b = SimpleNamespace(
        workspace_id="ws-b", root_path=str(root_b), disabled=False,
    )
    fake_registry = SimpleNamespace(
        enabled_workspaces=lambda: (entry_a, entry_b),
    )
    scheduled = []
    observer = SimpleNamespace(
        schedule=lambda handler, path, recursive: scheduled.append(
            (path, recursive)
        ),
    )
    rebuilds = []

    monkeypatch.setattr(_state, "_watcher_started", True)
    monkeypatch.setattr(_state, "_watcher_observer", observer)
    monkeypatch.setattr(_state, "_watcher_handler", object())
    monkeypatch.setattr(_state, "_watcher_root_config", object())
    monkeypatch.setattr(
        _state,
        "_watcher_scheduled_paths",
        {str(root_a).replace("\\", "/").lower()},
    )
    monkeypatch.setattr(watcher, "_cached_registry", lambda: fake_registry)
    monkeypatch.setattr(
        watcher, "_workspace_config_map", lambda: {"ws-a": object(), "ws-b": object()},
    )
    monkeypatch.setattr(
        watcher,
        "_resolve_watch_specs",
        lambda _cfg: [(root_a, True), (root_b, True)],
    )
    monkeypatch.setattr(
        watcher, "_stat_identity", lambda _p: (1, 2),
    )
    monkeypatch.setattr(
        watcher,
        "_availability_memo",
        {"identity": None, "available": {"ws-a"}},
    )

    watcher.reconcile_workspace_availability(
        on_available=lambda scope: rebuilds.append(scope),
    )

    assert scheduled == []
    assert rebuilds == ["ws-b"]
    # A second call with the unchanged registry identity is a no-op.
    watcher.reconcile_workspace_availability(
        on_available=lambda scope: rebuilds.append(scope),
    )
    assert scheduled == []
    assert rebuilds == ["ws-b"]


def test_reconcile_detects_workspace_root_return_without_a_running_file_watcher(
    monkeypatch, tmp_path,
):
    from types import SimpleNamespace

    from daecore.server import _state, watcher

    root = tmp_path / 'workspace'
    entry = SimpleNamespace(
        workspace_id='ws-returned', root_path=str(root), disabled=False,
    )
    registry = SimpleNamespace(enabled_workspaces=lambda: (entry,))
    monkeypatch.setattr(_state, '_watcher_started', False)
    monkeypatch.setattr(watcher, '_cached_registry', lambda: registry)
    monkeypatch.setattr(watcher, '_stat_identity', lambda _p: (1, 2))
    monkeypatch.setattr(
        watcher,
        '_availability_memo',
        {
            'identity': ((1, 2), (('ws-returned', False),)),
            'available': set(),
        },
    )
    root.mkdir()
    rebuilds = []

    watcher.reconcile_workspace_availability(
        on_available=lambda scope: rebuilds.append(scope),
    )

    assert rebuilds == ['ws-returned']


def test_availability_transition_waits_until_a_rebuild_callback_exists(
    monkeypatch, tmp_path,
):
    """The early serve tick must not consume a returned-root transition."""
    from types import SimpleNamespace

    from daecore.server import watcher

    root = tmp_path / 'workspace'
    entry = SimpleNamespace(
        workspace_id='ws-returned', root_path=str(root), disabled=False,
    )
    registry = SimpleNamespace(enabled_workspaces=lambda: (entry,))
    old_identity = ((1, 2), (('ws-returned', False),))
    monkeypatch.setattr(watcher, '_cached_registry', lambda: registry)
    monkeypatch.setattr(watcher, '_stat_identity', lambda _p: (1, 2))
    monkeypatch.setattr(
        watcher,
        '_availability_memo',
        {'identity': old_identity, 'available': set()},
    )
    root.mkdir()

    assert watcher.reconcile_workspace_availability(on_available=None) == ()
    assert watcher._availability_memo == {
        'identity': old_identity,
        'available': set(),
    }

    rebuilds = []
    assert watcher.reconcile_workspace_availability(
        on_available=rebuilds.append,
    ) == ('ws-returned',)
    assert rebuilds == ['ws-returned']


def test_unchanged_availability_retries_a_watcher_start_after_publication(
    monkeypatch, tmp_path,
):
    from types import SimpleNamespace

    from daecore.server import _state, watcher

    root = tmp_path / 'workspace'
    root.mkdir()
    entry = SimpleNamespace(
        workspace_id='ws-a', root_path=str(root), disabled=False,
    )
    registry = SimpleNamespace(enabled_workspaces=lambda: (entry,))
    identity = ((1, 2), (('ws-a', True),))
    monkeypatch.setattr(_state, '_watcher_started', False)
    monkeypatch.setattr(_state, '_first_build_in_progress', False)
    monkeypatch.setattr(watcher, '_cached_registry', lambda: registry)
    monkeypatch.setattr(watcher, '_stat_identity', lambda _p: (1, 2))
    monkeypatch.setattr(
        watcher,
        '_availability_memo',
        {'identity': identity, 'available': {'ws-a'}},
    )
    monkeypatch.setattr(
        watcher, '_workspace_config_map', lambda: {'ws-a': object()},
    )
    starts = []
    monkeypatch.setattr(
        watcher, '_ensure_corpus_watch_coverage', lambda: starts.append(True),
    )

    watcher.reconcile_workspace_availability(on_available=lambda _scope: None)

    assert starts == [True]


def test_buffered_corpus_event_for_disabled_workspace_drops(monkeypatch):
    """Work already queued when `daecore disable <ws>` lands must DROP at
    drain time — a fence can hold deferred events for minutes, and applying
    them afterwards would index a workspace the operator turned off."""
    from types import SimpleNamespace

    from daecore.server import watcher
    from daecore.server.change_queue import QueueOutcome

    entry = SimpleNamespace(workspace_id="ws-off", disabled=True)
    registry = SimpleNamespace(get=lambda scope: entry if scope == "ws-off" else None)
    monkeypatch.setattr(watcher, "_cached_registry", lambda: registry)
    applied = []
    monkeypatch.setattr(
        watcher, "_apply_delta_event", lambda *a, **k: applied.append(a) or True,
    )

    outcome = watcher._apply_corpus_queued_event("C:/x/doc.md", "ws-off", object())

    assert outcome is QueueOutcome.DROP
    assert applied == []


def test_scope_recovery_for_disabled_workspace_drops(monkeypatch):
    """An enable-then-disable in quick succession must not run the queued
    full-inventory rescan for the re-disabled workspace."""
    from types import SimpleNamespace

    from daecore.server import watcher
    from daecore.server.change_queue import QueueOutcome

    entry = SimpleNamespace(workspace_id="ws-off", disabled=True)
    registry = SimpleNamespace(get=lambda scope: entry if scope == "ws-off" else None)
    monkeypatch.setattr(watcher, "_cached_registry", lambda: registry)
    monkeypatch.setattr(
        watcher,
        "_workspace_inventory_paths",
        lambda _cfg: pytest.fail("inventory walked for a disabled workspace"),
    )

    outcome = watcher._recover_corpus_scope("ws-off", object())

    assert outcome is QueueOutcome.DROP


def test_paused_corpus_event_is_deferred_until_the_pause_clears(monkeypatch):
    from types import SimpleNamespace

    from daecore.server import watcher
    from daecore.server.change_queue import QueueOutcome

    entry = SimpleNamespace(workspace_id='ws-on', disabled=False)
    registry = SimpleNamespace(get=lambda _scope: entry)
    monkeypatch.setattr(watcher, '_cached_registry', lambda: registry)
    monkeypatch.setattr(
        'daecore.server.watcher_state.read_corpus_pause',
        lambda **_kwargs: SimpleNamespace(reason='global_config_invalid'),
    )
    monkeypatch.setattr(
        watcher,
        '_apply_delta_event',
        lambda *_a, **_k: pytest.fail('paused work was applied'),
    )

    outcome = watcher._apply_corpus_queued_event(
        'C:/x/doc.md', 'ws-on', object(),
    )

    assert outcome is QueueOutcome.DEFER


def test_paused_scope_recovery_defers_before_walking_the_inventory(monkeypatch):
    from types import SimpleNamespace

    from daecore.server import watcher
    from daecore.server.change_queue import QueueOutcome

    entry = SimpleNamespace(workspace_id='ws-on', disabled=False)
    registry = SimpleNamespace(get=lambda _scope: entry)
    monkeypatch.setattr(watcher, '_cached_registry', lambda: registry)
    monkeypatch.setattr(
        'daecore.server.watcher_state.read_corpus_pause',
        lambda **_kwargs: SimpleNamespace(reason='global_config_invalid'),
    )
    monkeypatch.setattr(
        watcher,
        '_workspace_inventory_paths',
        lambda _cfg: pytest.fail('paused recovery walked the workspace'),
    )

    outcome = watcher._recover_corpus_scope('ws-on', object())

    assert outcome is QueueOutcome.DEFER


def test_watcher_exclude_glob_preserves_nested_subtree_semantics():
    from daecore.server import watcher

    assert watcher._is_excluded_by_globs(
        'archive/2024/notes.md', ('archive/*',),
    ) is True


def test_enabled_workspace_event_still_applies(monkeypatch):
    """The disabled-scope guard must not eat live work: an enabled (or
    path-shaped, single-repo) scope proceeds to the delta apply."""
    from types import SimpleNamespace

    from daecore.server import watcher
    from daecore.server.change_queue import QueueOutcome

    entry = SimpleNamespace(workspace_id="ws-on", disabled=False)
    registry = SimpleNamespace(get=lambda scope: entry if scope == "ws-on" else None)
    monkeypatch.setattr(watcher, "_cached_registry", lambda: registry)
    monkeypatch.setattr(
        "daecore.server.watcher_state.read_corpus_pause", lambda **_k: None,
    )
    monkeypatch.setattr(watcher, "_apply_delta_event", lambda *a, **k: True)

    class _Admitted:
        def __enter__(self):
            return True

        def __exit__(self, *exc):
            return False

    monkeypatch.setattr(
        "daecore.daemon.maintenance.quiescence.background_mutation_unit",
        lambda _name: _Admitted(),
    )

    outcome = watcher._apply_corpus_queued_event("C:/x/doc.md", "ws-on", object())

    assert outcome is QueueOutcome.APPLIED


class ModifiedEventIdentityGateTests(unittest.TestCase):
    """A modified notification whose file kept its size and mtime is dropped
    at the handler: Windows reports a last-access update as a modification,
    so without the gate every first read of a source file arrives as an edit."""

    def setUp(self):
        from daecore.server import watcher

        self.watcher = watcher
        self.tmpdir = Path(tempfile.mkdtemp())
        self.path = self.tmpdir / 'lessons.md'
        self.path.write_text('# one')
        self._settle(self.path)

    def tearDown(self):
        import shutil

        shutil.rmtree(self.tmpdir, ignore_errors=True)

    @staticmethod
    def _settle(path):
        """Age the file past the coarse-timestamp window a fresh write gets."""
        aged = os.stat(path).st_mtime - 60
        os.utime(path, (aged, aged))

    @staticmethod
    def _event(path, *, is_directory=False):
        from types import SimpleNamespace

        return SimpleNamespace(
            src_path=str(path), dest_path=str(path), is_directory=is_directory,
        )

    def _admitted_modifications(self, handler) -> tuple[int, int]:
        with patch.object(self.watcher, '_enqueue_event') as enqueue, \
             patch.object(handler, '_accept', return_value=True):
            handler.on_modified(self._event(self.path))
            handler.on_modified(self._event(self.path))
            first = enqueue.call_count
            self.path.write_text('# one and two')
            self._settle(self.path)
            handler.on_modified(self._event(self.path))
            return first, enqueue.call_count

    def test_corpus_handler_admits_only_an_identity_change(self):
        first, then = self._admitted_modifications(self.watcher._make_watcher_handler())
        self.assertEqual((first, then), (1, 2))

    def test_native_handler_applies_the_same_gate(self):
        first, then = self._admitted_modifications(
            self.watcher._make_native_watcher_handler(),
        )
        self.assertEqual((first, then), (1, 2))

    def test_a_fresh_write_is_admitted_until_it_settles(self):
        """FAT, exFAT, and some shares round mtime to whole seconds, so two
        same-size saves inside one tick share an identity; a file written
        moments ago is admitted and the bytes check settles it."""
        handler = self.watcher._make_watcher_handler()
        self.path.write_text('# one')
        with patch.object(self.watcher, '_enqueue_event') as enqueue, \
             patch.object(handler, '_accept', return_value=True):
            handler.on_modified(self._event(self.path))
            handler.on_modified(self._event(self.path))
        self.assertEqual(enqueue.call_count, 2)

    def test_an_unaccepted_path_costs_no_stat_and_no_entry(self):
        handler = self.watcher._make_watcher_handler()
        with patch.object(self.watcher, '_enqueue_event') as enqueue, \
             patch.object(handler, '_accept', return_value=False), \
             patch.object(self.watcher, '_stat_identity') as stat:
            handler.on_modified(self._event(self.path))
        self.assertEqual(enqueue.call_count, 0)
        stat.assert_not_called()
        self.assertEqual(handler._gate._seen, {})

    def test_two_observers_gate_the_same_file_independently(self):
        corpus = self.watcher._make_watcher_handler()
        native = self.watcher._make_native_watcher_handler()
        with patch.object(self.watcher, '_enqueue_event') as enqueue, \
             patch.object(corpus, '_accept', return_value=True), \
             patch.object(native, '_accept', return_value=True):
            corpus.on_modified(self._event(self.path))
            native.on_modified(self._event(self.path))
        self.assertEqual(enqueue.call_count, 2)

    def test_a_directory_deletion_forgets_every_child(self):
        handler = self.watcher._make_watcher_handler()
        with patch.object(self.watcher, '_enqueue_event') as enqueue, \
             patch.object(handler, '_accept', return_value=True):
            handler.on_modified(self._event(self.path))
            self.assertEqual(len(handler._gate._seen), 1)
            handler.on_deleted(self._event(self.tmpdir, is_directory=True))
            self.assertEqual(handler._gate._seen, {})
            handler.on_modified(self._event(self.path))
        self.assertEqual(enqueue.call_count, 2)

    def test_a_deletion_forgets_the_identity_so_a_recreation_is_admitted(self):
        handler = self.watcher._make_watcher_handler()
        with patch.object(self.watcher, '_enqueue_event') as enqueue, \
             patch.object(handler, '_accept', return_value=True), \
             patch.object(handler, '_accept_deleted', return_value=True):
            handler.on_modified(self._event(self.path))
            identity = self.watcher._stat_identity(self.path)
            self.path.unlink()
            handler.on_deleted(self._event(self.path))
            self.path.write_text('# one')
            os.utime(self.path, ns=(identity[0], identity[0]))  # same size and mtime
            handler.on_modified(self._event(self.path))
        self.assertEqual(enqueue.call_count, 3)


@unittest.skipUnless(sys.platform == 'win32', 'the notification mask is a Windows contract')
class WindowsNotifyMaskTests(unittest.TestCase):
    def test_observer_mask_reports_edits_creations_and_renames_only(self):
        from watchdog.observers import winapi

        from daecore.server import watcher

        original = winapi.WATCHDOG_FILE_NOTIFY_FLAGS
        try:
            watcher._narrow_windows_notify_flags()
            mask = winapi.WATCHDOG_FILE_NOTIFY_FLAGS
            for name in (
                'FILE_NOTIFY_CHANGE_LAST_ACCESS',
                'FILE_NOTIFY_CHANGE_ATTRIBUTES',
                'FILE_NOTIFY_CHANGE_SECURITY',
            ):
                self.assertEqual(mask & getattr(winapi, name), 0, name)
            for name in (
                'FILE_NOTIFY_CHANGE_LAST_WRITE',
                'FILE_NOTIFY_CHANGE_SIZE',
                'FILE_NOTIFY_CHANGE_FILE_NAME',
                'FILE_NOTIFY_CHANGE_DIR_NAME',
                'FILE_NOTIFY_CHANGE_CREATION',
            ):
                self.assertNotEqual(mask & getattr(winapi, name), 0, name)
            # The directory read must consume the module global by name, or
            # narrowing it would leave the running observer on the old mask.
            self.assertIn(
                'WATCHDOG_FILE_NOTIFY_FLAGS',
                winapi.read_directory_changes.__code__.co_names,
            )
        finally:
            winapi.WATCHDOG_FILE_NOTIFY_FLAGS = original


if __name__ == '__main__':
    unittest.main()
