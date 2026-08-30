"""daecore.server regression tests."""
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from tests._server_test_helpers import (  # noqa: E402
    _BASIC_TOML,
    _load_server_with_config,
    _stub_deps,
)

_stub_deps()

class RefreshArchiveGuardTests(unittest.TestCase):
    """NF-5: refresh_archive over MCP must require DAECORE_MCP_ALLOW_REFRESH=1.

    Prompt-injected agent calling refresh_archive should be a no-op with
    a clear error string, not a free DoS / corpus-swap vector.
    """
    def setUp(self):
        self._old = os.environ.pop('DAECORE_MCP_ALLOW_REFRESH', None)
        # Run the tool guard INLINE, with no execution deadline.
        #
        # `refresh_archive` is wrapped by `mcp_tool_guard`, which normally runs
        # the tool body on a one-worker ThreadPoolExecutor under a 30s
        # deadline. On expiry the guard raises McpError to the caller and walks
        # away: a running future cannot be cancelled, so the worker keeps
        # going. On a loaded host `test_opt_in_lets_it_through`'s real rebuild
        # crosses that deadline, its test passes on the McpError, and the
        # orphaned `daecore-mcp-refresh_archive_0` thread then publishes a
        # generation (activation marker + pointer) into this test's
        # already-abandoned home — landing inside a LATER test's assertions
        # about index publication. A zero timeout runs the identical guarded
        # body on this thread, so nothing outlives the test that started it.
        self._old_timeout = os.environ.get('DAECORE_MCP_TOOL_TIMEOUT_SEC')
        os.environ['DAECORE_MCP_TOOL_TIMEOUT_SEC'] = '0'

    def tearDown(self):
        if self._old is not None:
            os.environ['DAECORE_MCP_ALLOW_REFRESH'] = self._old
        else:
            os.environ.pop('DAECORE_MCP_ALLOW_REFRESH', None)
        if self._old_timeout is not None:
            os.environ['DAECORE_MCP_TOOL_TIMEOUT_SEC'] = self._old_timeout
        else:
            os.environ.pop('DAECORE_MCP_TOOL_TIMEOUT_SEC', None)

    def test_default_off_returns_guard_message(self):
        server, _ = _load_server_with_config(_BASIC_TOML)
        result = server.refresh_archive()
        self.assertIn('DAECORE_MCP_ALLOW_REFRESH', result)
        self.assertIn('disabled over MCP', result)

    def test_opt_in_lets_it_through(self):
        """When the user opts in, the function tries to actually run.

        This DOES drive the real rebuild path (tens of seconds: model
        registration, then a build over the tmp config's absent sources). What
        it asserts is only that the call got past the guard — the failure mode
        after crossing the gate is a regular config/index error, not the guard
        string.
        """
        os.environ['DAECORE_MCP_ALLOW_REFRESH'] = '1'
        server, _ = _load_server_with_config(_BASIC_TOML)
        try:
            result = server.refresh_archive()
        except Exception as e:
            # Any error EXCEPT the guard string is fine — proves the call
            # got past the gate and into the rebuild path.
            self.assertNotIn('DAECORE_MCP_ALLOW_REFRESH', str(e))
            return
        self.assertNotIn('disabled over MCP', result)

    def test_opt_in_refresh_uses_atomic_rebuild_not_in_place_build(self):
        """MCP refresh may be killed by the tool timeout; active DB must stay safe."""
        from daecore.retrieval import indexer

        os.environ['DAECORE_MCP_ALLOW_REFRESH'] = '1'
        server, _ = _load_server_with_config(_BASIC_TOML)
        with (
            patch(
                'daecore.server.watcher._automatic_corpus_config',
                return_value=server._get_config(),
            ),
            patch.object(server, '_background_rebuild_and_swap', return_value=False) as atomic,
            patch.object(
                indexer,
                'build_index',
                side_effect=AssertionError('in-place rebuild'),
            ),
        ):
            result = server.refresh_archive()
        atomic.assert_called_once_with(server._get_config())
        self.assertIn('did not swap', result)

    def test_opt_in_refresh_refuses_a_pending_hard_configuration(self):
        os.environ['DAECORE_MCP_ALLOW_REFRESH'] = '1'
        server, _ = _load_server_with_config(_BASIC_TOML)

        with (
            patch(
                'daecore.server.watcher._automatic_corpus_config',
                return_value=None,
            ),
            patch.object(server, '_background_rebuild_and_swap') as rebuild,
        ):
            result = server.refresh_archive()

        rebuild.assert_not_called()
        self.assertIn('manual hard refresh', result)
        self.assertIn('daecore refresh', result)

    def test_successful_refresh_does_not_publish_an_untracked_searcher(self):
        """The next request adopts the pointer through the one lifecycle path."""
        from daecore.server import _state

        os.environ['DAECORE_MCP_ALLOW_REFRESH'] = '1'
        server, _ = _load_server_with_config(_BASIC_TOML)
        current = object()
        token = (1, 2.0, 3)
        with (
            patch(
                'daecore.server.watcher._automatic_corpus_config',
                return_value=server._get_config(),
            ),
            patch.object(server, '_background_rebuild_and_swap', return_value=True),
            patch('daecore.storage.index_generations.index_exists', return_value=False),
            patch.object(_state, '_searcher', current),
            patch.object(_state, '_searcher_generation_token', token),
        ):
            server.refresh_archive()
            self.assertIs(_state._searcher, current)
            self.assertEqual(_state._searcher_generation_token, token)


class BackgroundRebuildEmptySwapGuardTests(unittest.TestCase):
    """`_background_rebuild_and_swap` must not swap an empty temp DB.

    Without the guard, a typo'd `[[sources]]` path or a missing-on-boot
    synced corpus dir during startup would silently wipe the working index.
    """

    def test_zero_chunks_against_populated_skips_swap(self):
        from unittest.mock import patch
        server, _ = _load_server_with_config(_BASIC_TOML)
        from daecore.retrieval import indexer
        from daecore.retrieval.indexer import EmptyRebuildError
        from daecore.storage import index_generations
        with (
            patch.object(
                indexer,
                '_build_global_index_leased',
                side_effect=EmptyRebuildError('empty candidate'),
            ),
            # Patch the index publication primitive, not process-global
            # os.replace: keystore and residency-profile writes use bare
            # os.replace and would register here as false swaps. Necessary but
            # not sufficient — a background index build that outlives its own
            # test publishes through this exact primitive, so
            # tests/server/conftest.py quiesces abandoned writers as well.
            patch.object(index_generations, '_durable_replace') as publish,
        ):
            self.assertFalse(server._background_rebuild_and_swap())
            publish.assert_not_called()

    def test_zero_chunks_with_override_env_proceeds(self):
        """`DAECORE_ALLOW_EMPTY_REBUILD=1` opts back into the original
        behavior (intentional clear). Mirrors `build_index`'s gate."""
        from unittest.mock import patch
        server, _ = _load_server_with_config(_BASIC_TOML)
        from daecore.retrieval import indexer
        os.environ['DAECORE_ALLOW_EMPTY_REBUILD'] = '1'
        try:
            with (
                patch.object(
                    indexer, '_build_global_index_leased',
                    return_value={'chunk_count': 0},
                ) as build,
            ):
                self.assertTrue(server._background_rebuild_and_swap())
                build.assert_called_once()
        finally:
            os.environ.pop('DAECORE_ALLOW_EMPTY_REBUILD', None)


class BackgroundRebuildKeyUnavailableTests(unittest.TestCase):
    """Environmental install failures retain a resumable candidate."""

    def test_key_unavailable_preserves_candidate_and_records_category(self):
        import contextlib
        import io
        import tempfile

        from daecore.retrieval import indexer
        from daecore.storage.index_key import IndexKeyUnavailable

        server, _ = _load_server_with_config(_BASIC_TOML)

        with tempfile.TemporaryDirectory() as td:
            gen_file = Path(td) / 'index.db.gen-0001'
            gen_file.write_bytes(b'')

            stderr = io.StringIO()
            with (
                patch.object(
                    indexer,
                    '_build_global_index_leased',
                    side_effect=IndexKeyUnavailable('keychain locked'),
                ),
                patch(
                    'daecore.server.watcher._append_reindex_event'
                ) as append_event,
                contextlib.redirect_stderr(stderr),
            ):
                result = server._background_rebuild_and_swap()

            self.assertFalse(result)
            self.assertTrue(
                gen_file.exists(),
                'a key-unavailable install must preserve resumable work',
            )
            msg = stderr.getvalue()
            self.assertIn('index key unavailable', msg)
            event = append_event.call_args.args[0]
            self.assertEqual(event['kind'], 'error')
            self.assertIn('index key unavailable', event['error'])


class VerifySchemaFtsCheckTests(unittest.TestCase):
    """NF-4: verify_schema must surface missing chunks_fts.

    Without this check the searcher's BM25 lane silently falls back to
    dense-only on FTS corruption / missing-table — a ~10pp recall drop
    with no log line.
    """
    def test_missing_chunks_fts_raises_schema_mismatch(self):
        import sqlite3

        from daecore import storage
        from daecore.storage.schema import chunks_ddl

        with tempfile.NamedTemporaryFile(suffix='.db', delete=False) as f:
            db_path = f.name
        try:
            conn = sqlite3.connect(db_path)
            conn.row_factory = sqlite3.Row
            try:
                cur = conn.cursor()
                # Build only what verify_schema's earlier checks need; skip chunks_fts.
                cur.execute('CREATE TABLE daecore_meta (key TEXT PRIMARY KEY, value TEXT)')
                cur.executemany(
                    'INSERT INTO daecore_meta (key, value) VALUES (?, ?)',
                    [('schema_version', str(storage.SCHEMA_VERSION)),
                     ('embedder_dim', str(storage.EMBED_DIM))],
                )
                cur.executescript(chunks_ddl() + ';' + chunks_ddl('chunk_parents'))
                cur.execute('CREATE TABLE vec_chunks (rowid INTEGER PRIMARY KEY, embedding BLOB)')
                conn.commit()
                with self.assertRaises(storage.SchemaMismatchError) as ctx:
                    storage.verify_schema(conn, embed_dim=storage.EMBED_DIM)
                self.assertIn('chunks_fts', str(ctx.exception))
                self.assertIn('BM25', str(ctx.exception))
            finally:
                conn.close()
        finally:
            try:
                os.unlink(db_path)
            except OSError:
                pass


class McpInputClampTests(unittest.TestCase):
    """MCP input clamps for `query`, `threshold`, `max_results`.

    Untrusted MCP tool inputs were once passed through unchecked. Long
    queries OOM the embedder; NaN/Inf thresholds silently disable the
    filter; oversized `max_results` balloons response payloads. The
    `_clamp_*` helpers tested here are the boundary-checks in front of
    every tool entry point.
    """

    @classmethod
    def setUpClass(cls):
        cls.server, _ = _load_server_with_config(_BASIC_TOML)

    def test_clamp_query_rejects_non_string(self):
        with self.assertRaises(ValueError):
            self.server._clamp_query(123)
        with self.assertRaises(ValueError):
            self.server._clamp_query(None)

    def test_clamp_query_rejects_empty(self):
        with self.assertRaises(ValueError):
            self.server._clamp_query('')
        with self.assertRaises(ValueError):
            self.server._clamp_query('   ')

    def test_clamp_query_refuses_long_input(self):
        with self.assertRaisesRegex(
            self.server.QueryTooLongError, '4000-character request limit',
        ):
            self.server._clamp_query('x' * (self.server._MCP_MAX_QUERY_CHARS + 1))
    def test_clamp_query_passes_short_through(self):
        self.assertEqual(self.server._clamp_query('hello'), 'hello')

    def test_clamp_threshold_returns_default_on_garbage(self):
        d = self.server._MCP_DEFAULT_THRESHOLD
        self.assertEqual(self.server._clamp_threshold('not-a-number'), d)
        self.assertEqual(self.server._clamp_threshold(None), d)

    def test_clamp_threshold_rejects_nan_and_inf(self):
        # NaN / Inf would silently disable the threshold filter.
        d = self.server._MCP_DEFAULT_THRESHOLD
        self.assertEqual(self.server._clamp_threshold(float('nan')), d)
        self.assertEqual(self.server._clamp_threshold(float('inf')), d)
        self.assertEqual(self.server._clamp_threshold(float('-inf')), d)

    def test_clamp_threshold_clips_to_unit_interval(self):
        self.assertEqual(self.server._clamp_threshold(-0.5), 0.0)
        self.assertEqual(self.server._clamp_threshold(1.5), 1.0)
        self.assertEqual(self.server._clamp_threshold(0.42), 0.42)

    def test_clamp_max_results_caps_upper_bound(self):
        self.assertEqual(self.server._clamp_max_results(99999), self.server._MCP_MAX_RESULTS)

    def test_clamp_max_results_floors_zero_and_negative(self):
        self.assertEqual(self.server._clamp_max_results(0), 1)
        self.assertEqual(self.server._clamp_max_results(-5), 1)

    def test_clamp_max_results_default_on_garbage(self):
        # Unparseable input falls back to default 20, NOT to 1 (which
        # would silently shrink result sets in the noisy case).
        self.assertEqual(self.server._clamp_max_results('not-an-int'), 20)
        self.assertEqual(self.server._clamp_max_results(None), 20)
