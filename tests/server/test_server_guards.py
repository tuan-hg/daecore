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
