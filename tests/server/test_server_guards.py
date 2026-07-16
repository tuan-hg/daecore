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

    def tearDown(self):
        if self._old is not None:
            os.environ['DAECORE_MCP_ALLOW_REFRESH'] = self._old
        else:
            os.environ.pop('DAECORE_MCP_ALLOW_REFRESH', None)

    def test_default_off_returns_guard_message(self):
        server, _ = _load_server_with_config(_BASIC_TOML)
        result = server.refresh_archive()
        self.assertIn('DAECORE_MCP_ALLOW_REFRESH', result)
        self.assertIn('disabled over MCP', result)

    def test_opt_in_lets_it_through(self):
        """When the user opts in, the function tries to actually run.

        This does not drive a full rebuild here (no real index in tmp), but
        it DOES assert the call gets past the guard — the failure mode after
        crossing the gate is a regular config/index error, not the
        guard string.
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
            patch.object(server, '_background_rebuild_and_swap', return_value=False) as atomic,
            patch.object(
                indexer,
                'build_index',
                side_effect=AssertionError('in-place rebuild'),
            ),
        ):
            result = server.refresh_archive()
        atomic.assert_called_once()
        self.assertIn('did not swap', result)


class BackgroundRebuildEmptySwapGuardTests(unittest.TestCase):
    """`_background_rebuild_and_swap` must not swap an empty temp DB.

    Without the guard, a typo'd `[[sources]]` path or a missing-on-boot
    synced corpus dir during startup would silently wipe the working index.
    """

    def test_zero_chunks_against_populated_skips_swap(self):
        from unittest.mock import patch
        server, _ = _load_server_with_config(_BASIC_TOML)
        # Pretend `build_index_into` produced 0 chunks AND the existing
        # index file is populated. The swap path must refuse.
        from daecore.retrieval import indexer
        with (
            patch.object(
                indexer, 'build_index_into',
                return_value={'chunk_count': 0, 'cached': 0, 'embedded': 0},
            ),
            patch.object(
                indexer, '_existing_index_is_populated',
                return_value=True,
            ),
            patch('os.replace') as mock_replace,
        ):
            # `_background_rebuild_and_swap` now builds into a generational
            # `index.db.gen-NNNN` target (daecore.storage.index_generations),
            # not a `.rebuild` sibling — that in-place temp file was retired
            # along with `_atomic_swap_index`. Blanket-patch Path.exists so the
            # failure-path cleanup check (`if temp_path.exists(): ... unlink`)
            # is a no-op here; what's under test is that the empty-chunk guard
            # refuses the swap (os.replace not called) before cleanup matters.
            with patch.object(Path, 'exists', return_value=False):
                server._background_rebuild_and_swap()
            mock_replace.assert_not_called()

    def test_zero_chunks_with_override_env_proceeds(self):
        """`DAECORE_ALLOW_EMPTY_REBUILD=1` opts back into the original
        behavior (intentional clear). Mirrors `build_index`'s gate."""
        from unittest.mock import patch
        server, _ = _load_server_with_config(_BASIC_TOML)
        from daecore.retrieval import indexer
        from daecore.storage import index_generations as gens
        os.environ['DAECORE_ALLOW_EMPTY_REBUILD'] = '1'
        try:
            with (
                patch.object(
                    indexer, 'build_index_into',
                    return_value={'chunk_count': 0},
                ),
                patch.object(
                    indexer, '_existing_index_is_populated',
                    return_value=True,
                ),
                patch.object(gens, 'commit_generation') as commit_generation,
                patch.object(Path, 'exists', return_value=False),
            ):
                # Doesn't matter if the swap actually completes — this only
                # want to confirm the guard does NOT short-circuit before
                # `os.replace` would be called.
                try:
                    server._background_rebuild_and_swap()
                except Exception:
                    pass  # downstream errors are out of scope
                commit_generation.assert_called_once()
        finally:
            os.environ.pop('DAECORE_ALLOW_EMPTY_REBUILD', None)


class BackgroundRebuildKeyUnavailableTests(unittest.TestCase):
    """A key-resolution failure at install time must discard the built
    generation on the daemon lane, matching the CLI/build-core lane
    (`indexer.py`'s `except BaseException: _discard_generation(...); raise`
    around every `commit_generation` call) — the two lanes must not diverge
    on what happens to the file, only on whether the caller is told via a
    return value (daemon) or a raised exception (CLI).
    """

    def test_key_unavailable_discards_built_generation(self):
        import contextlib
        import io
        import tempfile

        from daecore.retrieval import indexer
        from daecore.storage import index_generations as gens
        from daecore.storage.index_key import IndexKeyUnavailable

        server, _ = _load_server_with_config(_BASIC_TOML)

        def fake_commit(_base, _target):
            raise IndexKeyUnavailable('keychain locked')

        with tempfile.TemporaryDirectory() as td:
            gen_file = Path(td) / 'index.db.gen-0001'
            gen_file.write_bytes(b'')

            stderr = io.StringIO()
            with (
                patch.object(
                    indexer, 'build_index_into',
                    return_value={'chunk_count': 1},
                ),
                patch.object(gens, 'begin_generation', return_value=gen_file),
                patch.object(gens, 'commit_generation', side_effect=fake_commit),
                contextlib.redirect_stderr(stderr),
            ):
                result = server._background_rebuild_and_swap()

            self.assertFalse(result)
            self.assertFalse(
                gen_file.exists(),
                'a key-unavailable install must discard the built generation '
                '— it has no consumer: begin_generation reallocates and '
                'clears the same generation number on the next attempt, and '
                'nothing else ever reopens an uncommitted generation file',
            )
            msg = stderr.getvalue()
            self.assertIn('key unavailable', msg)
            # Distinct from the corruption branch's message, so an operator
            # (or a log-scraping alert) can tell the two conditions apart.
            self.assertNotIn('install failed', msg)


class VerifySchemaFtsCheckTests(unittest.TestCase):
    """NF-4: verify_schema must surface missing chunks_fts.

    Without this check the searcher's BM25 lane silently falls back to
    dense-only on FTS corruption / missing-table — a ~10pp recall drop
    with no log line.
    """
    def test_missing_chunks_fts_raises_schema_mismatch(self):
        import sqlite3

        from daecore import storage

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
                cur.execute('CREATE TABLE chunks (id TEXT PRIMARY KEY, content TEXT)')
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

    def test_clamp_query_caps_long_input(self):
        long = 'x' * 10_000
        out = self.server._clamp_query(long)
        self.assertEqual(len(out), self.server._MCP_MAX_QUERY_CHARS)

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
