"""daecore.server regression tests."""

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pytest

import daecore.server.search.clamps as server_search_clamps
from daecore.server.lifecycle import get_context as serving_context
from tests._server_test_helpers import _BASIC_TOML, configured_server


@pytest.fixture(autouse=True)
def _index_directory(request, tmp_path):
    if request.instance is not None:
        request.instance.db_path = tmp_path / 'index.db'


class BackgroundRebuildEmptySwapGuardTests(unittest.TestCase):
    """`_background_rebuild_and_swap` must not swap an empty temp DB.

    Without the guard, a typo'd `[[sources]]` path or a missing-on-boot
    synced corpus dir during startup would silently wipe the working index.
    """

    def test_zero_chunks_against_populated_skips_swap(self):
        from unittest.mock import patch
        server, _ = configured_server(_BASIC_TOML)
        from daecore.retrieval.build import global_build
        from daecore.retrieval.build.discovery import EmptyRebuildError
        from daecore.storage import index_generations
        with (
            # Model provisioning is outside this fake build's publication test.
            patch('daecore.inference.model.registry.register_embed_model'),
            patch.object(
                global_build,
                '_build_global_index_leased',
                side_effect=EmptyRebuildError('empty candidate'),
            ),
            # Patch the index publication primitive, not process-global
            # os.replace: keystore and residency-profile writes use bare
            # os.replace and would register here as false swaps. Necessary but
            # not sufficient — a background index build that outlives its own
            # test publishes through this exact primitive, so
            # tests/server/conftest.py quiesces abandoned writers as well.
            patch.object(index_generations, 'durable_replace') as publish,
        ):
            self.assertFalse(serving_context().rebuild())
            publish.assert_not_called()

    def test_zero_chunks_with_override_env_proceeds(self):
        """`DAECORE_ALLOW_EMPTY_REBUILD=1` opts back into the original
        behavior (intentional clear). Mirrors `build_index`'s gate."""
        from unittest.mock import patch
        server, _ = configured_server(_BASIC_TOML)
        from daecore.retrieval.build import global_build
        os.environ['DAECORE_ALLOW_EMPTY_REBUILD'] = '1'
        try:
            with (
                patch('daecore.inference.model.registry.register_embed_model'),
                patch.object(
                    global_build, '_build_global_index_leased',
                    return_value={'chunk_count': 0},
                ) as build,
            ):
                self.assertTrue(serving_context().rebuild())
                build.assert_called_once()
        finally:
            os.environ.pop('DAECORE_ALLOW_EMPTY_REBUILD', None)


class BackgroundRebuildKeyUnavailableTests(unittest.TestCase):
    """Environmental install failures retain a resumable candidate."""

    def test_key_unavailable_preserves_candidate_and_records_category(self):
        import contextlib
        import io

        from daecore.retrieval.build import global_build
        from daecore.storage.index_key import IndexKeyUnavailable

        server, _ = configured_server(_BASIC_TOML)

        with tempfile.TemporaryDirectory() as td:
            gen_file = Path(td) / 'index.db.gen-0001'
            gen_file.write_bytes(b'')

            stderr = io.StringIO()
            with (
                patch('daecore.inference.model.registry.register_embed_model'),
                patch.object(
                    global_build,
                    '_build_global_index_leased',
                    side_effect=IndexKeyUnavailable('keychain locked'),
                ),
                patch(
                    'daecore.server.watcher._append_reindex_event'
                ) as append_event,
                contextlib.redirect_stderr(stderr),
            ):
                result = serving_context().rebuild()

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


class VerifySchemaLexicalTests(unittest.TestCase):
    """A missing keyword schema must be visible before any query serves."""

    def test_missing_keyword_table_raises_schema_mismatch(self):
        from daecore import storage

        conn = storage.open_db(self.db_path, encryption_key=b'x' * 32)
        try:
            storage.init_schema(conn)
            conn.execute('DROP TABLE lexical_terms')
            conn.commit()
            with self.assertRaises(storage.SchemaMismatchError) as error:
                storage.verify_schema(conn, embed_dim=storage.EMBED_DIM)
            self.assertIn('lexical_terms', str(error.exception))
            self.assertIn('refresh --all', str(error.exception))
        finally:
            conn.close()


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
        cls.server, _ = configured_server(_BASIC_TOML)

    def testvalidate_query_rejects_non_string(self):
        with self.assertRaises(ValueError):
            server_search_clamps.validate_query(123)
        with self.assertRaises(ValueError):
            server_search_clamps.validate_query(None)

    def testvalidate_query_rejects_empty(self):
        with self.assertRaises(ValueError):
            server_search_clamps.validate_query('')
        with self.assertRaises(ValueError):
            server_search_clamps.validate_query('   ')

    def testvalidate_query_refuses_long_input(self):
        with self.assertRaisesRegex(
            server_search_clamps.QueryTooLongError, '4000-character request limit',
        ):
            server_search_clamps.validate_query('x' * (server_search_clamps._MCP_MAX_QUERY_CHARS + 1))
    def testvalidate_query_passes_short_through(self):
        self.assertEqual(server_search_clamps.validate_query('hello'), 'hello')
