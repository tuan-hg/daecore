"""Human and machine health surfaces over the real server test seam."""
from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import pytest

from tests._server_test_helpers import (
    _BASIC_TOML,
    _load_server_with_config,
    _stub_deps,
)

_stub_deps()


def _memory_health(text: str, posture: str = 'ready'):
    from daecore.server._utils import MemoryHealth

    return MemoryHealth(text=text, posture=posture)


def _health_surfaces(result) -> tuple[str, dict]:
    """Read human text and machine facts from one health observation."""
    from daecore.health_readiness import HEALTH_READINESS_META_KEY

    text = '\n'.join(
        item.text for item in result.content if getattr(item, 'text', None)
    )
    return text, result.meta[HEALTH_READINESS_META_KEY]


class HealthToolTests(unittest.TestCase):
    def test_index_statistics_failure_uses_the_current_response_contract(self):
        from daecore import storage

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'index.db'
            server, _ = _load_server_with_config(_BASIC_TOML + f'\n[index]\npath = "{path.as_posix()}"\n')
            with mock.patch.object(storage, 'read_index_profile', side_effect=OSError('index is unreadable')):
                result = json.loads(server.resource_index_stats())
            self.assertEqual(result['schema_version'], 2)
            self.assertIsNone(result['capacity'])
            self.assertEqual(result['error'], 'OSError: index is unreadable')
            self.assertNotIn('scale_status', result)
            self.assertNotIn('scale_notice', result)

    def test_health_names_a_rejected_calibration(self):
        from daecore import storage

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'index.db'
            server, _ = _load_server_with_config(_BASIC_TOML + f'\n[index]\npath = "{path.as_posix()}"\n')
            conn = storage.open_db(path)
            storage.init_schema(conn, embed_dim=3)
            conn.close()
            with mock.patch('daecore.retrieval.prefix_selection.calibration_status',
                            return_value={'status': 'rejected', 'reason': 'test policy mismatch'}), \
                    mock.patch.object(server, '_memory_health_block', return_value=_memory_health('ready')):
                text, _ = _health_surfaces(server.health())
            self.assertIn('calibration_asset: rejected', text)
            self.assertIn('test policy mismatch', text)

    def test_health_source_breakdown_is_bounded(self):
        from daecore.server.tools.admin import _render_source_counts

        rendered = _render_source_counts({
            f'docs/source-{index:03}.md': index
            for index in range(1, 41)
        })

        self.assertLessEqual(len(rendered.splitlines()), 22)
        self.assertIn('20 other sources', rendered)
        self.assertNotIn('docs/source-001.md', rendered)

    def test_health_proves_memory_plane_when_index_is_missing(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        index_path = Path(tmp.name) / 'missing-index.db'
        toml = _BASIC_TOML + f'\n[index]\npath = "{index_path.as_posix()}"\n'
        server, _ = _load_server_with_config(toml)
        old_memory_health_block = server._memory_health_block
        server._memory_health_block = lambda _config: _memory_health(
            '  memory_path:   test-memory\n'
            '  memories:      0 records (0 active), 0 events, 0 edges'
        )
        try:
            text, readiness = _health_surfaces(server.health())
        finally:
            server._memory_health_block = old_memory_health_block

        self.assertIn('index missing', text)
        self.assertIn('memory_path:   test-memory', text)
        self.assertIn('memories:      0 records', text)
        self.assertEqual(readiness['memory'], 'ready')
        self.assertEqual(readiness['index'], 'missing')
        self.assertEqual(readiness['chunk_count'], 0)

    def test_health_reports_last_index_duration(self):
        from daecore import storage
        from daecore.retrieval.indexer import LAST_INDEX_DURATION_MS_META

        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        index_path = Path(tmp.name) / 'index.db'
        toml = _BASIC_TOML + f'\n[index]\npath = "{index_path.as_posix()}"\n'
        server, _ = _load_server_with_config(toml)
        cfg = server._get_config()
        conn = storage.open_db(str(cfg.index_path))
        try:
            storage.init_schema(conn, embed_dim=3)
            storage.set_meta(conn, 'embedder_model', 'BAAI/bge-base-en-v1.5')
            storage.set_meta(conn, 'embedder_dim', '3')
            storage.set_meta(conn, 'schema_version', '8')
            storage.set_meta(conn, 'indexed_at', '1700000000')
            storage.set_meta(conn, LAST_INDEX_DURATION_MS_META, '1234.500')
            conn.commit()
        finally:
            conn.close()

        previous_timeout = os.environ.get('DAECORE_MCP_TOOL_TIMEOUT_SEC')
        os.environ['DAECORE_MCP_TOOL_TIMEOUT_SEC'] = '0'
        old_memory_health_block = server._memory_health_block
        server._memory_health_block = lambda _config: _memory_health(
            '  memory_path:   test'
        )
        try:
            text, _readiness = _health_surfaces(server.health())
        finally:
            server._memory_health_block = old_memory_health_block
            if previous_timeout is None:
                os.environ.pop('DAECORE_MCP_TOOL_TIMEOUT_SEC', None)
            else:
                os.environ['DAECORE_MCP_TOOL_TIMEOUT_SEC'] = previous_timeout

        self.assertIn('last_index_duration: 1.2s', text)

    @pytest.mark.usefixtures('generation_publication_authority')
    def test_health_and_index_resource_pin_the_resolved_generation(self):
        from daecore import storage
        from daecore.storage.index_generations import begin_generation, commit_generation

        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        index_base = Path(tmp.name) / 'index.db'
        generation = begin_generation(index_base)
        conn = storage.open_db(generation)
        try:
            storage.init_schema(conn, embed_dim=3)
            storage.set_meta(conn, 'embedder_model', 'BAAI/bge-base-en-v1.5')
            storage.set_meta(conn, 'embedder_dim', '3')
            storage.set_meta(conn, 'config_hash', 'build-config-abc123')
            conn.commit()
        finally:
            conn.close()
        commit_generation(index_base, generation)

        toml = _BASIC_TOML + f'\n[index]\npath = "{index_base.as_posix()}"\n'
        server, _ = _load_server_with_config(toml)
        # The packaged gate is evidence-bound data; the rendering under test is
        # the state above every passed gate, so the gate is unbound explicitly.
        from daecore.retrieval import capacity
        gate = mock.patch.object(capacity, 'VERIFIED_MAX_CHUNKS', None)
        gate.start()
        self.addCleanup(gate.stop)
        previous_timeout = os.environ.get('DAECORE_MCP_TOOL_TIMEOUT_SEC')
        os.environ['DAECORE_MCP_TOOL_TIMEOUT_SEC'] = '0'
        old_memory_health_block = server._memory_health_block
        server._memory_health_block = lambda _config: _memory_health(
            '  memory_path:   test'
        )
        try:
            health, _readiness = _health_surfaces(server.health())
            resource = json.loads(server.resource_index_stats())
        finally:
            server._memory_health_block = old_memory_health_block
            if previous_timeout is None:
                os.environ.pop('DAECORE_MCP_TOOL_TIMEOUT_SEC', None)
            else:
                os.environ['DAECORE_MCP_TOOL_TIMEOUT_SEC'] = previous_timeout

        self.assertIn(f'index_path:    {generation}', health)
        self.assertIn('generation:    1', health)
        self.assertIn('index_config_hash: build-config-abc123', health)
        self.assertIn('capacity:      capacity_unverified', health)
        self.assertIn('dense_strategy: sign-code-coarse-rescore', health)
        self.assertEqual(resource['index_path'], str(index_base))
        self.assertEqual(resource['resolved_index_path'], str(generation))
        self.assertEqual(resource['generation'], 1)
        self.assertEqual(resource['index_config_hash'], 'build-config-abc123')
        self.assertEqual(resource['capacity']['state'], 'capacity_unverified')
        self.assertEqual(resource['capacity']['strategy'], 'sign-code-coarse-rescore')
        self.assertEqual(resource['reranker_model'], server._get_config().reranker_model)
        self.assertEqual(resource['fusion'], {'mode': 'rrf', 'rrf_k': 60})
