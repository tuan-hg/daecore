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


def _memory_health():
    from daecore.server._utils import MemoryHealth

    return MemoryHealth(posture='ready', counts={'current_memories': 0, 'pending_updates': 0, 'failed_updates': 0})


def _health_surfaces(result) -> tuple[str, dict]:
    """Read human text and machine facts from one health observation."""
    from daecore.health_readiness import HEALTH_READINESS_META_KEY

    text = '\n'.join(
        item.text for item in result.content if getattr(item, 'text', None)
    )
    return text, result.meta[HEALTH_READINESS_META_KEY]


@pytest.fixture
def healthy_server(tmp_path, monkeypatch):
    from daecore import storage
    from daecore.inference import profile
    from daecore.inference.profile.registry import CUDA_PROFILE
    from daecore.inference.profile.state import ActiveProfile

    path = tmp_path / 'index.enc'
    conn = storage.open_db(path)
    try:
        storage.init_schema(conn, embed_dim=3)
        conn.commit()
    finally:
        conn.close()
    server, _ = _load_server_with_config(_BASIC_TOML + f'\n[index]\npath = "{path.as_posix()}"\n')
    monkeypatch.setattr(server, '_memory_health_block', _memory_health)
    monkeypatch.setattr(server, 'index_build_in_progress', lambda: False)
    monkeypatch.setattr(server._state, '_searcher', None)
    monkeypatch.setattr(profile, 'active_profile', lambda: ActiveProfile(CUDA_PROFILE, 'record', None, None))
    monkeypatch.setattr(profile, 'effective_suspect', lambda _active: {})
    monkeypatch.setattr('daecore.retrieval.prefix_selection.calibration_status', lambda: {'status': 'loaded'})
    return server


@pytest.mark.parametrize('provenance', ['unconfigured', 'pending-candidate', 'corrupt'])
def test_profile_provenance_is_not_confused_with_a_provider_fault(healthy_server, monkeypatch, provenance):
    from daecore.inference.profile.registry import FLOOR_PROFILE
    from daecore.inference.profile.state import ActiveProfile

    monkeypatch.setattr('daecore.inference.profile.active_profile',
                        lambda: ActiveProfile(FLOOR_PROFILE, provenance, None, 'Profile provenance detail'))
    packet = json.loads(_health_surfaces(healthy_server.health())[0])
    codes = {notice['code'] for notice in packet.get('notices', [])}
    assert ('execution_profile_degraded' in codes) is (provenance == 'corrupt')


@pytest.mark.parametrize('state', ['live_fault', 'recent_fault', 'disabled'])
def test_reranker_state_distinguishes_live_faults_recent_failures_and_disabled(healthy_server, monkeypatch, state):
    from types import SimpleNamespace

    from daecore.inference.profile.registry import FLOOR_PROFILE
    from daecore.inference.profile.state import ActiveProfile
    from daecore.observability.rolling import health_windows

    windows = health_windows()
    windows['rerank_attempts']['objective']['breached'] = state != 'live_fault'
    monkeypatch.setattr('daecore.observability.rolling.health_windows', lambda: windows)
    if state == 'live_fault':
        degradation = SimpleNamespace(code='rerank_circuit_open', message='Reranking temporarily unavailable')
        monkeypatch.setattr(healthy_server._state, '_searcher', SimpleNamespace(rerank_degradation=degradation))
    if state == 'disabled':
        monkeypatch.setattr('daecore.inference.profile.active_profile',
                            lambda: ActiveProfile(FLOOR_PROFILE, 'record', None, None))
    packet = json.loads(_health_surfaces(healthy_server.health())[0])
    assert packet['models']['reranker']['state'] == {
        'live_fault': 'degraded', 'recent_fault': 'recent_degradation', 'disabled': 'disabled',
    }[state]
    if state == 'live_fault':
        assert 'rerank_circuit_open' in {notice['code'] for notice in packet['notices']}


def test_health_measures_the_resolved_index_volume(healthy_server, tmp_path, monkeypatch):
    from dataclasses import replace
    from types import SimpleNamespace

    from daecore import storage

    profile = storage.read_index_profile(healthy_server._get_config().index_path)
    profile = replace(profile, resolved_index_path=tmp_path / 'mounted-volume' / 'generation.enc')
    monkeypatch.setattr(storage, 'read_index_profile', lambda _path: profile)
    probes = []

    def disk_usage(path):
        probes.append(path)
        return SimpleNamespace(free=12, total=34)

    monkeypatch.setattr('shutil.disk_usage', disk_usage)
    packet = json.loads(_health_surfaces(healthy_server.health())[0])
    assert probes == [profile.resolved_index_path.parent.resolve()]
    assert packet['storage'] == {'free_bytes': 12, 'total_bytes': 34}


def test_health_keeps_old_schema_diagnostics_but_refuses_install_readiness(healthy_server):
    from daecore import storage

    conn = storage.open_db(healthy_server._get_config().index_path)
    try:
        storage.set_meta(conn, 'schema_version', '1')
        conn.commit()
    finally:
        conn.close()
    text, readiness = _health_surfaces(healthy_server.health())
    packet = json.loads(text)
    assert packet['index']['schema_version'] == 1
    assert readiness['index'] == 'unavailable' and readiness['chunk_count'] == 0
    assert packet['outcome'] == 'degraded'
    assert 'index_schema_mismatch' in {notice['code'] for notice in packet['notices']}


def test_health_separates_corpus_chunks_from_projected_memory_rows(healthy_server):
    from daecore import storage
    from daecore.memory.index_projection import project_record
    from tests._helpers.records import make_record
    from tests.storage.test_search_atoms import _projected_chunk

    conn = storage.open_db(healthy_server._get_config().index_path)
    try:
        storage.insert_chunk(conn, chunk=_projected_chunk('docs/a.md', 'Corpus evidence'),
                             embedding=[1., 0., 0.], now_epoch=1)
        project_record(conn, make_record('Memory evidence'), [0., 1., 0.])
        conn.commit()
    finally:
        conn.close()
    text, readiness = _health_surfaces(healthy_server.health())
    assert json.loads(text)['content']['corpus_chunks'] == 1
    assert readiness['chunk_count'] == 2 and readiness['index'] == 'ready'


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
                    mock.patch.object(server, '_memory_health_block', return_value=_memory_health()):
                text, _ = _health_surfaces(server.health())
            self.assertEqual(json.loads(text)['selector']['state'], 'rejected')
            self.assertIn('test policy mismatch', text)

    def test_health_proves_memory_plane_when_index_is_missing(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        index_path = Path(tmp.name) / 'missing-index.db'
        toml = _BASIC_TOML + f'\n[index]\npath = "{index_path.as_posix()}"\n'
        server, _ = _load_server_with_config(toml)
        old_memory_health_block = server._memory_health_block
        server._memory_health_block = lambda: _memory_health()
        try:
            text, readiness = _health_surfaces(server.health())
        finally:
            server._memory_health_block = old_memory_health_block

        self.assertIn('index_missing', text)
        self.assertEqual(json.loads(text)['readiness']['memory'], 'ready')
        self.assertEqual(json.loads(text)['content']['current_memories'], 0)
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
        server._memory_health_block = lambda: _memory_health()
        try:
            text, _readiness = _health_surfaces(server.health())
        finally:
            server._memory_health_block = old_memory_health_block
            if previous_timeout is None:
                os.environ.pop('DAECORE_MCP_TOOL_TIMEOUT_SEC', None)
            else:
                os.environ['DAECORE_MCP_TOOL_TIMEOUT_SEC'] = previous_timeout

        self.assertEqual(json.loads(text)['index']['last_index_duration_ms'], 1234.5)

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
        server._memory_health_block = lambda: _memory_health()
        try:
            health, _readiness = _health_surfaces(server.health())
            resource = json.loads(server.resource_index_stats())
        finally:
            server._memory_health_block = old_memory_health_block
            if previous_timeout is None:
                os.environ.pop('DAECORE_MCP_TOOL_TIMEOUT_SEC', None)
            else:
                os.environ['DAECORE_MCP_TOOL_TIMEOUT_SEC'] = previous_timeout

        self.assertNotIn(str(generation), health)
        self.assertEqual(json.loads(health)['index']['generation'], 1)
        self.assertNotIn('index_config_hash', json.loads(health))
        self.assertEqual(json.loads(health)['capacity']['state'], 'capacity_unverified')
        self.assertEqual(json.loads(health)['capacity']['strategy'], 'sign-code-coarse-rescore')
        self.assertEqual(resource['index_path'], str(index_base))
        self.assertEqual(resource['resolved_index_path'], str(generation))
        self.assertEqual(resource['generation'], 1)
        self.assertEqual(resource['index_config_hash'], 'build-config-abc123')
        self.assertEqual(resource['capacity']['state'], 'capacity_unverified')
        self.assertEqual(resource['capacity']['strategy'], 'sign-code-coarse-rescore')
        self.assertEqual(resource['reranker_model'], server._get_config().reranker_model)
        self.assertEqual(resource['fusion'], {'mode': 'rrf', 'rrf_k': 60})
