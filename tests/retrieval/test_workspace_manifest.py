"""Toml-less workspace source-manifest persistence + reuse (walk-elimination).

A registered workspace WITHOUT a daecore.toml has its source set synthesized by
the corpus-admission cascade (an os.walk + Stage-2 centroid). Re-running that on
every daemon-boot recall-tool registration and watcher-map build is the cost this
manifest removes: the embed-gated build persists the synthesized [[sources]] into
the index (daecore_meta), and recall/watcher reconstruct it via the SAME
_build_config path -- no walk. A manifest miss must always fall back to autodetect.
"""
from __future__ import annotations

import shutil
import tempfile
from pathlib import Path
from unittest import mock

from daecore.config import SourceConfig
from daecore.retrieval import workspace_resolution
from daecore.storage.index import chunk_projection, connections, metadata
from daecore.workspace.registry import Registry
from tests.retrieval._workspace_manifest_support import (
    persist_workspace_manifest,
)


class ManifestTests:
    def setup_method(self):
        self._root = Path(tempfile.mkdtemp(prefix='daecore-manifest-'))
        # Isolate from this machine's real global registry so the reconstruction
        # is deterministic — an EMPTY registry, honoring the never-None contract
        # (absent file -> Registry(), not None).
        self._patcher = mock.patch(
            'daecore.workspace.registry.load_registry', return_value=Registry(),
        )
        self._patcher.start()

    def teardown_method(self):
        self._patcher.stop()
        shutil.rmtree(self._root, ignore_errors=True)

    def test_manifest_read_skips_filesystem(self):
        # Source path points at a dir that does NOT exist: a successful reconstruct
        # proves the reader read the manifest, not the filesystem (no walk).
        index_path = persist_workspace_manifest(
            self._root,
            'ws-1', (SourceConfig(name='notes', path='ghost_dir', glob='*.md', recursive=False),),
        )
        cfg = workspace_resolution._workspace_config_from_manifest('ws-1', self._root, index_path)
        assert cfg is not None
        assert cfg.sources[0].name == 'notes'
        assert cfg.sources[0].path == 'ghost_dir'
        assert cfg.admission_report.student_fingerprint == 'student'
        assert cfg.discovery_inventory is cfg.admission_report.discovery_inventory

    def test_missing_manifest_returns_none(self):
        index_path = self._root / 'index.db'
        conn = connections.open_db(str(index_path))
        try:
            chunk_projection.init_schema(conn)
            conn.commit()
        finally:
            conn.close()
        assert workspace_resolution._workspace_config_from_manifest('absent', self._root, index_path) is None

    def test_absent_index_returns_none_without_creating_db(self):
        index_path = self._root / 'nope.db'
        assert workspace_resolution._workspace_config_from_manifest('ws', self._root, index_path) is None
        assert not index_path.exists(), 'manifest read must not create an empty index DB'

    def test_corrupt_manifest_returns_none(self):
        index_path = self._root / 'index.db'
        conn = connections.open_db(str(index_path))
        try:
            chunk_projection.init_schema(conn)
            metadata.set_meta(conn, workspace_resolution._ws_source_manifest_key('ws-x'), '{not json')
            conn.commit()
        finally:
            conn.close()
        assert workspace_resolution._workspace_config_from_manifest('ws-x', self._root, index_path) is None
