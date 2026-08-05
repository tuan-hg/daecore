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
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / 'src'
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from daecore import storage  # noqa: E402
from daecore.config.schema import SourceConfig  # noqa: E402
from daecore.retrieval import indexer  # noqa: E402
from daecore.workspace.registry import Registry  # noqa: E402
from tests.retrieval._workspace_manifest_support import (  # noqa: E402
    persist_workspace_manifest,
)


class ManifestTests(unittest.TestCase):
    def setUp(self):
        self._root = Path(tempfile.mkdtemp(prefix='daecore-manifest-'))
        # Isolate from this machine's real global registry so the reconstruction
        # is deterministic — an EMPTY registry, honoring the never-None contract
        # (absent file -> Registry(), not None).
        self._patcher = mock.patch(
            'daecore.workspace.registry.load_registry', return_value=Registry(),
        )
        self._patcher.start()

    def tearDown(self):
        self._patcher.stop()
        shutil.rmtree(self._root, ignore_errors=True)

    def test_manifest_read_skips_filesystem(self):
        # Source path points at a dir that does NOT exist: a successful reconstruct
        # proves the reader read the manifest, not the filesystem (no walk).
        index_path = persist_workspace_manifest(
            self._root,
            'ws-1', (SourceConfig(name='notes', path='ghost_dir', glob='*.md', recursive=False),),
        )
        cfg = indexer._workspace_config_from_manifest('ws-1', self._root, index_path)
        self.assertIsNotNone(cfg)
        self.assertEqual(cfg.sources[0].name, 'notes')
        self.assertEqual(cfg.sources[0].path, 'ghost_dir')
        self.assertEqual(cfg.admission_report.student_fingerprint, 'student')
        self.assertIs(cfg.discovery_inventory, cfg.admission_report.discovery_inventory)

    def test_missing_manifest_returns_none(self):
        index_path = self._root / 'index.db'
        conn = storage.open_db(str(index_path))
        try:
            storage.init_schema(conn)
            conn.commit()
        finally:
            conn.close()
        self.assertIsNone(
            indexer._workspace_config_from_manifest('absent', self._root, index_path),
        )

    def test_absent_index_returns_none_without_creating_db(self):
        index_path = self._root / 'nope.db'
        self.assertIsNone(
            indexer._workspace_config_from_manifest('ws', self._root, index_path),
        )
        self.assertFalse(index_path.exists(), 'manifest read must not create an empty index DB')

    def test_corrupt_manifest_returns_none(self):
        index_path = self._root / 'index.db'
        conn = storage.open_db(str(index_path))
        try:
            storage.init_schema(conn)
            storage.set_meta(conn, indexer._ws_source_manifest_key('ws-x'), '{not json')
            conn.commit()
        finally:
            conn.close()
        self.assertIsNone(
            indexer._workspace_config_from_manifest('ws-x', self._root, index_path),
        )


if __name__ == '__main__':  # pragma: no cover
    unittest.main()
