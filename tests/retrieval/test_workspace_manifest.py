"""Toml-less workspace source-manifest persistence + reuse (walk-elimination).

A registered workspace WITHOUT a daecore.toml has its source set synthesized by
the corpus-admission cascade (an os.walk + Stage-2 centroid). Re-running that on
every daemon-boot recall-tool registration and watcher-map build is the cost this
manifest removes: the embed-gated build persists the synthesized [[sources]] into
the index (daecore_meta), and recall/watcher reconstruct it via the SAME
_build_config path -- no walk. A manifest miss must always fall back to autodetect.
"""
from __future__ import annotations

import json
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
from daecore.config import loader as _loader  # noqa: E402
from daecore.config.schema import SourceConfig  # noqa: E402
from daecore.retrieval import indexer  # noqa: E402
from daecore.workspace.registry import Registry  # noqa: E402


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

    def _persist(self, workspace_id, sources):
        index_path = self._root / 'index.db'
        conn = storage.open_db(str(index_path))
        try:
            storage.init_schema(conn)
            storage.set_meta(
                conn, indexer._ws_source_manifest_key(workspace_id),
                json.dumps(indexer._sources_to_manifest_data(sources)),
            )
            conn.commit()
        finally:
            conn.close()
        return index_path

    def test_serialize_rebuild_round_trips_sources(self):
        # Full-field fidelity: every field _parse_source reads must survive the
        # serialize -> JSON -> _build_config round-trip, or the manifest would
        # reconstruct a source set that diverges from what the build indexed.
        sources = (
            SourceConfig(name='decisions', path='docs/decisions', glob='*.md', recursive=False),
            SourceConfig(name='rules', path='docs', glob='*.md', recursive=False,
                         exclude_globs=('docs/decisions/x.md',)),
            SourceConfig(
                name='maximal', path='docs/x', glob='*.md', recursive=True,
                reconstitute=True, parser_options={'k': 'v', 'n': 2},
                exclude_globs=('a/b.md', 'c/[x].md'),
                purpose='answers the X intent', examples=('how do I X?', 'where is Y?'),
                embedding_eligible=False,
            ),
            SourceConfig(name='globonly', path_glob='docs/**/*.md', recursive=False),
        )
        data = indexer._sources_to_manifest_data(sources)
        # JSON-cycle the manifest the way the index does (set_meta stores a
        # string). The manifest is the INTERNAL trusted path, so resolved
        # provenance facts (origin/origin_subtype) are admitted.
        rebuilt = _loader._build_config(
            json.loads(json.dumps(data)), None, self._root,
            trusted_source_provenance=True,
        )
        self.assertEqual(rebuilt.sources, sources)

    def test_manifest_read_skips_filesystem(self):
        # Source path points at a dir that does NOT exist: a successful reconstruct
        # proves the reader read the manifest, not the filesystem (no walk).
        index_path = self._persist(
            'ws-1', (SourceConfig(name='notes', path='ghost_dir', glob='*.md', recursive=False),),
        )
        cfg = indexer._workspace_config_from_manifest('ws-1', self._root, index_path)
        self.assertIsNotNone(cfg)
        self.assertEqual(cfg.sources[0].name, 'notes')
        self.assertEqual(cfg.sources[0].path, 'ghost_dir')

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
