"""Regression tests for the Console graph cache invalidation.

`build_graph()` previously keyed `~/.daecore/graph.json`
off `config.index_signature()` (config-shape hash) instead of live
rebuild metadata. A normal `daecore refresh` swapping chunks under the
same config left the cache valid forever, so /api/graph kept serving
stale topology after every refresh until manual invalidation.

These tests lock the new behavior: the signature varies with
`rebuild_nonce` / `indexed_at_micro` / `chunk_count` from the DB, and
build_graph rebuilds when those change.
"""
from __future__ import annotations

import os
import sys
import tempfile
import types
import unittest
from pathlib import Path


def _stub_deps():
    if 'sqlite_vec' not in sys.modules:
        m = types.ModuleType('sqlite_vec')
        m.load = lambda _c: None
        m.serialize_float32 = lambda v: v
        sys.modules['sqlite_vec'] = m


_stub_deps()

from daecore.config import load_config  # noqa: E402
from daecore.ui.graph import _live_index_signature  # noqa: E402


class LiveSignatureTests(unittest.TestCase):
    """The signature must move with DB state, not just config shape."""

    def setUp(self):
        self.tmpdir = Path(tempfile.mkdtemp(prefix='daecore-graph-cache-'))
        self.db_path = self.tmpdir / 'index.db'
        self._prev = os.environ.get('DAECORE_INDEX')
        os.environ['DAECORE_INDEX'] = str(self.db_path)

    def tearDown(self):
        if self._prev is None:
            os.environ.pop('DAECORE_INDEX', None)
        else:
            os.environ['DAECORE_INDEX'] = self._prev
        for f in self.tmpdir.rglob('*'):
            if f.is_file():
                try:
                    f.unlink()
                except OSError:
                    pass
        try:
            self.tmpdir.rmdir()
        except OSError:
            pass

    def _make_db(self, *, nonce: str, micro: str, chunk_count: int) -> None:
        from daecore import storage

        conn = storage.open_db(self.db_path)
        try:
            conn.execute(
                'CREATE TABLE IF NOT EXISTS chunks (id TEXT PRIMARY KEY, source TEXT NOT NULL, '
                'source_path TEXT, section_path TEXT, content TEXT NOT NULL, date TEXT, '
                'type TEXT, title TEXT, metadata TEXT, created_at INTEGER NOT NULL, '
                'updated_at INTEGER NOT NULL)'
            )
            conn.execute(
                'CREATE TABLE IF NOT EXISTS daecore_meta (key TEXT PRIMARY KEY, value TEXT)'
            )
            conn.execute('DELETE FROM chunks')
            for i in range(chunk_count):
                conn.execute(
                    'INSERT INTO chunks (id, source, source_path, section_path, content, '
                    'date, type, title, metadata, created_at, updated_at) '
                    'VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)',
                    (f'c{i}', 's', 'p.md', '## a', 'body', None, 'note', 't', '{}', 0, 0),
                )
            conn.execute('DELETE FROM daecore_meta')
            conn.execute(
                "INSERT INTO daecore_meta (key, value) VALUES (?, ?)",
                ('rebuild_nonce', nonce),
            )
            conn.execute(
                "INSERT INTO daecore_meta (key, value) VALUES (?, ?)",
                ('indexed_at_micro', micro),
            )
            conn.execute(
                "INSERT INTO daecore_meta (key, value) VALUES (?, ?)",
                ('indexed_at', '2026-05-01T00:00:00Z'),
            )
            conn.execute(
                "INSERT INTO daecore_meta (key, value) VALUES (?, ?)",
                ('embedder_model', 'bge-small'),
            )
            conn.execute(
                "INSERT INTO daecore_meta (key, value) VALUES (?, ?)",
                ('embedder_dim', '384'),
            )
            conn.commit()
        finally:
            conn.close()

    def test_signature_is_stable_for_same_db(self):
        self._make_db(nonce='nonce-A', micro='1714521600.123', chunk_count=3)
        cfg = load_config()
        a = _live_index_signature(cfg)
        b = _live_index_signature(cfg)
        self.assertEqual(a, b)

    def test_signature_changes_when_rebuild_nonce_bumps(self):
        # Same chunks, same config — only the nonce moved. This is the
        # exact case the prior config-shape signature missed.
        self._make_db(nonce='nonce-A', micro='1714521600.123', chunk_count=3)
        cfg = load_config()
        before = _live_index_signature(cfg)
        self._make_db(nonce='nonce-B', micro='1714521600.123', chunk_count=3)
        after = _live_index_signature(cfg)
        self.assertNotEqual(before, after)

    def test_signature_changes_when_chunk_count_changes(self):
        self._make_db(nonce='nonce-A', micro='1714521600.123', chunk_count=3)
        cfg = load_config()
        before = _live_index_signature(cfg)
        self._make_db(nonce='nonce-A', micro='1714521600.123', chunk_count=5)
        after = _live_index_signature(cfg)
        self.assertNotEqual(before, after)

    def test_signature_falls_back_to_config_when_db_missing(self):
        # No _make_db call — DB doesn't exist yet (first run).
        cfg = load_config()
        sig = _live_index_signature(cfg)
        self.assertTrue(sig.startswith('config:'))

    def test_graph_signature_matches_server_signature(self):
        """Drift guard: the hash recipe is duplicated across
        `ui/graph.py::_live_index_signature` and
        `ui/server.py::_index_signature`. /api/graph and /api/index/status
        MUST agree on what 'this index' means, otherwise the graph
        cache decouples from the API the frontend uses to validate
        console.json.

        This test fails the moment a future PR adds a field to one
        helper and not the other.
        """
        from daecore.ui.server import _index_signature
        self._make_db(nonce='drift-nonce', micro='1714521600.999', chunk_count=7)
        cfg = load_config()
        graph_sig = _live_index_signature(cfg)
        # Pull the same fields from the DB to feed the server helper.
        from daecore import storage

        conn = storage.open_db_readonly(self.db_path)
        try:
            def row(key: str):
                return (
                    conn.execute(
                        'SELECT value FROM daecore_meta WHERE key = ?', (key,)
                    ).fetchone() or [None]
                )[0]

            indexed_at = row('indexed_at')
            embedder_model = row('embedder_model')
            embedder_dim = int(row('embedder_dim'))
            indexed_at_micro = row('indexed_at_micro')
            rebuild_nonce = row('rebuild_nonce')
            chunk_count = conn.execute('SELECT COUNT(*) FROM chunks').fetchone()[0]
        finally:
            conn.close()
        server_sig = _index_signature(
            chunk_count, indexed_at, embedder_model, embedder_dim,
            indexed_at_micro=indexed_at_micro, rebuild_nonce=rebuild_nonce,
        )
        self.assertEqual(graph_sig, server_sig)


if __name__ == '__main__':
    unittest.main()
