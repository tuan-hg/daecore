"""build_index / build_index_into — ScannerUnavailableError handling.

Covers the two failure modes identified in the adversarial-review finding:

1. build_index raises ScannerUnavailableError when the scanner is missing and
   auto-parser sources are present (no silent empty-index on first build).
2. DAECORE_ALLOW_EMPTY_REBUILD=1 lets build_index proceed by excluding
   auto-parser sources entirely (explicit opt-out for broken environments).
3. build_index_into raises ScannerUnavailableError regardless of
   DAECORE_ALLOW_EMPTY_REBUILD — the warmup orchestrator decides.
"""
from __future__ import annotations

import os
import sqlite3
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch


def _stub_sqlite_vec():
    if 'sqlite_vec' not in sys.modules:
        m = types.ModuleType('sqlite_vec')
        m.load = lambda _c: None
        m.serialize_float32 = lambda v: v
        sys.modules['sqlite_vec'] = m


_stub_sqlite_vec()

from daecore.config import Config, FusionConfig, GraphConfig, SourceConfig  # noqa: E402
from daecore.retrieval import indexer  # noqa: E402
from daecore.retrieval.indexer import ScannerUnavailableError  # noqa: E402


def _build_minimal_config(
    repo_root: Path,
    db_path: Path,
    sources: tuple = (),
) -> Config:
    return Config(
        repo_root=repo_root,
        config_path=None,
        index_path=db_path,
        embedder_model='BAAI/bge-base-en-v1.5',
        reranker_model='jinaai/jina-reranker-v1-turbo-en',
        fusion=FusionConfig(),
        sources=sources,
        graph=GraphConfig(),
        prepare_context_patterns=(),
    )


def _auto_source(name: str = 'docs') -> SourceConfig:
    """A SourceConfig with parser='auto' (the default)."""
    return SourceConfig(name=name, path='docs', parser='auto')


def _non_auto_source(name: str = 'manual') -> SourceConfig:
    """A SourceConfig with a non-auto parser — not subject to scanning."""
    return SourceConfig(name=name, path='manual', parser='markdown')


class BuildIndexScannerUnavailableTests(unittest.TestCase):
    """build_index raises ScannerUnavailableError when scanner is missing."""

    def test_build_index_raises_when_scanner_missing_and_no_override(self):
        """First build (no prior index): scanner missing → ScannerUnavailableError.

        This is failure mode 1 from the finding: on first build,
        existing_populated=False so EmptyRebuildError never fires.
        Before the fix, _collect_chunks silently returned [] and an
        empty index was written. With the fix, the exception is loud.
        """
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            db = tmp_path / 'index.db'  # does not exist yet — first build
            cfg = _build_minimal_config(
                tmp_path, db, sources=(_auto_source(),)
            )

            # Stub _collect_chunks to raise ScannerUnavailableError
            # (mimics _scan_and_filter_auto_chunks raising when scanner absent).
            def fake_collect_raises(_config):
                raise ScannerUnavailableError("scanner unavailable: test stub")

            with patch.object(indexer, '_collect_chunks', side_effect=fake_collect_raises):
                with self.assertRaises(ScannerUnavailableError):
                    indexer.build_index(cfg)

            # The index must NOT have been created — no silent empty index.
            self.assertFalse(db.exists(), "build_index must not create an index when scanner is unavailable")

    def test_build_index_raises_preserves_existing_index(self):
        """Existing index: scanner missing → ScannerUnavailableError, index preserved.

        This is failure mode 2: mixed parsers where auto-parser content
        is silently dropped. With the fix, the error is loud and the
        existing index is not touched (snapshot has not been taken yet
        when _collect_chunks raises).
        """
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            db = tmp_path / 'index.db'

            # Build a minimal existing index.
            conn = sqlite3.connect(str(db))
            try:
                conn.execute('''
                    CREATE TABLE chunks (
                        id TEXT PRIMARY KEY,
                        content TEXT NOT NULL,
                        created_at INTEGER NOT NULL,
                        updated_at INTEGER NOT NULL
                    )
                ''')
                conn.execute(
                    'INSERT INTO chunks (id, content, created_at, updated_at) VALUES (?, ?, 0, 0)',
                    ('c0', 'existing content'),
                )
                conn.commit()
            finally:
                conn.close()

            cfg = _build_minimal_config(
                tmp_path, db, sources=(_auto_source(),)
            )

            def fake_collect_raises(_config):
                raise ScannerUnavailableError("scanner unavailable: test stub")

            with patch.object(indexer, '_collect_chunks', side_effect=fake_collect_raises):
                with self.assertRaises(ScannerUnavailableError):
                    indexer.build_index(cfg)

            # The existing index must still be intact.
            conn = sqlite3.connect(str(db))
            try:
                count = conn.execute('SELECT COUNT(*) FROM chunks').fetchone()[0]
            finally:
                conn.close()
            self.assertEqual(count, 1, "existing index must be preserved when scanner is unavailable")

            # No stray .bak file — snapshot was never taken.
            self.assertFalse((db.parent / (db.name + '.bak')).exists())

    def test_build_index_proceeds_when_DAECORE_ALLOW_EMPTY_REBUILD_set(self):
        """DAECORE_ALLOW_EMPTY_REBUILD=1 allows build with non-auto sources only.

        When the scanner is unavailable but the user has explicitly set
        the env override, build_index proceeds by calling
        _collect_chunks_no_auto (auto-parser sources excluded). No exception
        is raised; the build continues with whatever non-auto content exists.
        """
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            db = tmp_path / 'index.db'
            cfg = _build_minimal_config(
                tmp_path, db,
                sources=(_auto_source(), _non_auto_source()),
            )

            def fake_collect_raises(_config):
                raise ScannerUnavailableError("scanner unavailable: test stub")

            def fake_collect_no_auto(config):
                # Simulates _collect_chunks_no_auto returning empty
                # (no real files on disk in the tmp dir).
                return []

            def fake_core(_cfg, _raw, db_path_str):
                Path(db_path_str).touch()
                return {'chunk_count': 0}

            os.environ['DAECORE_ALLOW_EMPTY_REBUILD'] = '1'
            try:
                with (
                    patch.object(indexer, '_collect_chunks', side_effect=fake_collect_raises),
                    patch.object(indexer, '_collect_chunks_no_auto', side_effect=fake_collect_no_auto),
                    patch.object(indexer, '_build_index_core', side_effect=fake_core),
                ):
                    # Must NOT raise — override is active.
                    result = indexer.build_index(cfg)
                    self.assertIsNotNone(result)
            finally:
                os.environ.pop('DAECORE_ALLOW_EMPTY_REBUILD', None)

    def test_build_index_into_raises_without_override(self):
        """build_index_into raises ScannerUnavailableError regardless of env override.

        DAECORE_ALLOW_EMPTY_REBUILD is NOT consulted by build_index_into.
        The warmup orchestrator (or caller) is the right place to decide
        whether to fall back; the user must not be silently warmed with
        an unscanned bundle.
        """
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            db = tmp_path / 'index.db'
            dest = tmp_path / 'index_new.db'
            cfg = _build_minimal_config(
                tmp_path, db, sources=(_auto_source(),)
            )

            def fake_collect_raises(_config):
                raise ScannerUnavailableError("scanner unavailable: test stub")

            # Even with the override set, build_index_into must still raise.
            os.environ['DAECORE_ALLOW_EMPTY_REBUILD'] = '1'
            try:
                with patch.object(indexer, '_collect_chunks', side_effect=fake_collect_raises):
                    with self.assertRaises(ScannerUnavailableError):
                        indexer.build_index_into(cfg, str(dest))
            finally:
                os.environ.pop('DAECORE_ALLOW_EMPTY_REBUILD', None)

    def test_scanner_unavailable_error_is_typed_exception(self):
        """ScannerUnavailableError is a RuntimeError subclass."""
        err = ScannerUnavailableError("test")
        self.assertIsInstance(err, RuntimeError)


if __name__ == "__main__":
    unittest.main()
