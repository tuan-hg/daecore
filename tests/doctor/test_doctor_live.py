"""Doctor checks for live-reindex + overlapping source globs."""
from __future__ import annotations

import sys
import tempfile
import types
import unittest
from pathlib import Path


def _stub_sqlite_vec():
    if 'sqlite_vec' not in sys.modules:
        m = types.ModuleType('sqlite_vec')
        m.load = lambda _c: None
        m.serialize_float32 = lambda v: v
        sys.modules['sqlite_vec'] = m


_stub_sqlite_vec()
from daecore.config import (  # noqa: E402
    Config,
    FusionConfig,
    GraphConfig,
    LiveReindexConfig,
    SourceConfig,
)
from daecore.doctor.checks import _check_live_reindex as _doctor_check_live_reindex  # noqa: E402
from daecore.doctor.checks import (  # noqa: E402
    _check_overlapping_sources as _doctor_check_overlapping_sources,  # noqa: E402
)


def _cfg(repo: Path, sources: tuple, *, live_enabled: bool = True) -> Config:
    # config_path is non-None: the overlap check only evaluates declared
    # [[sources]] (registry toml workspaces, or an explicitly loaded config).
    return Config(
        repo_root=repo,
        config_path=repo / 'daecore.toml',
        index_path=repo / 'index.db',
        embedder_model='BAAI/bge-base-en-v1.5',
        reranker_model='jinaai/jina-reranker-v1-turbo-en',
        fusion=FusionConfig(),
        sources=sources,
        graph=GraphConfig(),
        live_reindex=LiveReindexConfig(enabled=live_enabled),
    )


class LiveReindexDoctorTests(unittest.TestCase):
    def test_disabled_is_ok(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = _cfg(Path(tmp).resolve(), (), live_enabled=False)
            _finding_1 = _doctor_check_live_reindex(cfg)
            name, status, msg = _finding_1.name, _finding_1.status, _finding_1.message
            self.assertEqual(name, 'live-reindex')
            self.assertEqual(status, 'OK')
            self.assertIn('disabled', msg)

    def test_enabled_with_watchdog_present_is_ok(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = _cfg(Path(tmp).resolve(), (), live_enabled=True)
            _finding_2 = _doctor_check_live_reindex(cfg)
            _name, status, msg = _finding_2.name, _finding_2.status, _finding_2.message
            self.assertEqual(status, 'OK')
            self.assertIn('quiet 10000ms', msg)
            self.assertIn('max-wait 60000ms', msg)


class OverlappingSourcesDoctorTests(unittest.TestCase):
    def test_non_overlapping_sources(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp).resolve()
            (repo / 'a').mkdir()
            (repo / 'b').mkdir()
            (repo / 'a' / 'x.md').write_text('x')
            (repo / 'b' / 'y.md').write_text('y')
            cfg = _cfg(repo, (
                SourceConfig(name='aa', path_glob='a/**/*.md', parser='auto'),
                SourceConfig(name='bb', path_glob='b/**/*.md', parser='auto'),
            ))
            _finding_3 = _doctor_check_overlapping_sources(cfg)
            _name, status, _msg = _finding_3.name, _finding_3.status, _finding_3.message
            self.assertEqual(status, 'OK')

    def test_overlapping_sources_warns(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp).resolve()
            (repo / 'docs').mkdir()
            (repo / 'docs' / 'lessons.md').write_text('x')
            (repo / 'docs' / 'other.md').write_text('y')
            cfg = _cfg(repo, (
                # Two sources whose globs both resolve to docs/lessons.md
                SourceConfig(name='broad', path_glob='docs/**/*.md', parser='auto'),
                SourceConfig(name='narrow', path='docs/lessons.md', parser='auto'),
            ))
            _finding_4 = _doctor_check_overlapping_sources(cfg)
            _name, status, msg = _finding_4.name, _finding_4.status, _finding_4.message
            self.assertEqual(status, 'WARN')
            self.assertIn('broad ↔ narrow', msg)


class FilesModifiedSinceIndexedTests(unittest.TestCase):
    def test_returns_empty_when_no_index(self):
        from daecore.retrieval import indexer
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp).resolve()
            (repo / 'docs').mkdir()
            cfg = _cfg(repo, (
                SourceConfig(name='docs', path_glob='docs/**/*.md',
                             parser='auto'),
            ))
            self.assertEqual(indexer.files_modified_since_indexed(cfg), [])


if __name__ == '__main__':
    unittest.main()
