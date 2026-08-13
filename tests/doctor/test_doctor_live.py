"""Doctor checks for live-reindex + overlapping source globs."""
from __future__ import annotations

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
from daecore.config import (  # noqa: E402
    Config,
    FusionConfig,
    LiveReindexConfig,
    SourceConfig,
)
from daecore.daemon.sync_policy import SyncPolicy  # noqa: E402
from daecore.doctor.checks import (  # noqa: E402
    _check_overlapping_sources as _doctor_check_overlapping_sources,  # noqa: E402
)
from daecore.doctor.checks import live_reindex  # noqa: E402


def _cfg(repo: Path, sources: tuple) -> Config:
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
        live_reindex=LiveReindexConfig(),
    )


def _check_watcher(config: Config, *, automatic: bool):
    policy = SyncPolicy(automatic=automatic, source='test')
    with patch(
        'daecore.daemon.sync_policy.read_sync_policy',
        return_value=policy,
    ):
        return live_reindex._check_live_reindex_watcher(config)


class LiveReindexDoctorTests(unittest.TestCase):
    def test_disabled_is_ok(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = _cfg(Path(tmp).resolve(), ())
            _finding_1 = _check_watcher(cfg, automatic=False)
            name, status, msg = _finding_1.name, _finding_1.status, _finding_1.message
            self.assertEqual(name, 'live-reindex-watcher')
            self.assertEqual(status, 'OK')
            self.assertIn('off by operator policy', msg)

    def test_enabled_with_watchdog_present_probes_past_the_dependency_arm(self):
        # A present dependency reaches the real watcher probes.
        with tempfile.TemporaryDirectory() as tmp:
            cfg = _cfg(Path(tmp).resolve(), ())
            _finding_2 = _check_watcher(cfg, automatic=True)
            _name, status, msg = _finding_2.name, _finding_2.status, _finding_2.message
            self.assertIn(status, ('OK', 'INFO'))
            self.assertNotIn('watchdog', msg)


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
            with patch(
                'daecore.doctor.checks.index._declared_workspace_configs',
                return_value=[(None, None, cfg)],
            ):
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
            with patch(
                'daecore.doctor.checks.index._declared_workspace_configs',
                return_value=[(None, None, cfg)],
            ):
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
