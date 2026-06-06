"""Regression tests for Finding #4 — envconf.get() returns bool, not str.

``DAECORE_DISABLE_MIGRATION`` and ``DAECORE_WARMUP_SKIP_REBUILD`` are
registered with ``type_=bool`` in envconf; calling ``.lower()`` on the
returned bool raises ``AttributeError``.

Two failure modes:

- ``_maybe_migrate_per_repo_memory`` (line 248): AttributeError is swallowed
  by the surrounding try/except, so migration silently fails on every start.
- ``_warmup`` (line 346): AttributeError propagates outside the try block,
  killing daemon warmup entirely.

Fix: drop ``.lower()`` and the string-tuple comparison; use the bool directly.
"""
from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))


# sqlite_vec, fastembed, and onnxruntime are hard daecore runtime deps installed
# in the venv. Stubbing them with empty ModuleType objects pollutes sys.modules
# session-wide, breaking any subsequent test that exercises real fastembed
# (test_storage ModelAllowList) or real vec0 virtual tables (test_delta_update,
# test_server registration tests that hit storage). conftest.py preloads real
# sqlite_vec; fastembed/onnxruntime are loaded transitively by daecore.retrieval.indexer.

from daecore.server import lifecycle  # noqa: E402

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_config(tmp_path: Path) -> object:
    """Return a minimal config-like object with the fields lifecycle reads."""
    cfg = MagicMock()
    cfg.memory_root = None          # suppress actual migration
    cfg.repo_root = None
    cfg.index_path = str(tmp_path / "nonexistent_index")
    return cfg


# ---------------------------------------------------------------------------
# Tests for _maybe_migrate_per_repo_memory (line 248)
# ---------------------------------------------------------------------------

class TestMaybeMigrateEnvconfBool(unittest.TestCase):

    def test_maybe_migrate_does_not_crash_on_default_envconf(self):
        """With no env vars set, calling _maybe_migrate must not raise AttributeError.

        The bug: ``envconf.get('DAECORE_DISABLE_MIGRATION').lower()`` raises
        AttributeError because the returned value is False (bool), not a str.
        The try/except in _warmup swallows this, so migration silently skips
        on every start. This test calls the function directly to expose the
        crash without the swallow.
        """
        config = MagicMock()
        config.memory_root = None  # makes the function return early after the flag check
        config.repo_root = None

        env_without_flag = {k: v for k, v in os.environ.items()
                            if k != "DAECORE_DISABLE_MIGRATION"}
        with patch.dict(os.environ, env_without_flag, clear=True):
            # Must not raise; returns None / no-ops due to memory_root=None
            lifecycle._maybe_migrate_per_repo_memory(config)

    def test_disable_migration_true_skips_migration(self):
        """When DAECORE_DISABLE_MIGRATION=1, the migration helper must not be called."""
        config = MagicMock()
        config.memory_root = str(Path.home() / ".daecore" / "memory")
        config.repo_root = str(Path.home())

        with patch.dict(os.environ, {"DAECORE_DISABLE_MIGRATION": "1"}, clear=False):
            with patch(
                "daecore.server.lifecycle.migrate_per_repo_memory_if_needed"
            ) as mock_migrate:
                lifecycle._maybe_migrate_per_repo_memory(config)
                mock_migrate.assert_not_called()

    def test_disable_migration_false_does_not_skip_migration_attempt(self):
        """When DAECORE_DISABLE_MIGRATION is unset/false, migration is attempted
        (subject to other guards like memory_root being None).

        This test only verifies no AttributeError; the actual migration
        no-ops because memory_root is None.
        """
        config = MagicMock()
        config.memory_root = None
        config.repo_root = None

        env_without_flag = {k: v for k, v in os.environ.items()
                            if k != "DAECORE_DISABLE_MIGRATION"}
        with patch.dict(os.environ, env_without_flag, clear=True):
            # Should complete without raising
            lifecycle._maybe_migrate_per_repo_memory(config)


# ---------------------------------------------------------------------------
# Tests for _warmup (line 346)
# ---------------------------------------------------------------------------

class TestWarmupSkipRebuildEnvconfBool(unittest.TestCase):
    """_warmup reads DAECORE_WARMUP_SKIP_REBUILD via envconf.get() which
    returns bool. Calling .lower() on the result raises AttributeError
    that propagates outside the try/except — daemon startup is killed.

    These tests mock out all the heavy work inside _warmup so only the
    env-var-reading codepath is exercised.
    """

    # Actual callables confirmed by reading lifecycle.py source.
    # _get_reranker does NOT exist; reranker init is via searcher._init_reranker.
    _HEAVY_PATCHES = [
        "daecore.server.lifecycle._get_config",           # index 0
        "daecore.server.lifecycle._maybe_migrate_per_repo_memory",  # index 1
        "daecore.server.lifecycle._profile",              # index 2
        "daecore.server.lifecycle._profile_state",        # index 3
        "daecore.server.lifecycle._get_searcher",         # index 4
        "daecore.server.lifecycle._resolve_rerank_eager", # index 5
        "daecore.server.lifecycle._index_is_stale",       # index 6
        "daecore.server.lifecycle._embed",                # index 7
        "daecore.server.lifecycle._start_background_rebuild",  # index 8
    ]

    def _patch_all_heavy(self, tmp_path: Path):
        """Return a list of (patchers, mocks) for all heavy callables."""
        patchers = []
        for target in self._HEAVY_PATCHES:
            p = patch(target)
            patchers.append(p)
        mocks = [p.start() for p in patchers]
        return patchers, mocks

    def _stop_all(self, patchers):
        for p in patchers:
            try:
                p.stop()
            except RuntimeError:
                pass

    def _configure_mocks(self, mocks, cfg_mock):
        """Wire up the standard return values for warmup mocks."""
        mocks[0].return_value = cfg_mock    # _get_config
        mocks[4].return_value = MagicMock() # _get_searcher → fake SemanticSearcher
        mocks[5].return_value = (None, False)  # _resolve_rerank_eager → (mode, eager)
        mocks[6].return_value = False       # _index_is_stale → not stale

    def test_warmup_skip_flag_default_does_not_crash(self):
        """With DAECORE_WARMUP_SKIP_REBUILD unset, _warmup must not raise AttributeError.

        The bug: ``envconf.get('DAECORE_WARMUP_SKIP_REBUILD').lower()`` raises
        AttributeError (returns False, not a str) and propagates outside the
        try/except in _warmup, killing daemon startup.
        """
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            # Fake index exists so is_first_build=False; stale=False so no rebuild
            index_file = tmp / "daecore.index"
            index_file.write_text("fake")

            patchers, mocks = self._patch_all_heavy(tmp)
            try:
                cfg_mock = _make_config(tmp)
                cfg_mock.index_path = str(index_file)
                self._configure_mocks(mocks, cfg_mock)

                env_without_flag = {k: v for k, v in os.environ.items()
                                    if k != "DAECORE_WARMUP_SKIP_REBUILD"}
                with patch.dict(os.environ, env_without_flag, clear=True):
                    # Must not raise AttributeError
                    lifecycle._warmup()
            finally:
                self._stop_all(patchers)

    def test_warmup_skip_rebuild_true_skips_rebuild(self):
        """When DAECORE_WARMUP_SKIP_REBUILD=1, the background rebuild must not start.

        Specifically: _start_background_rebuild must not be called when
        skip=True even if the index is stale (is_stale=True, is_first_build=False).
        """
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            # Index exists (not first-build) but IS stale
            index_file = tmp / "daecore.index"
            index_file.write_text("fake")

            patchers, mocks = self._patch_all_heavy(tmp)
            try:
                cfg_mock = _make_config(tmp)
                cfg_mock.index_path = str(index_file)
                self._configure_mocks(mocks, cfg_mock)
                mocks[6].return_value = True  # _index_is_stale → stale

                rebuild_mock = mocks[8]  # _start_background_rebuild

                with patch.dict(os.environ,
                                {"DAECORE_WARMUP_SKIP_REBUILD": "1"},
                                clear=False):
                    lifecycle._warmup()

                # With skip=True, background rebuild must NOT be dispatched
                rebuild_mock.assert_not_called()
            finally:
                self._stop_all(patchers)

    def test_warmup_stale_default_serves_existing_without_rebuild(self):
        """Stale warmup does not rebuild unless AUTO_REFRESH is explicitly set."""
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            index_file = tmp / "daecore.index"
            index_file.write_text("fake")

            patchers, mocks = self._patch_all_heavy(tmp)
            try:
                cfg_mock = _make_config(tmp)
                cfg_mock.index_path = str(index_file)
                self._configure_mocks(mocks, cfg_mock)
                mocks[6].return_value = True  # _index_is_stale -> stale

                rebuild_mock = mocks[8]  # _start_background_rebuild

                env = {
                    k: v for k, v in os.environ.items()
                    if k not in {"DAECORE_AUTO_REFRESH_ON_STALE", "DAECORE_WARMUP_SKIP_REBUILD"}
                }
                with patch.dict(os.environ, env, clear=True):
                    lifecycle._warmup()

                rebuild_mock.assert_not_called()
            finally:
                self._stop_all(patchers)


if __name__ == "__main__":
    unittest.main()
