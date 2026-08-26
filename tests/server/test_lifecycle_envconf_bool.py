"""Regression tests for Finding #4 — envconf.get() returns bool, not str.

``DAECORE_WARMUP_SKIP_REBUILD`` is registered with ``type_=bool`` in envconf;
calling ``.lower()`` on the returned bool raises ``AttributeError`` that
propagates outside the try block in ``_warmup``, killing daemon warmup
entirely. Fix: drop ``.lower()`` and the string-tuple comparison; use the
bool directly.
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
    cfg.memory_root = None
    cfg.repo_root = None
    cfg.index_path = str(tmp_path / "nonexistent_index")
    return cfg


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
        "daecore.server.lifecycle._profile",              # index 1
        "daecore.server.lifecycle._profile_state",        # index 2
        "daecore.server.lifecycle._get_searcher",         # index 3
        "daecore.server.lifecycle._resolve_rerank_eager", # index 4
        "daecore.server.lifecycle._index_is_stale",       # index 5
        "daecore.server.lifecycle._embed",                # index 6
        "daecore.server.lifecycle._start_background_rebuild",  # index 7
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
        mocks[3].return_value = MagicMock() # _get_searcher → fake SemanticSearcher
        mocks[4].return_value = (None, False)  # _resolve_rerank_eager → (mode, eager)
        mocks[5].return_value = False       # _index_is_stale → not stale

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
                mocks[5].return_value = True  # _index_is_stale → stale

                rebuild_mock = mocks[7]  # _start_background_rebuild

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
                mocks[5].return_value = True  # _index_is_stale -> stale

                rebuild_mock = mocks[7]  # _start_background_rebuild

                env = {
                    k: v for k, v in os.environ.items()
                    if k not in {"DAECORE_AUTO_REFRESH_ON_STALE", "DAECORE_WARMUP_SKIP_REBUILD"}
                }
                with patch.dict(os.environ, env, clear=True):
                    lifecycle._warmup()

                rebuild_mock.assert_not_called()
            finally:
                self._stop_all(patchers)

    def test_warmup_primes_eager_reranker_with_real_inference(self):
        """Eager warmup executes the model after embedder warmup has settled."""
        import tempfile
        import threading
        import time
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            index_file = tmp / "daecore.index"
            index_file.write_text("fake")

            patchers, mocks = self._patch_all_heavy(tmp)
            try:
                cfg_mock = _make_config(tmp)
                cfg_mock.index_path = str(index_file)
                self._configure_mocks(mocks, cfg_mock)
                mocks[4].return_value = ('replace', True)
                searcher_mock = mocks[3].return_value
                embed_finished = threading.Event()
                prime_observations = []

                def finish_embed(_text):
                    # Keep the parallel init window open long enough to prove
                    # reranker inference is not competing with embed inference.
                    time.sleep(0.05)
                    embed_finished.set()

                mocks[6].side_effect = finish_embed
                searcher_mock._warm_reranker.side_effect = (
                    lambda: prime_observations.append(embed_finished.is_set())
                )

                lifecycle._warmup()

                searcher_mock._warm_reranker.assert_called_once_with()
                self.assertEqual(prime_observations, [True])
            finally:
                self._stop_all(patchers)

    def test_warmup_surfaces_a_failed_embedder_execution(self):
        """A constructed model that cannot embed is not a ready recall path."""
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
                mocks[6].side_effect = RuntimeError("provider execution failed")

                with self.assertRaisesRegex(
                    RuntimeError, "critical embedder warm-up failed",
                ):
                    lifecycle._warmup()
            finally:
                self._stop_all(patchers)


if __name__ == "__main__":
    unittest.main()
