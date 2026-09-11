"""Warm-aware admission for recall-class MCP tools.

A recall admitted while a model is cold pays the cold ONNX load inside the
tool deadline; under CPU contention the load exceeds the deadline and the
post-timeout watchdog hard-exits the daemon MID-LOAD — so the next call
finds a cold daemon again and the crash-respawn cycle repeats without a
single recall succeeding. The gate refuses fast with a retryable structured
error and kicks the background warm instead.

The gate is armed ONLY by the daemon serve path; CLI/direct/test callers run
against stubbed or fast-loading state and must never be refused.
"""
from __future__ import annotations

import shutil
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / 'src'
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))


class _FakeSearcher:
    def __init__(
        self,
        *,
        warmed: bool = False,
        failed: bool = False,
        rerank_requested: bool = True,
        unserved: bool = False,
    ) -> None:
        self._reranker_warmed = warmed
        self._reranker_failed_at = 123.0 if failed else None
        self._reranker_unserved = unserved
        self._rerank_requested_value = rerank_requested

    def _rerank_requested(self) -> bool:
        return self._rerank_requested_value


class ContentServingColdTests(unittest.TestCase):
    """The pure cold-component predicate over published daemon state."""

    def test_cold_when_singletons_missing(self) -> None:
        from daecore.server import _state
        from daecore.server.lifecycle import _content_serving_cold
        with patch.object(_state, '_model', None), \
                patch.object(_state, '_searcher', None):
            self.assertEqual(_content_serving_cold(), 'recall-path')

    def test_reranker_cold_until_primed(self) -> None:
        """Unprimed covers BOTH hazards: no attempt yet (inline session
        construction) and constructed-but-unprimed (the first inference pays
        the deferred graph/kernel work). Neither may run in-request."""
        from daecore.server import _state
        from daecore.server.lifecycle import _content_serving_cold
        searcher = _FakeSearcher(warmed=False, failed=False)
        with patch.object(_state, '_model', object()), \
                patch.object(_state, '_searcher', searcher):
            self.assertEqual(_content_serving_cold(), 'reranker')

    def test_warm_once_reranker_primed(self) -> None:
        from daecore.server import _state
        from daecore.server.lifecycle import _content_serving_cold
        searcher = _FakeSearcher(warmed=True)
        with patch.object(_state, '_model', object()), \
                patch.object(_state, '_searcher', searcher):
            self.assertIsNone(_content_serving_cold())

    def test_failed_reranker_admits_fusion_only_serving(self) -> None:
        """A failed reranker (torn down into backoff) admits recall: the
        search path serves fusion-only — its designed fallback — and
        `_init_reranker`'s backoff governs the retry."""
        from daecore.server import _state
        from daecore.server.lifecycle import _content_serving_cold
        searcher = _FakeSearcher(warmed=False, failed=True)
        with patch.object(_state, '_model', object()), \
                patch.object(_state, '_searcher', searcher):
            self.assertIsNone(_content_serving_cold())

    def test_an_unserved_rerank_role_is_the_warm_fusion_posture(self) -> None:
        """A profile that registers no rerank realization (the CPU profile)
        never constructs a session, so "unprimed" would be permanent: every
        MCP recall on such an installation was refused as models-warming
        while the CLI, which never passes this gate, served fusion order."""
        from daecore.server import _state
        from daecore.server.lifecycle import _content_serving_cold
        searcher = _FakeSearcher(warmed=False, failed=False, unserved=True)
        with patch.object(_state, '_model', object()), \
                patch.object(_state, '_searcher', searcher):
            self.assertIsNone(_content_serving_cold())

    def test_warm_when_rerank_disabled(self) -> None:
        from daecore.server import _state
        from daecore.server.lifecycle import _content_serving_cold
        searcher = _FakeSearcher(warmed=False, rerank_requested=False)
        with patch.object(_state, '_model', object()), \
                patch.object(_state, '_searcher', searcher):
            self.assertIsNone(_content_serving_cold())

    def test_introspection_surprise_reads_warm(self) -> None:
        from daecore.server import _state
        from daecore.server.lifecycle import _content_serving_cold

        class _Weird:
            def _rerank_requested(self):
                raise RuntimeError('exotic searcher')

        with patch.object(_state, '_model', object()), \
                patch.object(_state, '_searcher', _Weird()):
            self.assertIsNone(_content_serving_cold())

    def test_failed_warm_thread_start_leaves_the_next_attempt_available(self) -> None:
        from daecore.server import _state
        from daecore.server.lifecycle import _start_recall_path_warm

        with patch.object(_state, '_recall_warm_start_started', False), patch(
            'daecore.server.lifecycle.threading.Thread',
        ) as thread:
            thread.return_value.start.side_effect = RuntimeError('thread unavailable')
            with self.assertRaisesRegex(RuntimeError, 'thread unavailable'):
                _start_recall_path_warm()
            self.assertFalse(_state._recall_warm_start_started)


class WarmAdmissionGateTests(unittest.TestCase):
    """The guard-side refusal, scoped to armed daemons + recall-class tools."""

    def setUp(self) -> None:
        self._tmp = Path(tempfile.mkdtemp(prefix='daecore-warm-gate-'))
        self.addCleanup(shutil.rmtree, self._tmp, True)
        import daecore.server.tool_runtime as tool_runtime
        self._tool_runtime = tool_runtime
        self._saved_flag = tool_runtime._WARM_GATE_ENABLED
        self.addCleanup(self._restore_flag)
        # Pin the module DEFAULT rather than inheriting process state: any
        # earlier test that exercised the daemon serving path (transport
        # startup arms the gate, sometimes from a background thread) would
        # otherwise leak an armed gate into the disarmed-default assertions.
        tool_runtime._WARM_GATE_ENABLED = False

    def _restore_flag(self) -> None:
        self._tool_runtime._WARM_GATE_ENABLED = self._saved_flag

    def _recall_tool(self):
        from daecore.server.tool_runtime import mcp_tool_guard

        @mcp_tool_guard('recall', breach_check=True, content_readiness=True)
        def _inner(query: str) -> str:
            return f'hit:{query}'

        return _inner

    def test_gate_disarmed_by_default_admits_cold_state(self) -> None:
        tool = self._recall_tool()
        with patch(
            'daecore.server.lifecycle._content_serving_cold',
            return_value='recall-path',
        ), patch('daecore.paths.home', return_value=self._tmp):
            self.assertEqual(tool('q'), 'hit:q')

    def test_armed_gate_refuses_cold_recall_and_kicks_warm(self) -> None:
        from daecore.server.tool_runtime import (
            MCP_TOOL_WARMING_ERROR_CODE,
            McpError,
            enable_warm_admission_gate,
        )
        enable_warm_admission_gate()
        tool = self._recall_tool()
        with patch(
            'daecore.server.lifecycle._content_serving_cold',
            return_value='recall-path',
        ), patch(
            'daecore.server.lifecycle._start_recall_path_warm',
        ) as warm_kick, patch('daecore.paths.home', return_value=self._tmp):
            with self.assertRaises(McpError) as ctx:
                tool('q')
        error = ctx.exception.error
        self.assertEqual(error.code, MCP_TOOL_WARMING_ERROR_CODE)
        self.assertIn('warming', error.message)
        self.assertTrue(error.data.get('models_warming'))
        self.assertTrue(error.data.get('retryable'))
        self.assertEqual(error.data.get('cold_component'), 'recall-path')
        warm_kick.assert_called_once_with()

    def test_known_cold_path_still_refuses_if_background_warm_cannot_start(self) -> None:
        """Thread exhaustion cannot convert known-cold into admitted work."""
        from daecore.server.tool_runtime import (
            McpError,
            enable_warm_admission_gate,
        )

        enable_warm_admission_gate()
        tool = self._recall_tool()
        with patch(
            'daecore.server.lifecycle._content_serving_cold',
            return_value='recall-path',
        ), patch(
            'daecore.server.lifecycle._start_recall_path_warm',
            side_effect=RuntimeError('thread unavailable'),
        ), patch('daecore.paths.home', return_value=self._tmp):
            with self.assertRaises(McpError) as ctx:
                tool('q')

        self.assertTrue(ctx.exception.error.data.get('models_warming'))
        self.assertEqual(
            ctx.exception.error.data.get('cold_component'), 'recall-path',
        )

    def test_armed_gate_reports_reranker_component(self) -> None:
        """UNPRIMED refuses (`_rerank` would prime inline on the request
        path); FAILED admits fusion-only — the predicate says not-cold."""
        from daecore.server.tool_runtime import McpError, enable_warm_admission_gate
        enable_warm_admission_gate()
        tool = self._recall_tool()
        with patch(
            'daecore.server.lifecycle._content_serving_cold',
            return_value='reranker',
        ), patch(
            'daecore.server.lifecycle._start_recall_path_warm',
        ), patch('daecore.paths.home', return_value=self._tmp):
            with self.assertRaises(McpError) as ctx:
                tool('q')
        self.assertEqual(ctx.exception.error.data.get('cold_component'), 'reranker')

    def test_armed_gate_admits_when_warm(self) -> None:
        from daecore.server.tool_runtime import enable_warm_admission_gate
        enable_warm_admission_gate()
        tool = self._recall_tool()
        with patch(
            'daecore.server.lifecycle._content_serving_cold',
            return_value=None,
        ), patch('daecore.paths.home', return_value=self._tmp):
            self.assertEqual(tool('q'), 'hit:q')

    def test_armed_gate_fails_open_on_introspection_error(self) -> None:
        """Availability gate, not security: undecidable warm state admits
        (contrast the fail-closed breach gate)."""
        from daecore.server.tool_runtime import enable_warm_admission_gate
        enable_warm_admission_gate()
        tool = self._recall_tool()
        with patch(
            'daecore.server.lifecycle._content_serving_cold',
            side_effect=RuntimeError('introspection broke'),
        ), patch('daecore.paths.home', return_value=self._tmp):
            self.assertEqual(tool('q'), 'hit:q')

    def test_non_recall_tool_never_gated(self) -> None:
        from daecore.server.tool_runtime import (
            enable_warm_admission_gate,
            mcp_tool_guard,
        )
        enable_warm_admission_gate()

        @mcp_tool_guard('health')
        def _inner(arg: str) -> str:
            return f'ok:{arg}'

        with patch(
            'daecore.server.lifecycle._content_serving_cold',
            return_value='recall-path',
        ), patch('daecore.paths.home', return_value=self._tmp):
            self.assertEqual(_inner('x'), 'ok:x')


class StagingAdmissionTests(unittest.TestCase):
    """A first-run download is minutes, not seconds — the refusal must say so.

    The gate already refuses a cold recall; without a staging signal its notice
    reads identically to a two-second warm, so a client retries on the warm
    cadence for the length of a 150 MB download.
    """

    def setUp(self) -> None:
        self._tmp = Path(tempfile.mkdtemp(prefix='daecore-staging-gate-'))
        self.addCleanup(shutil.rmtree, self._tmp, True)
        import daecore.server.tool_runtime as tool_runtime
        self._tool_runtime = tool_runtime
        self._saved_flag = tool_runtime._WARM_GATE_ENABLED
        self.addCleanup(self._restore_flag)
        # Pin the module default — see WarmAdmissionGateTests.setUp.
        tool_runtime._WARM_GATE_ENABLED = False

    def _restore_flag(self) -> None:
        self._tool_runtime._WARM_GATE_ENABLED = self._saved_flag

    def _recall_tool(self):
        from daecore.server.tool_runtime import mcp_tool_guard

        @mcp_tool_guard('recall', breach_check=True, content_readiness=True)
        def _inner(query: str) -> str:
            return f'hit:{query}'

        return _inner

    def test_call_during_staging_returns_the_staging_notice(self) -> None:
        from daecore.inference.model import assets
        from daecore.inference.model.registry import embed_bundle
        from daecore.server.tool_runtime import (
            MCP_TOOL_WARMING_ERROR_CODE,
            McpError,
            enable_warm_admission_gate,
        )
        enable_warm_admission_gate()
        tool = self._recall_tool()
        with patch(
            'daecore.server.lifecycle._content_serving_cold',
            return_value='recall-path',
        ), patch(
            'daecore.server.lifecycle._start_recall_path_warm',
        ), patch('daecore.paths.home', return_value=self._tmp):
            # Stand in for the preparation thread mid-download: it holds the
            # per-bundle stage lock (keyed under the patched home) with the
            # staging sibling it creates on disk. Must return, never queue.
            bundle = embed_bundle('daecore/embeddinggemma-300m-memory-ft-v1')
            assets.bundle_staging_dir(bundle.dir()).mkdir(parents=True)
            lock = assets._thread_lock(bundle.dir())
            self.assertTrue(lock.acquire(blocking=False))
            try:
                with self.assertRaises(McpError) as ctx:
                    tool('q')
            finally:
                lock.release()
        error = ctx.exception.error
        self.assertEqual(error.code, MCP_TOOL_WARMING_ERROR_CODE)
        self.assertIn('staging', error.message)
        self.assertTrue(error.data.get('models_staging'))
        self.assertTrue(error.data.get('retryable'))
        # A retry cadence sized for a download, not for a warm.
        self.assertGreater(error.data.get('retry_after_sec'), 5)

    def test_no_staging_keeps_the_plain_warming_notice(self) -> None:
        from daecore.server.tool_runtime import (
            McpError,
            enable_warm_admission_gate,
        )
        enable_warm_admission_gate()
        tool = self._recall_tool()
        with patch(
            'daecore.server.lifecycle._content_serving_cold',
            return_value='recall-path',
        ), patch(
            'daecore.server.lifecycle._start_recall_path_warm',
        ), patch('daecore.paths.home', return_value=self._tmp):
            with self.assertRaises(McpError) as ctx:
                tool('q')
        self.assertIsNone(ctx.exception.error.data.get('models_staging'))
        self.assertIn('warming', ctx.exception.error.message)

    def test_staging_reached_past_the_gate_still_refuses_structurally(self) -> None:
        """An ungated tool, or a stage that started after the gate ran, must
        still get the structured retryable answer — never a bare error."""
        from daecore.inference.model.registry import ModelStagingInProgress
        from daecore.server.tool_runtime import (
            MCP_TOOL_WARMING_ERROR_CODE,
            _known_tool_error,
        )
        error = _known_tool_error(
            'recall_memory', 'runtime:session',
            ModelStagingInProgress('gte is being staged by another thread'),
        )
        self.assertIsNotNone(error)
        self.assertEqual(error.error.code, MCP_TOOL_WARMING_ERROR_CODE)
        self.assertTrue(error.error.data.get('models_staging'))
        self.assertTrue(error.error.data.get('retryable'))


class ModelGetterStagingTests(unittest.TestCase):
    """`_get_model` must neither block on a running stage nor hold the
    singleton lock across one.

    Staging under `_singleton_lock` is what turned a slow first run into a
    hang: `make_embedder` re-enters staging, so the lock was held for the whole
    download — and `_content_serving_cold`, the very check meant to refuse
    fast, reads that same lock.
    """

    def test_refuses_fast_while_another_thread_stages(self) -> None:
        from daecore.inference.model import assets
        from daecore.inference.model import registry as model_registry
        from daecore.server import _state
        from daecore.server.lifecycle import _get_model

        # An isolated home makes the bundle definitively not-ready, so the
        # getter reaches the per-bundle stage lock (keyed by the bundle dir).
        tmp = Path(tempfile.mkdtemp(prefix='daecore-getter-stage-'))
        self.addCleanup(shutil.rmtree, tmp, True)
        with patch('daecore.paths.home', return_value=tmp):
            bundle = model_registry.embed_bundle('daecore/embeddinggemma-300m-memory-ft-v1')
            lock = assets._thread_lock(bundle.dir())
            self.assertTrue(lock.acquire(blocking=False))
            try:
                cfg = type('C', (), {'embedder_model': 'daecore/embeddinggemma-300m-memory-ft-v1'})()
                with patch.object(_state, '_model', None), patch(
                    'daecore.server.lifecycle._get_config', return_value=cfg,
                ), patch('daecore.server.lifecycle.make_embedder') as make:
                    with self.assertRaises(model_registry.ModelStagingInProgress):
                        _get_model()
                # Never reached construction — where the second (blocking)
                # staging attempt lives — and the singleton lock stays free
                # for ANOTHER thread (it is an RLock, so asking from this
                # thread would always say yes) while the gate runs on the
                # request thread.
                make.assert_not_called()
                self.assertTrue(self._acquirable_from_another_thread())
            finally:
                lock.release()

    @staticmethod
    def _acquirable_from_another_thread() -> bool:
        from daecore.server import _state

        result: list[bool] = []

        def _probe() -> None:
            acquired = _state._singleton_lock.acquire(blocking=False)
            result.append(acquired)
            if acquired:
                _state._singleton_lock.release()

        thread = threading.Thread(target=_probe)
        thread.start()
        thread.join(timeout=5)
        return bool(result and result[0])

    def test_admission_gate_answers_while_the_model_is_being_built(self) -> None:
        """The regression this closes: embedder construction re-enters
        staging, so running it under `_singleton_lock` held that lock for the
        whole first-run download — and `_content_serving_cold` reads the same
        lock, so the check meant to refuse fast blocked instead, every tool
        call queued, and the deadline watchdog hard-exited mid-download."""
        from daecore.server import _state
        from daecore.server.lifecycle import _content_serving_cold, _get_model

        building = threading.Event()
        release = threading.Event()

        def _slow_build(**_kwargs):
            building.set()
            release.wait(timeout=10)
            return object()

        cfg = type('C', (), {'embedder_model': 'BAAI/bge-base-en-v1.5'})()
        with patch.object(_state, '_model', None), \
                patch.object(_state, '_searcher', None), \
                patch('daecore.server.lifecycle._get_config', return_value=cfg), \
                patch('daecore.server.lifecycle.make_embedder', side_effect=_slow_build), \
                patch('daecore.server.lifecycle.query_path_providers', return_value=None):
            builder = threading.Thread(target=_get_model, daemon=True)
            builder.start()
            try:
                self.assertTrue(
                    building.wait(timeout=5), 'construction never started',
                )
                answered: list[str | None] = []
                probe = threading.Thread(
                    target=lambda: answered.append(_content_serving_cold()),
                    daemon=True,
                )
                probe.start()
                probe.join(timeout=5)
                self.assertTrue(
                    answered, 'the admission gate blocked behind model construction',
                )
                self.assertEqual(answered[0], 'recall-path')
            finally:
                release.set()
                builder.join(timeout=10)


if __name__ == '__main__':  # pragma: no cover
    unittest.main()
