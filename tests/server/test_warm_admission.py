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
    ) -> None:
        self._reranker_warmed = warmed
        self._reranker_failed_at = 123.0 if failed else None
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


class WarmAdmissionGateTests(unittest.TestCase):
    """The guard-side refusal, scoped to armed daemons + recall-class tools."""

    def setUp(self) -> None:
        self._tmp = Path(tempfile.mkdtemp(prefix='daecore-warm-gate-'))
        self.addCleanup(shutil.rmtree, self._tmp, True)
        import daecore.server.tool_runtime as tool_runtime
        self._tool_runtime = tool_runtime
        self._saved_flag = tool_runtime._WARM_GATE_ENABLED
        self.addCleanup(self._restore_flag)

    def _restore_flag(self) -> None:
        self._tool_runtime._WARM_GATE_ENABLED = self._saved_flag

    def _recall_tool(self):
        from daecore.server.tool_runtime import mcp_tool_guard

        @mcp_tool_guard('recall_memory', breach_check=True)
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
            'daecore.server.lifecycle._start_salience_warm',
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

    def test_armed_gate_reports_reranker_component(self) -> None:
        from daecore.server.tool_runtime import (
            McpError,
            enable_warm_admission_gate,
        )
        enable_warm_admission_gate()
        tool = self._recall_tool()
        with patch(
            'daecore.server.lifecycle._content_serving_cold',
            return_value='reranker',
        ), patch(
            'daecore.server.lifecycle._start_salience_warm',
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

        @mcp_tool_guard('daecore_session_token_budget')
        def _inner(arg: str) -> str:
            return f'ok:{arg}'

        with patch(
            'daecore.server.lifecycle._content_serving_cold',
            return_value='recall-path',
        ), patch('daecore.paths.home', return_value=self._tmp):
            self.assertEqual(_inner('x'), 'ok:x')


if __name__ == '__main__':  # pragma: no cover
    unittest.main()
