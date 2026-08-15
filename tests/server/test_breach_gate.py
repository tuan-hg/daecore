"""Breach gate on the recall hot path.

An active ``~/.daecore/.breach_active`` sentinel MUST refuse recall
through any MCP tool wrapped by ``mcp_tool_guard(..., breach_check=True)``.
Without this gate the chain-break breach state stays purely diagnostic
while recall continues to serve potentially-tampered rows.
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


class BreachGateTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = Path(tempfile.mkdtemp(prefix='daecore-ecs-test-'))
        self.addCleanup(self._cleanup)
        # These tests exercise the BREACH gate; the warm-admission gate in the
        # same guard must stay disarmed regardless of process state (any
        # earlier test that booted the daemon serving path arms it globally,
        # sometimes from a background thread).
        import daecore.server.tool_runtime as tool_runtime
        self._tool_runtime = tool_runtime
        self._saved_warm_flag = tool_runtime._WARM_GATE_ENABLED
        tool_runtime._WARM_GATE_ENABLED = False
        self.addCleanup(self._restore_warm_flag)

    def _restore_warm_flag(self) -> None:
        self._tool_runtime._WARM_GATE_ENABLED = self._saved_warm_flag

    def _cleanup(self) -> None:
        shutil.rmtree(self._tmp, ignore_errors=True)

    def _seed_breach(self) -> None:
        from daecore.assurance.integrity.breach import BreachWatcher
        BreachWatcher(self._tmp).check_page_checksum(conn=None, verifier=lambda _c: False)

    def test_guarded_tool_refuses_recall_when_breach_active(self) -> None:
        from daecore.server.tool_runtime import McpError, mcp_tool_guard
        self._seed_breach()

        @mcp_tool_guard('recall_memory', breach_check=True)
        def _inner(query: str) -> str:
            return f'hit:{query}'

        with patch('daecore.paths.home', return_value=self._tmp):
            with self.assertRaises(McpError) as ctx:
                _inner('test')
        self.assertIn('breach active', ctx.exception.error.message.lower())
        self.assertTrue(ctx.exception.error.data.get('breach_active'))

    def test_guarded_tool_allows_recall_when_no_breach(self) -> None:
        from daecore.server.tool_runtime import mcp_tool_guard

        @mcp_tool_guard('recall_memory', breach_check=True)
        def _inner(query: str) -> str:
            return f'hit:{query}'

        with patch('daecore.paths.home', return_value=self._tmp):
            result = _inner('test')
        self.assertEqual(result, 'hit:test')

    def test_non_recall_tool_bypasses_breach_gate(self) -> None:
        """Tools that do NOT pass breach_check=True must run normally
        even with an active breach sentinel (e.g., daecore_session_token_budget)."""
        from daecore.server.tool_runtime import mcp_tool_guard
        self._seed_breach()

        @mcp_tool_guard('daecore_session_token_budget')
        def _inner(arg: str) -> str:
            return f'ok:{arg}'

        with patch('daecore.paths.home', return_value=self._tmp):
            result = _inner('x')
        self.assertEqual(result, 'ok:x')

    def test_guarded_tool_refuses_when_watcher_raises_unexpected(self) -> None:
        """Fail-closed: an undecidable gate raises McpError, never a raw exception.

        If ``BreachWatcher.assert_recall_allowed`` raises an exception
        other than ``BreachRefusedError`` (corrupt venv, partial
        install, transient I/O race), the gate must refuse recall via
        a structured ``McpError`` carrying ``breach_gate_undecidable``.
        Bypassing under "unknown" would let a corrupt install silently
        serve recall past tamper detection.
        """
        from daecore.server.tool_runtime import McpError, mcp_tool_guard

        @mcp_tool_guard('recall_memory', breach_check=True)
        def _inner(query: str) -> str:
            return f'hit:{query}'

        with patch(
            'daecore.assurance.integrity.breach.BreachWatcher.assert_recall_allowed',
            side_effect=RuntimeError('catastrophic watcher failure'),
        ):
            with patch('daecore.paths.home', return_value=self._tmp):
                with self.assertRaises(McpError) as ctx:
                    _inner('test')
        self.assertIn('undecidable', ctx.exception.error.message.lower())
        self.assertTrue(ctx.exception.error.data.get('breach_gate_undecidable'))
        self.assertEqual(ctx.exception.error.data.get('reason'), 'RuntimeError')


if __name__ == '__main__':  # pragma: no cover
    unittest.main()
