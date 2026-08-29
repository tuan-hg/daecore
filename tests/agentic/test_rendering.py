"""Unit tests for the retained explain renderer.

Defect class: producer/renderer key drift. The renderers index required
keys on the report dicts; a key the producer stops emitting becomes a
KeyError at render time. These tests pin the renderer's required-key set
against representative report shapes.
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / 'src'
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from daecore.agentic.evidence import attach_evidence  # noqa: E402
from daecore.agentic.rendering import render_explain_markdown  # noqa: E402


class ExplainRenderTests(unittest.TestCase):
    def test_error_path_short_circuits(self) -> None:
        report = {'query': 'q', 'pipeline': 'hybrid', 'index_path': '/i', 'error': 'index_missing'}
        out = render_explain_markdown(report)
        self.assertIn('ERROR: index_missing', out)

    def test_no_results_path(self) -> None:
        report = {'query': 'q', 'pipeline': 'hybrid', 'index_path': '/i', 'results': []}
        self.assertIn('No results.', render_explain_markdown(report))

    def test_results_path_uses_attached_evidence(self) -> None:
        results = attach_evidence(
            [{'chunk_id': 'c1', 'source': 'lessons', 'source_path': 'd.md', 'text': 'body'}],
            object(),
            pipeline='hybrid',
        )
        report = {
            'query': 'q', 'pipeline': 'hybrid', 'index_path': '/i',
            'index_stale': False, 'results': results,
        }
        out = render_explain_markdown(report)
        self.assertIn('## 1.', out)
        self.assertIn('chunk_id', out)


if __name__ == '__main__':  # pragma: no cover
    unittest.main()
