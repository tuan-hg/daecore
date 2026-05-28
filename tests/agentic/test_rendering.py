"""Unit tests for agent-facing markdown renderers.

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
from daecore.agentic.rendering import (  # noqa: E402
    render_explain_markdown,
    render_maintenance_markdown,
)


def _maintenance_report() -> dict:
    return {
        'repo_root': '/repo',
        'index': {'chunk_count': 42, 'indexed_at': '2026-05-28T00:00:00Z'},
        'query_log': {'total_entries': 7},
        'generated_memory': {'record_count': 3},
        'eval_candidates': {
            'total_entries': 5,
            'path': 'eval/c.jsonl',
            'by_reason': {'ambiguous': 2},
            'planned_actions': {'mark_duplicate_count': 1, 'expire_count': 0, 'keep_repeated_count': 1},
        },
        'golden_set': {'exists': True},
        'issues': [
            {'severity': 'warning', 'code': 'index_stale', 'message': 'stale.', 'action': 'refresh.'},
        ],
        'recommendations': ['Promote high-signal pairs first.'],
    }


class MaintenanceRenderTests(unittest.TestCase):
    def test_renders_required_keys_without_error(self) -> None:
        out = render_maintenance_markdown(_maintenance_report())
        self.assertIn('# Daecore maintenance report', out)
        self.assertIn('`42`', out)
        self.assertIn('index_stale', out)

    def test_no_issues_emits_clean_line(self) -> None:
        report = _maintenance_report()
        report['issues'] = []
        out = render_maintenance_markdown(report)
        self.assertIn('No blockers detected', out)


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
