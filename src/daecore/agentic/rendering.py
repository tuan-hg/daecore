"""Render agent-facing reports for terminal output."""
from __future__ import annotations

import json
from typing import Any


def render_explain_markdown(report: dict[str, Any]) -> str:
    lines = [
        f"# Daecore explain: {report['query']}",
        '',
        f"- pipeline: `{report['pipeline']}`",
        f"- index: `{report['index_path']}`",
        f"- stale: `{report.get('index_stale')}`",
        '',
    ]
    if report.get('error'):
        lines.append(f"ERROR: {report['error']}")
        return '\n'.join(lines) + '\n'
    if not report.get('results'):
        lines.append('No results.')
        return '\n'.join(lines) + '\n'
    for result in report['results']:
        evidence = result['evidence']
        title = result.get('title') or result.get('section_path') or result.get('source_path')
        lines.extend([
            f"## {evidence['rank']}. {title}",
            f"- source: `{evidence.get('source')}`",
            f"- path: `{evidence.get('source_path')}`",
            f"- chunk_id: `{evidence.get('chunk_id')}`",
            f"- content_hash: `{evidence.get('content_hash')}`",
            f"- pipeline: `{evidence.get('retrieval_pipeline')}`",
            f"- scores: `{json.dumps(evidence.get('scores', {}), sort_keys=True)}`",
            '',
            (result.get('text') or '')[:500],
            '',
        ])
    return '\n'.join(lines)
