"""Render agent-facing reports for terminal output."""
from __future__ import annotations

import json
from typing import Any


def render_maintenance_markdown(report: dict[str, Any]) -> str:
    clean = {k: v for k, v in report.items() if not k.startswith('_')}
    lines = [
        '# Daecore maintenance report',
        '',
        f"- repo: `{clean['repo_root']}`",
        f"- index: `{clean['index']['chunk_count']}` chunks at `{clean['index'].get('indexed_at') or '?'}`",
        f"- query log entries: `{clean['query_log']['total_entries']}`",
        f"- generated memory records: `{clean.get('generated_memory', {}).get('record_count', 0)}`",
        f"- eval candidates: `{clean.get('eval_candidates', {}).get('total_entries', 0)}`",
        f"- golden set: `{'present' if clean['golden_set']['exists'] else 'missing'}`",
        '',
        '## Issues',
    ]
    if clean['issues']:
        for issue in clean['issues']:
            lines.append(
                f"- `{issue['severity']}` `{issue['code']}`: "
                f"{issue['message']} Action: {issue['action']}"
            )
    else:
        lines.append('- No blockers detected in the static maintenance pass.')
    candidates = clean.get('eval_candidates') or {}
    lines.extend(['', '## Eval candidate hygiene'])
    lines.append(f"- path: `{candidates.get('path') or '?'}`")
    lines.append(f"- by reason: `{json.dumps(candidates.get('by_reason', {}), sort_keys=True)}`")
    planned = candidates.get('planned_actions') or {}
    lines.append(
        "- planned safe actions: "
        f"`duplicates={planned.get('mark_duplicate_count', 0)}, "
        f"expire={planned.get('expire_count', 0)}, "
        f"keep_repeated={planned.get('keep_repeated_count', 0)}`"
    )
    lines.extend(['', '## Recommendations'])
    lines.extend(f"- {r}" for r in clean['recommendations'])
    return '\n'.join(lines) + '\n'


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
