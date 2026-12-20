"""Markdown for memory content, annotations, deliveries and file notices."""
from __future__ import annotations

import json

from daecore.evidence_dates import date_label

from .history import body_lines, correction_lines, event_lines, retirement_lines
from .presentation import label_lines


def memory_lines(payload, shown):
    record = payload['record']
    return [
        *_content(payload, record),
        *retirement_lines(payload, shown),
        *_continuity(record),
        *_annotations((payload.get('annotations') or {}).get('active') or [], shown),
        *_posteriors(record),
        *_deliveries(payload.get('delivered_queries') or {}),
        *_missing_names(payload.get('code_references') or {}),
        *correction_lines(payload, shown),
        *body_lines(payload, shown),
        *event_lines(payload.get('events') or {}),
    ]


def _content(payload, record):
    lines = []
    if facts := payload.get('recall_returns'):
        lines += [f"- Last returned by recall: {facts['last_returned_by_recall'] or 'Never'}",
                  f"- Times returned by recall: {facts['times_returned_by_recall']}",
                  f"- Distinct returns: {facts['distinct_returns']}"]
    lines += [
        f"- current: `{record['current']}`",
        f"- revision_identity: `{record['revision_identity']}`",
        f"- origin: `{record['origin']}"
        + (f".{record['origin_subtype']}" if record.get('origin_subtype') else '')
        + f"` governance=`{record['governance']}`",
        *label_lines(record),
        f'- {date_label(record, str)}',
        '',
        '## Content',
        '',
        record['content'],
        '',
    ]
    return lines


def _continuity(record):
    lines = []
    continuity = record.get('continuity')
    continuity_summary = (
        continuity.get('summary') if isinstance(continuity, dict) else None
    )
    if continuity_summary:
        lines += ['## Continuity', '', str(continuity_summary), '']
    return lines


def _annotations(annotations, shown):
    lines = []
    if annotations:
        lines += ['## Annotations', '']
        for annotation in annotations:
            content = ' '.join(str(annotation.get('content') or '').splitlines())[:120]
            lines.append(
                f"- `{annotation.get('at')}` by `{annotation.get('client') or 'unknown client'}` "
                f"model=`{annotation.get('model') or 'unknown'}` "
                f"(`{shown(annotation.get('event_id'))}`): {content}"
            )
            cited = [entry.get('target_id') for entry in annotation.get('citations') or []]
            if cited:
                lines.append(
                    '  - cites: '
                    + ', '.join(f'`{shown(ref)}`' for ref in cited)
                )
        lines.append('')
    return lines


def _posteriors(record):
    lines = []
    posteriors = record.get('facet_posteriors')
    if posteriors:
        lines += [
            '## Posteriors',
            '',
            '```json',
            json.dumps(posteriors, indent=2, sort_keys=True),
            '```',
            '',
        ]
    return lines


def _deliveries(delivered):
    lines = []
    rows = delivered.get('rows') or []
    if delivered.get('unavailable'):
        lines += [
            '## Delivered queries',
            '',
            '- delivery ledger unavailable; retained deliveries unknown',
            '',
        ]
    elif rows:
        lines += [f"## Delivered queries ({delivered.get('total', 0)} retained)", '']
        for row in rows:
            distinct = ' (distinct return)' if row.get('counted') else ''
            details = ' '.join(f'{key}=`{row[key]}`' for key in ('focus', 'occurrence_id', 'retrieval_identity',
                                                                 'score_kind') if row.get(key) is not None)
            lines.append(
                f"- `{row.get('created_at')}` rank {row.get('final_rank')}{distinct} "
                f"asking app=`{row.get('requester') or 'unknown'}` {details}".rstrip()
            )
        if delivered.get('continuation'):
            lines.append(f"_More deliveries: rerun with --cursor {delivered['continuation']}_")
        lines.append('')
    return lines


def _missing_names(names):
    lines = []
    if names.get('total'):
        lines += [f"## Missing code references ({names['total']})", '',
                  'Daecore saw these names after the memory was written, and no check of your projects has found '
                  'them since; that alone does not make the memory wrong. Verify advice that depends on them.', '']
        if names.get('published_at'):
            lines += [f"As of the check published `{names['published_at']}`.", '']
        for name in names['items']:
            lines.append(f"- `{name['reference']}`, not found since `{name['since']}`")
            for workspace in name['workspaces']:
                move = f"; moved to `{workspace['moved_to']}`" if 'moved_to' in workspace else ''
                lines.append(f"  {workspace['workspace']}: missing since `{workspace['missing_since']}`{move}")
        lines.append('')
    return lines
