"""Markdown for documents, passages and their adjacent text."""
from __future__ import annotations

from daecore import term
from daecore.evidence_dates import date_label

from .presentation import label_lines


def document_lines(document):
    return [
        f"- source: `{document['source_path']}` section=`{document['section_path']}`",
        f"- corpus_state: `{document['corpus_state']}`",
        f'- {date_label(document, str)}',
        '', '## Indexed text', '', document['content'], '',
    ]


def passage_lines(payload, shown):
    occurrence = payload['occurrence']
    lines = [
        f"- source: `{occurrence.get('source')}` path=`{occurrence.get('source_path')}` "
        f"section=`{occurrence.get('section_path')}`",
        f"- corpus_state: `{occurrence.get('corpus_state')}` "
        f"workspace=`{occurrence.get('workspace_id')}`",
        f"- passage_content_hash: "
        f"`{occurrence['identities'].get('passage_content_hash')}`",
        *label_lines(occurrence),
        f'- {date_label(occurrence, str)}',
        '',
        '## Current occurrence',
        '',
        occurrence.get('content') or '',
        '',
        f"_{payload.get('lineage_note')}_",
    ]
    lines.extend(_context_lines(payload.get('context') or {}, shown))
    return lines


def _context_lines(context, shown):
    lines = []
    if context.get('unavailable'):
        from daecore.memory.evidence_inspection import SOURCE_CONTEXT_UNAVAILABLE

        lines += ['', f'_{SOURCE_CONTEXT_UNAVAILABLE}_']
    siblings = context.get('siblings') or []
    # A preview cut to nothing still exists, so test for the block, not its text.
    section = context.get('section') if 'content' in (context.get('section') or {}) else None
    if section is not None or siblings:
        lines += ['', f"## Current source context ({term.count(len(siblings), 'sibling')})"]
        if section is not None:
            lines += ['', _context_preview(section, 600)]
        for sibling in siblings:
            # A passage under no heading, in a records file or before a text file's first heading, has no label.
            label = f" ({sibling['section_path']})" if sibling.get('section_path') else ''
            lines.append(
                f"- `{shown(sibling.get('id'))}`{label}: "
                f"{date_label(sibling, str)}; "
                f"{_context_preview(sibling, 160)}"
            )
    return lines


def _context_preview(block: dict, limit: int) -> str:
    """A context preview within the command line's own allowance, saying when text is left out."""
    from daecore.documents.excerpts import bounded_prefix

    content = block.get('content') or ''
    text = bounded_prefix(content, limit)
    if block.get('shortened') or text != content:
        note = f"_(shortened from {block.get('original_chars', len(content))} characters)_"
        text = f'{text} {note}' if text else note
    return text
