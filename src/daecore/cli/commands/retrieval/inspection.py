"""Human rendering for the exact `search --inspect` response."""
from __future__ import annotations

import json

from daecore import term
from daecore.evidence_dates import date_label
from daecore.evidence_identity import EvidenceIdentityError, abbreviate


def _label_lines(item: dict) -> list[str]:
    if 'classification' not in item:
        return []
    state = item.get('classification')
    if state == 'unavailable':
        return ['- classification: unavailable (no classifier is staged)']
    if item.get('content_types') is None:
        reason = 'pending' if state == 'pending' else 'unknown (labels could not be read)'
        return [f'- classification: {reason}']
    return [f"- content_types: `{', '.join(item['content_types'])}` "
            f"(classifier=`{item.get('classifier_version')}`, tau=`{item.get('tau_version')}`)"]


def render_inspection_markdown(payload: dict) -> str:
    lane = payload.get('lane')
    peers: list[str] = [str(payload.get('id') or '')]
    peers.extend((payload.get('expanded_bodies') or {}).keys())
    lineage = payload.get('lineage') or {}
    correction = (payload.get('read_facts') or {}).get('correction') or {}
    peers.extend(
        str(value)
        for value in (
            correction.get('current_id'), correction.get('replaced_by'),
        )
        if value
    )
    for event in [*correction.get('events', ()), *lineage.get('events', ())]:
        peers.extend([event['correction_id'], *event['replaces']])
        if event.get('replacement'):
            peers.append(event['replacement'])
    retirement = payload.get('retirement') or {}
    adoption = payload.get('adoption') or retirement.get('adoption') or {}
    peers.extend(value for value in (retirement.get('current_id'), retirement.get('correction_id'),
                                     adoption.get('event_id'), adoption.get('memory_id')) if value)
    annotations = (payload.get('annotations') or {}).get('active') or []
    for annotation in annotations:
        peers.extend(
            str(value)
            for value in (
                annotation.get('event_id'),
                *(entry.get('target_id') for entry in annotation.get('citations') or []),
            )
            if value
        )
    events = payload.get('events') or {}
    for event in events.get('rows') or []:
        peers.extend(
            str(value)
            for value in (event.get('event_id'), event.get('record_id'))
            if value
        )
    context = payload.get('context') or {}
    peers.extend(
        str(sibling.get('id'))
        for sibling in (context.get('siblings') or [])
        if sibling.get('id')
    )

    def shown(value) -> str:
        if not value:
            return ''
        try:
            return abbreviate(str(value), among=peers)
        except EvidenceIdentityError:
            return str(value)

    lines = [f"# Evidence: {shown(payload.get('id'))}", '', f'- lane: `{lane}`']
    if lane == 'source_document':
        document = payload['document']
        lines += [
            f"- source: `{document['source_path']}` section=`{document['section_path']}`",
            f"- corpus_state: `{document['corpus_state']}`",
            f'- {date_label(document, str)}',
            '', '## Indexed text', '', document['content'], '',
        ]
    elif lane in ('owned_memory', 'mirrored_memory'):
        record = payload['record']
        lines += [
            f"- current: `{record['current']}`",
            f"- revision_identity: `{record['revision_identity']}`",
            f"- origin: `{record['origin']}"
            + (f".{record['origin_subtype']}" if record.get('origin_subtype') else '')
            + f"` governance=`{record['governance']}`",
            *_label_lines(record),
            f'- {date_label(record, str)}',
            '',
            '## Content',
            '',
            record['content'],
            '',
        ]
        if retirement:
            lines += ['## Retirement', '', f"- state: `{retirement['state']}`"]
            if retirement.get('retired_at'):
                lines.append(f"- retired at: `{retirement['retired_at']}`")
            if retirement.get('correction_id'):
                lines.append(f"- correction: `{shown(retirement['correction_id'])}`")
            if retirement.get('reason') is not None:
                lines.append('- reason: ' + json.dumps(retirement['reason'], ensure_ascii=False))
            if retirement.get('current_id'):
                lines.append(f"- current replacement: `{shown(retirement['current_id'])}`")
            if retirement.get('readoption_blocked'):
                lines.append(f"- readoption unavailable: `{retirement['readoption_blocked']}`")
            lines.append('')
        if adoption:
            lines += ['## Adoption', '', f"- event: `{shown(adoption['event_id'])}`",
                      f"- adopted memory: `{shown(adoption['memory_id'])}` at `{adoption['at']}`",
                      '- reason: ' + json.dumps(adoption.get('reason'), ensure_ascii=False), '']
        continuity = record.get('continuity')
        continuity_summary = (
            continuity.get('summary') if isinstance(continuity, dict) else None
        )
        if continuity_summary:
            lines += ['## Continuity', '', str(continuity_summary), '']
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
        lifecycle = payload.get('lifecycle')
        if lifecycle:
            lines += [
                '## Lifecycle',
                '',
                f"- tier: `{lifecycle.get('effective_tier')}`",
                f"- attention: `{lifecycle.get('attention')}`",
                f"- dormant_at: `{lifecycle.get('dormant_at')}`",
                f"- auto_long_until: `{lifecycle.get('auto_long_until')}`",
                f"- basis event: `{lifecycle.get('basis_event_type')}` at "
                f"`{lifecycle.get('basis_event_at')}` "
                f"(`{shown(lifecycle.get('basis_event_id'))}`)",
                f"- policy: `{lifecycle.get('policy_id')}`",
                '',
                *(f'- {lifecycle[key]}' for key in ('attention_reason', 'tier_reason', 'basis_reason')
                  if lifecycle.get(key)),
                '',
            ]
        delivered = payload.get('delivered_queries') or {}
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
                credit = 'credit' if row.get('lifecycle_credit') else 'no credit'
                lines.append(
                    f"- `{row.get('created_at')}` rank {row.get('final_rank')} "
                    f"({credit}) focus=`{row.get('focus')}`"
                )
            lines.append('')
        names = payload.get('code_references') or {}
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
        if correction:
            lines += ['## Corrections', '', f"- successor resolution: {correction['resolution']}"]
            for key, label in (('replaced_by', 'immediate replacement'), ('current_id', 'current successor')):
                if correction.get(key):
                    lines.append(f"- {label}: `{shown(correction[key])}`")
            history = lineage or correction
            for event in history.get('events', ()):
                lines.append(f"- `{shown(event['correction_id'])}` {event['operation']} at `{event['at']}`: {event['reason']}")
                lines.append(f"  replaces: {', '.join(shown(item) for item in event['replaces']) or 'unavailable'}")
            retained = history.get('corrections_with_forgotten_predecessors', ())
            if retained:
                lines.extend(('', '### Corrections with forgotten predecessors', ''))
                for decision in retained:
                    lines.append(f"- `{shown(decision['correction_id'])}` {decision['operation']} "
                                 f"at `{decision['at']}`: {decision['reason']}")
            if history.get('complete') is False or (not lineage and history.get('relationships_shown') != history.get('relationships_total')):
                lines.append('- More correction relationships remain; use the inspect tool with include=["lineage"].')
            lines.append('')
        elif lane == 'mirrored_memory':
            from daecore.memory.evidence_inspection import OWNED_ONLY_NOTE

            lines += [f'_{OWNED_ONLY_NOTE}_', '']
        if payload.get('expanded_bodies'):
            lines += ['## Related bodies', '']
            for reference, content in payload['expanded_bodies'].items():
                dates = payload.get('body_dates', {}).get(reference, {})
                lines += [f'### {shown(reference)}', '', date_label(dates, str), '', content, '']
        lines += [
            f"## Events ({events.get('total', 0)} retained; showing "
            f"{events.get('returned', 0)})",
            '',
        ]
        for event in events.get('rows') or []:
            reason = event.get('reason') or ''
            lines.append(
                f"- `{event['created_at']}` `{event['event_type']}` {reason}".rstrip()
            )
        if events.get('continuation'):
            lines += [
                '',
                f"_more events: rerun with --cursor {events['continuation']}_",
            ]
    else:
        occurrence = payload['occurrence']
        lines += [
            f"- source: `{occurrence.get('source')}` path=`{occurrence.get('source_path')}` "
            f"section=`{occurrence.get('section_path')}`",
            f"- corpus_state: `{occurrence.get('corpus_state')}` "
            f"workspace=`{occurrence.get('workspace_id')}`",
            f"- passage_content_hash: "
            f"`{occurrence['identities'].get('passage_content_hash')}`",
            *_label_lines(occurrence),
            f'- {date_label(occurrence, str)}',
            '',
            '## Current occurrence',
            '',
            occurrence.get('content') or '',
            '',
            f"_{payload.get('lineage_note')}_",
        ]
        context = payload.get('context') or {}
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
    return '\n'.join(lines) + '\n'


def _context_preview(block: dict, limit: int) -> str:
    """A context preview within the command line's own allowance, saying when text is left out."""
    from daecore.documents.excerpts import bounded_prefix

    content = block.get('content') or ''
    text = bounded_prefix(content, limit)
    if block.get('shortened') or text != content:
        note = f"_(shortened from {block.get('original_chars', len(content))} characters)_"
        text = f'{text} {note}' if text else note
    return text


__all__ = ['render_inspection_markdown']
