"""Human rendering for the exact `search --inspect` response."""
from __future__ import annotations

import json

from daecore.evidence_identity import EvidenceIdentityError, abbreviate


def render_inspection_markdown(payload: dict) -> str:
    lane = payload.get('lane')
    peers: list[str] = [str(payload.get('reference') or '')]
    lineage = payload.get('lineage') or {}
    peers.extend(
        str(value)
        for value in (
            lineage.get('chain_head'),
            lineage.get('superseded_by'),
            *(lineage.get('merge_of') or []),
        )
        if value
    )
    peers.extend(
        str(prior.get('memory_id'))
        for prior in (lineage.get('predecessors') or [])
        if prior.get('memory_id')
    )
    record = payload.get('record') or {}
    annotations = (
        lineage.get('annotations')
        if lineage
        else (record.get('metadata') or {}).get('annotations')
    ) or []
    for annotation in annotations:
        peers.extend(
            str(value)
            for value in (
                annotation.get('event_id'),
                *(annotation.get('evidence_refs') or []),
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
        str(sibling.get('chunk_id'))
        for sibling in (context.get('siblings') or [])
        if sibling.get('chunk_id')
    )

    def shown(value) -> str:
        if not value:
            return ''
        try:
            return abbreviate(str(value), among=peers)
        except EvidenceIdentityError:
            return str(value)

    lines = [f"# Evidence: {shown(payload.get('reference'))}", '', f'- lane: `{lane}`']
    if lane in ('owned_memory', 'mirrored_memory'):
        record = payload['record']
        lines += [
            f"- current: `{record['current']}`",
            f"- revision_identity: `{record['revision_identity']}`",
            f"- kind: `{record.get('kind')}`",
            f"- origin: `{record['origin']}"
            + (f".{record['origin_subtype']}" if record.get('origin_subtype') else '')
            + f"` standing=`{record['standing']}` governance=`{record['governance']}`",
            f"- content_types: `{', '.join(record['content_types'])}` "
            f"(classifier=`{record['classifier_version']}`, tau=`{record['tau_version']}`)",
            '',
            '## Content',
            '',
            record['content'],
            '',
        ]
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
                    f"- `{annotation.get('at')}` by `{annotation.get('runtime')}` "
                    f"(`{shown(annotation.get('event_id'))}`): {content}"
                )
                evidence_refs = annotation.get('evidence_refs') or []
                if evidence_refs:
                    lines.append(
                        '  - evidence: '
                        + ', '.join(f'`{shown(ref)}`' for ref in evidence_refs)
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
                f"- tier: `{lifecycle.get('effective_tier')}` "
                f"(mode=`{lifecycle.get('tier_mode')}`)",
                f"- attention: `{lifecycle.get('attention')}`",
                f"- dormant_at: `{lifecycle.get('dormant_at')}`",
                f"- auto_long_until: `{lifecycle.get('auto_long_until')}`",
                f"- basis event: `{lifecycle.get('basis_event_type')}` at "
                f"`{lifecycle.get('basis_event_at')}` "
                f"(`{shown(lifecycle.get('basis_event_id'))}`)",
                f"- policy: `{lifecycle.get('policy_id')}`",
                '',
                lifecycle.get('reason') or '',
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
                    f"({credit}) focus=`{row.get('focus')}`: "
                    f"{(row.get('query') or '')[:120]}"
                )
            lines.append('')
        if lineage:
            lines += ['## Lineage', '', f"- chain_head: `{shown(lineage['chain_head'])}`"]
            if lineage.get('superseded_by'):
                lines.append(f"- superseded_by: `{shown(lineage['superseded_by'])}`")
            for prior in lineage.get('predecessors') or []:
                lines.append(
                    f"- predecessor `{shown(prior['memory_id'])}` "
                    f"superseded_at `{prior['superseded_at']}`"
                )
            if lineage.get('merge_of'):
                lines.append(
                    f"- merge_of: `{', '.join(shown(item) for item in lineage['merge_of'])}`"
                )
            lines.append('')
        elif payload.get('lineage_note'):
            lines += [f"_{payload['lineage_note']}_", '']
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
            f"- content_types: `{', '.join(occurrence.get('content_types') or [])}` "
            f"(classifier=`{occurrence.get('classifier_version')}`)",
            '',
            '## Current occurrence',
            '',
            occurrence.get('content') or '',
            '',
            f"_{payload.get('lineage_note')}_",
        ]
        context = payload.get('context') or {}
        siblings = context.get('siblings') or []
        if context.get('parent_excerpt') or siblings:
            lines += ['', f"## Current source context ({len(siblings)} sibling(s))"]
            if context.get('parent_excerpt'):
                lines += ['', context['parent_excerpt'][:600]]
            for sibling in siblings:
                label = sibling.get('section_path') or sibling.get('passage_ordinal')
                lines.append(
                    f"- `{shown(sibling.get('chunk_id'))}` ({label}): "
                    f"{(sibling.get('excerpt') or '')[:160]}"
                )
    return '\n'.join(lines) + '\n'


__all__ = ['render_inspection_markdown']
