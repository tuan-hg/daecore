"""Markdown for retirement, adoption, correction decisions and related bodies."""
from __future__ import annotations

import json

from daecore.evidence_dates import date_label


def retirement_lines(payload, shown):
    lines = []
    retirement = payload.get('retirement') or {}
    adoption = payload.get('adoption') or retirement.get('adoption') or {}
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
    return lines


def correction_lines(payload, shown):
    lines = []
    lane = payload['lane']
    lineage = payload.get('lineage') or {}
    correction = (payload.get('read_facts') or {}).get('correction') or {}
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
    return lines


def body_lines(payload, shown):
    lines = []
    if payload.get('expanded_bodies'):
        lines += ['## Related bodies', '']
        for reference, content in payload['expanded_bodies'].items():
            dates = payload.get('body_dates', {}).get(reference, {})
            lines += [f'### {shown(reference)}', '', date_label(dates, str), '', content, '']
    return lines


def event_lines(events):
    lines = [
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
    return lines
