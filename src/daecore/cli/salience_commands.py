"""Salience operator CLI — `daecore inspect salience`.

Renders recent fire/nudge/skip firing decisions from the salience audit log.
Inference is the sole firing model (no explicit procedural rules), so the view
is the decision stream, not a rule inventory.
"""
from __future__ import annotations

import json

from daecore.observability import salience_audit

_DEFAULT_LIMIT = 50


def _render_salience_markdown(entries) -> str:
    lines = ['# Salience decisions', '']
    if not entries:
        lines.append('_no firing decisions logged yet._')
        return '\n'.join(lines) + '\n'
    lines.append('| ts | decision | top_score | tokens | fired | reasons |')
    lines.append('|---|---|---|---|---|---|')
    for e in entries:
        score = e.get('top_score')
        score_s = f'{score:.3f}' if isinstance(score, (int, float)) else '-'
        reasons = ', '.join(e.get('reasons') or []) or '-'
        lines.append(
            f"| `{e.get('ts', '-')}` | {e.get('decision', '-')} | {score_s} | "
            f"{e.get('token_cost', 0)} | {e.get('fired', 0)} | {reasons} |"
        )
    return '\n'.join(lines) + '\n'


def cmd_inspect_salience(args) -> int:
    # Proposer-driven views are empty until the adaptive learning loop ships.
    for flag, label in (('aging', '--aging'), ('proposed', '--proposed'),
                        ('relay_skips', '--relay-skips')):
        if getattr(args, flag, False):
            print(f'{label}: empty in v1 (proposer / relay-skip log land with Periodic Feedback).')
            return 0
    limit = getattr(args, 'salience_limit', None) or _DEFAULT_LIMIT
    entries = salience_audit.read_entries(limit=limit)
    if getattr(args, 'format', None) == 'json':
        print(json.dumps({'decisions': entries}, indent=2, sort_keys=True))
        return 0
    print(_render_salience_markdown(entries), end='')
    return 0
