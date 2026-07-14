"""Salience operator CLI — `daecore report inspect salience`.

Renders recent fire/nudge/skip firing decisions from the salience audit log.
Inference is the sole firing model (no explicit procedural rules), so the view
is the decision stream, not a rule inventory.
"""
from __future__ import annotations

from daecore.cli import data, exit_codes
from daecore.observability import salience_audit

_DEFAULT_LIMIT = 50


def _render_channel_rollup(entries) -> list[str]:
    """Per-lane spend summary: evaluations, fires, total tokens charged, and
    avg tokens/fire per firing lane (prompt / tool / code). The tuning view —
    shows which lane consumes the shared session budget so per-channel caps can
    be set from evidence rather than guessed."""
    agg: dict[str, dict[str, int]] = {}
    for e in entries:
        row = agg.setdefault(e.get('channel') or '-',
                             {'evals': 0, 'fires': 0, 'tokens': 0})
        row['evals'] += 1
        row['tokens'] += int(e.get('token_cost', 0) or 0)
        if e.get('decision') == 'fire':
            row['fires'] += 1
    lines = ['## Per-lane spend', '',
             '| channel | evals | fires | tokens | avg tokens/fire |',
             '|---|---|---|---|---|']
    for ch in sorted(agg):
        r = agg[ch]
        avg = f"{r['tokens'] / r['fires']:.0f}" if r['fires'] else '-'
        lines.append(f"| {ch} | {r['evals']} | {r['fires']} | {r['tokens']} | {avg} |")
    lines.append('')
    return lines


def _render_salience_markdown(entries) -> str:
    lines = ['# Salience decisions', '']
    if not entries:
        lines.append('_no firing decisions logged yet._')
        return '\n'.join(lines) + '\n'
    lines.extend(_render_channel_rollup(entries))
    lines.append('| ts | decision | channel | top_score | tokens | fired | reasons |')
    lines.append('|---|---|---|---|---|---|---|')
    for e in entries:
        score = e.get('top_score')
        score_s = f'{score:.3f}' if isinstance(score, int | float) else '-'
        reasons = ', '.join(e.get('reasons') or []) or '-'
        lines.append(
            f"| `{e.get('ts', '-')}` | {e.get('decision', '-')} | {e.get('channel', '-')} | "
            f"{score_s} | {e.get('token_cost', 0)} | {e.get('fired', 0)} | {reasons} |"
        )
    return '\n'.join(lines) + '\n'


def cmd_inspect_salience(args) -> int:
    # Proposer-driven views are empty until the adaptive learning loop ships.
    for flag, label in (('aging', '--aging'), ('proposed', '--proposed'),
                        ('relay_skips', '--relay-skips')):
        if getattr(args, flag, False):
            data.emit(
                f'{label}: empty in v1 '
                '(proposer / relay-skip log land with Periodic Feedback).'
            )
            return exit_codes.OK
    limit = getattr(args, 'salience_limit', None) or _DEFAULT_LIMIT
    entries = salience_audit.read_entries(limit=limit)
    if getattr(args, 'format', None) == 'json':
        data.emit_json({'decisions': entries})
        return exit_codes.OK
    data.emit(_render_salience_markdown(entries), end='')
    return exit_codes.OK
