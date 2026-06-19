"""Salience operator CLI — `daecore inspect salience`.

Renders procedural firing rules, their cross-session lifetime fire stats,
and the live SalienceReconciler state.
"""
from __future__ import annotations

import json
import sys

from daecore.cli.common import _load_config
from daecore.cli.inspect_commands import (
    _load_reconciler_snapshot,
    _resolve_inspect_home,
)
from daecore.memory import MemoryStore
from daecore.memory.coordinates import MemoryKind
from daecore.salience.stats import RuleFireStats

_SEED_DOMAIN_KEY = 'salience_seed_domain'


def _salience_rules(store: MemoryStore) -> list:
    return [r for r in store.list_records() if r.memory_kind == MemoryKind.PROCEDURAL.value]


def _render_salience_markdown(rules, stats_by_id, snapshot, *, under_firing_only) -> str:
    lines = ['# Salience rules', '']
    if not rules:
        lines.append('_no procedural (firing) rules yet._')
    else:
        lines.append('| rule_id | domain | lifetime fires | last fired | scope |')
        lines.append('|---|---|---|---|---|')
        for rule in sorted(rules, key=lambda r: r.id):
            stat = stats_by_id.get(rule.id) or {}
            fires = int(stat.get('fire_count_lifetime') or 0)
            if under_firing_only and fires != 0:
                continue
            meta = rule.metadata if isinstance(rule.metadata, dict) else {}
            domain = meta.get(_SEED_DOMAIN_KEY) or '—'
            last = stat.get('last_fired_at') or '—'
            lines.append(
                f"| {rule.id} | {domain} | {fires} | `{last}` | "
                f"`{rule.scope or 'global'}` |"
            )
    state = '—'
    if snapshot:
        rec = (snapshot.get('reconcilers') or {}).get('SalienceReconciler') or {}
        state = rec.get('state', '—')
    lines += ['', f'SalienceReconciler state: `{state}`']
    return '\n'.join(lines) + '\n'


def cmd_inspect_salience(args) -> int:
    # Proposer-driven views are empty until the adaptive learning loop ships.
    for flag, label in (('aging', '--aging'), ('proposed', '--proposed'),
                        ('relay_skips', '--relay-skips')):
        if getattr(args, flag, False):
            print(f'{label}: empty in v1 (proposer / relay-skip log land with Periodic Feedback).')
            return 0
    config = _load_config(args)
    store = MemoryStore(config)
    rules = _salience_rules(store)
    stats_by_id = {s.get('rule_id'): s for s in RuleFireStats(store.backend).all()}
    snapshot = _load_reconciler_snapshot(_resolve_inspect_home(args))
    if getattr(args, 'format', None) == 'json':
        out = {
            'rules': [
                {
                    'rule_id': r.id,
                    'domain': (r.metadata or {}).get(_SEED_DOMAIN_KEY) if isinstance(r.metadata, dict) else None,
                    'scope': r.scope,
                    'stats': stats_by_id.get(r.id),
                }
                for r in sorted(rules, key=lambda r: r.id)
            ],
            'reconciler_state': (
                ((snapshot or {}).get('reconcilers') or {}).get('SalienceReconciler', {}).get('state')
            ),
        }
        print(json.dumps(out, indent=2, sort_keys=True))
        return 0
    print(_render_salience_markdown(
        rules, stats_by_id, snapshot,
        under_firing_only=getattr(args, 'under_firing', False),
    ), end='')
    return 0
