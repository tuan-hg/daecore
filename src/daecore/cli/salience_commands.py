"""Salience operator CLI — `daecore salience seed` + `daecore inspect salience`.

``seed`` ingests the risk-domain taxonomy into fire-eligible procedural rules
(operator pedigree, so they clear the fail-closed pedigree floor). ``inspect``
renders the rules, their cross-session lifetime fire stats, and the live
SalienceReconciler state.

Seeded rules are GLOBAL (``scope=None``): generic risk-domain reminders apply in
every project the daemon serves, so a single seed covers all workspaces and no
fire can be a cross-project breach. The proposer-driven flags (``--aging`` /
``--proposed``) render empty until Periodic Feedback supplies the learning loop.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

from daecore import term
from daecore.cli.common import _load_config
from daecore.cli.inspect_commands import (
    _load_reconciler_snapshot,
    _resolve_inspect_home,
)
from daecore.memory import MemoryStore
from daecore.memory.coordinates import EpistemicClass, MemoryKind
from daecore.salience.stats import RuleFireStats

_SEED_DOMAIN_KEY = 'salience_seed_domain'
_SEED_KEYWORD_KEY = 'salience_seed_keyword'

# Fallback taxonomy when no risk-domains file is present — mirrors the shape the
# host injector ships (`DEFAULT_RISK_DOMAINS`). The real source is the project's
# generated `.claude/hooks/lib/daecore-risk-domains.json` (from daecore.toml).
_DEFAULT_RISK_DOMAINS = {
    'money_movement': ['webhook', 'ledger', 'payout', 'refund', 'settlement', 'payment', 'invoice'],
    'auth_session': ['auth', 'session', 'jwt', 'cookie', 'csrf', 'guard', 'mfa', 'oauth'],
    'data_schema': ['migration', 'schema', 'rls', 'trigger', 'partition', 'index', 'constraint'],
    'external_apis': ['stripe', 'plaid', 'oauth', 'twilio', 'sendgrid', 'aws', 'gcp', 'github'],
    'state_machine': ['transaction', 'state machine', 'idempoten', 'circuit breaker', 'retry', 'queue'],
    'privacy_security': ['pii', 'secret', 'token', 'credential', 'encrypt', 'sanitize', 'redact'],
}


def _load_risk_domains(args) -> dict:
    """Resolve the domain→keywords taxonomy: explicit file → project JSON → default."""
    path = getattr(args, 'risk_domains_file', None)
    if not path:
        project_dir = os.environ.get('CLAUDE_PROJECT_DIR') or os.getcwd()
        path = os.path.join(project_dir, '.claude', 'hooks', 'lib', 'daecore-risk-domains.json')
    try:
        data = json.loads(Path(path).read_text(encoding='utf-8'))
        domains = data.get('domains')
        if isinstance(domains, dict) and domains:
            return domains
    except (OSError, ValueError):
        pass
    return dict(_DEFAULT_RISK_DOMAINS)


def _seeded_pairs(store: MemoryStore) -> set[tuple[str, str]]:
    out: set[tuple[str, str]] = set()
    for record in store.list_records():
        if record.memory_kind != MemoryKind.PROCEDURAL.value:
            continue
        meta = record.metadata if isinstance(record.metadata, dict) else {}
        domain, keyword = meta.get(_SEED_DOMAIN_KEY), meta.get(_SEED_KEYWORD_KEY)
        if domain and keyword:
            out.add((domain, keyword))
    return out


def seed_salience_rules(store: MemoryStore, domains: dict) -> dict:
    """Create one GLOBAL procedural rule per (domain, keyword) not yet seeded.

    Idempotent — (domain, keyword) pairs already carrying a seed marker are
    skipped. One rule PER KEYWORD because the matcher does case-insensitive
    literal-substring matching (not regex, for ReDoS safety — see matcher.py),
    so a single content_pattern is one literal trigger term. Returns counts.
    """
    existing = _seeded_pairs(store)
    created = skipped = 0
    for domain, keywords in sorted(domains.items()):
        for raw in (keywords or []):
            if not (isinstance(raw, str) and raw.strip()):
                skipped += 1
                continue
            keyword = raw.strip()
            if (domain, keyword) in existing:
                skipped += 1
                continue
            store.remember(
                content=(
                    f"Touches {domain.replace('_', ' ')} ('{keyword}'): recall prior "
                    f'lessons and resolved errors for known traps before editing.'
                ),
                memory_kind=MemoryKind.PROCEDURAL.value,
                # Literal substring (matcher does no regex); cooldown + per-session
                # cap bound how often one keyword re-fires.
                trigger_condition={
                    'content_pattern': keyword,
                    'cooldown_seconds': 600,
                    'max_fires_per_session': 3,
                },
                # Operator pedigree → clears the fail-closed floor (canonical /
                # confirmed). engine.remember passes epistemic_class through
                # with no source-derivation, so it must be set explicitly.
                epistemic_class=EpistemicClass.CONFIRMED.value,
                action_vector='recommend',
                source='manual-source',
                scope=None,
                confidence=1.0,
                metadata={_SEED_DOMAIN_KEY: domain, _SEED_KEYWORD_KEY: keyword},
            )
            created += 1
    return {'created': created, 'skipped': skipped}


def _cmd_salience_seed(args) -> int:
    store = MemoryStore(_load_config(args))
    result = seed_salience_rules(store, _load_risk_domains(args))
    term.summary(
        f"salience seed  created={result['created']} skipped={result['skipped']}",
        stream=sys.stdout,
    )
    print(term.style(
        "  global procedural rules; existing seeds left intact",
        'dim', stream=sys.stdout,
    ))
    return 0


def cmd_salience(args) -> int:
    action = getattr(args, 'salience_action', None)
    if action == 'seed':
        return _cmd_salience_seed(args)
    print(f'ERROR: unknown salience action: {action!r} (try `daecore salience seed`)',
          file=sys.stderr)
    return 1


# --- inspect salience -------------------------------------------------------

def _salience_rules(store: MemoryStore) -> list:
    return [r for r in store.list_records() if r.memory_kind == MemoryKind.PROCEDURAL.value]


def _render_salience_markdown(rules, stats_by_id, snapshot, *, under_firing_only) -> str:
    lines = ['# Salience rules', '']
    if not rules:
        lines.append('_no procedural (firing) rules — run `daecore salience seed`._')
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
                f"| `{rule.id}` | {domain} | {fires} | `{last}` | "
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
