"""`daecore salience seed` + `daecore inspect salience`.

Seeded rules are GLOBAL, manual-source, user_confirmed procedural rules — the
acceptance test proves one fires end-to-end through the real engine (floor +
scope + trigger all correct). Also pins the subagent-write-refusal invariant:
no MCP tool path can author a procedural rule.
"""
from __future__ import annotations

import types
from pathlib import Path

import daecore
from daecore.cli.salience_commands import cmd_inspect_salience, seed_salience_rules
from daecore.config import load_config
from daecore.memory import MemoryStore
from daecore.memory.coordinates import EpistemicClass, MemoryKind
from daecore.salience.engine import SalienceEngine
from daecore.salience.situation import SituationVector


def _store(tmp_path, monkeypatch) -> MemoryStore:
    monkeypatch.setenv('DAECORE_HOME', str(tmp_path / 'home'))
    monkeypatch.setenv('DAECORE_MEMORY_HOME', str(tmp_path / 'mem'))
    (tmp_path / 'docs').mkdir(exist_ok=True)
    (tmp_path / 'docs' / 'lessons.md').write_text('# Lessons\n', encoding='utf-8')
    toml = tmp_path / 'daecore.toml'
    toml.write_text(
        'schema_version = 1\n'
        '[security]\nencrypt_at_rest = false\n'
        '[[sources]]\nname = "lessons"\npath = "docs/lessons.md"\nparser = "markdown_section"\n',
        encoding='utf-8',
    )
    return MemoryStore(load_config(toml))


def _procedural(store):
    return [r for r in store.list_records() if r.memory_kind == MemoryKind.PROCEDURAL.value]


def test_seed_creates_global_user_confirmed_procedural_rules(tmp_path, monkeypatch):
    store = _store(tmp_path, monkeypatch)
    domains = {'money_movement': ['ledger', 'payout'], 'auth_session': ['jwt', 'oauth']}
    res = seed_salience_rules(store, domains)
    assert res == {'created': 4, 'skipped': 0}  # one rule per (domain, keyword)
    rules = _procedural(store)
    assert len(rules) == 4
    for r in rules:
        assert r.epistemic_class == EpistemicClass.USER_CONFIRMED.value  # clears the floor
        assert r.source == 'manual-source'
        assert r.scope is None  # global — applies in every project
        assert r.action_vector == 'recommend'
        # content_pattern is a literal keyword (matcher does substring, not regex)
        meta = r.metadata or {}
        domain, keyword = meta.get('salience_seed_domain'), meta.get('salience_seed_keyword')
        assert domain in domains and keyword in domains[domain]
        assert r.trigger_condition.get('content_pattern') == keyword


def test_seed_is_idempotent(tmp_path, monkeypatch):
    store = _store(tmp_path, monkeypatch)
    domains = {'money_movement': ['ledger']}
    assert seed_salience_rules(store, domains)['created'] == 1
    second = seed_salience_rules(store, domains)
    assert second == {'created': 0, 'skipped': 1}
    assert len(_procedural(store)) == 1


def test_seed_skips_empty_keyword_domains(tmp_path, monkeypatch):
    store = _store(tmp_path, monkeypatch)
    res = seed_salience_rules(store, {'good': ['ledger'], 'empty': [], 'bad': [None, '']})
    assert res['created'] == 1 and res['skipped'] == 2


def test_seeded_rule_fires_through_engine(tmp_path, monkeypatch):
    # ACCEPTANCE: a seeded rule is fire-eligible end-to-end (floor + scope +
    # trigger). The engine scope differs from the rule's None (global) scope, so
    # this also proves global rules fire in any project.
    store = _store(tmp_path, monkeypatch)
    seed_salience_rules(store, {'money_movement': ['ledger', 'payout']})
    rules = _procedural(store)

    class _Backend:  # empty retrieval — only the explicit seeded rule can fire
        def memory_items(self, query, *, limit):
            return []

        def load_record(self, memory_id):
            return None

        def corpus_hits(self, query, *, limit):
            return []

    eng = SalienceEngine(_Backend(), scope='any-other-project', rules_provider=lambda: rules)
    res = eng.evaluate(SituationVector(
        prompt='harden the ledger posting path',
        session_id='s1', zone='ledger', recent_edit_paths=('ledger/x.py',),
    ))
    assert res.fired, res.reasons
    assert res.fired_rule_ids
    assert 'money movement' in res.system_reminder.lower()


def test_inspect_salience_renders_rules_and_flags(tmp_path, monkeypatch, capsys):
    store = _store(tmp_path, monkeypatch)
    seed_salience_rules(store, {'money_movement': ['ledger']})
    args = types.SimpleNamespace(
        config=str(tmp_path / 'daecore.toml'), format='markdown',
        home=str(tmp_path / 'home'),
        under_firing=False, aging=False, proposed=False, relay_skips=False,
    )
    assert cmd_inspect_salience(args) == 0
    out = capsys.readouterr().out
    assert 'Salience rules' in out and 'money_movement' in out
    # under-firing: the seeded rule has 0 lifetime fires → listed.
    args.under_firing = True
    cmd_inspect_salience(args)
    assert 'money_movement' in capsys.readouterr().out
    # proposer-driven view is empty in v1.
    args.under_firing = False
    args.proposed = True
    cmd_inspect_salience(args)
    assert 'empty in v1' in capsys.readouterr().out


def test_no_mcp_tool_can_author_procedural_rules():
    # The remember MCP tool exposes no memory_kind / trigger_condition,
    # so no MCP caller (subagent or not) can
    # author a fire-eligible procedural rule. Rules are seed/operator-only.
    tools_dir = Path(daecore.__file__).resolve().parent / 'server' / 'tools'
    for f in sorted(tools_dir.glob('*.py')):
        src = f.read_text(encoding='utf-8')
        assert 'memory_kind' not in src, f'{f.name} references memory_kind'
        assert 'trigger_condition' not in src, f'{f.name} references trigger_condition'
