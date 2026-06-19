"""`daecore inspect salience`.

Procedural rules are operator-authored only — no MCP tool can create one.
Tests seed rules directly via `MemoryStore.remember` to exercise inspect and
engine paths without the retired keyword-seeding CLI.
"""
from __future__ import annotations

import types
from pathlib import Path

import daecore
from daecore.cli.salience_commands import cmd_inspect_salience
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


def _remember_procedural_rule(store, *, domain: str, keyword: str) -> None:
    store.remember(
        content=(
            f"Touches {domain.replace('_', ' ')} ('{keyword}'): recall prior "
            f'lessons and resolved errors for known traps before editing.'
        ),
        memory_kind=MemoryKind.PROCEDURAL.value,
        trigger_condition={
            'content_pattern': keyword,
            'cooldown_seconds': 600,
            'max_fires_per_session': 3,
        },
        epistemic_class=EpistemicClass.CONFIRMED.value,
        action_vector='recommend',
        source='manual-source',
        scope=None,
        confidence=1.0,
        metadata={'salience_seed_domain': domain, 'salience_seed_keyword': keyword},
    )


def _procedural(store):
    return [r for r in store.list_records() if r.memory_kind == MemoryKind.PROCEDURAL.value]


def test_procedural_rule_fires_through_engine(tmp_path, monkeypatch):
    store = _store(tmp_path, monkeypatch)
    _remember_procedural_rule(store, domain='money_movement', keyword='ledger')
    _remember_procedural_rule(store, domain='money_movement', keyword='payout')
    rules = _procedural(store)

    class _Backend:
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
    _remember_procedural_rule(store, domain='money_movement', keyword='ledger')
    args = types.SimpleNamespace(
        config=str(tmp_path / 'daecore.toml'), format='markdown',
        home=str(tmp_path / 'home'),
        under_firing=False, aging=False, proposed=False, relay_skips=False,
    )
    assert cmd_inspect_salience(args) == 0
    out = capsys.readouterr().out
    assert 'Salience rules' in out and 'money_movement' in out
    args.under_firing = True
    cmd_inspect_salience(args)
    assert 'money_movement' in capsys.readouterr().out
    args.under_firing = False
    args.proposed = True
    cmd_inspect_salience(args)
    assert 'empty in v1' in capsys.readouterr().out


def test_no_mcp_tool_can_author_procedural_rules():
    tools_dir = Path(daecore.__file__).resolve().parent / 'server' / 'tools'
    for f in sorted(tools_dir.glob('*.py')):
        src = f.read_text(encoding='utf-8')
        assert 'memory_kind' not in src, f'{f.name} references memory_kind'
        assert 'trigger_condition' not in src, f'{f.name} references trigger_condition'
