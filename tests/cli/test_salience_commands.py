"""`daecore report inspect salience` — the fire/nudge/skip decision view.

Inference is the sole firing model (no explicit procedural rules), so the
inspect surface renders recent decisions from the salience audit log.
"""
from __future__ import annotations

import json
import types
from pathlib import Path

import daecore
from daecore.cli.salience_commands import cmd_inspect_salience
from daecore.observability import salience_audit


def _seed_log(tmp_path, monkeypatch):
    log = tmp_path / 'salience_decisions.jsonl'
    monkeypatch.setenv('DAECORE_SALIENCE_LOG', '1')
    monkeypatch.setenv('DAECORE_SALIENCE_LOG_PATH', str(log))
    salience_audit.append_decision(decision='fire', top_score=0.92, token_cost=40, fired=1)
    salience_audit.append_decision(decision='nudge', top_score=0.1, token_cost=20,
                                   reasons=('below_relevance',))
    salience_audit.append_decision(decision='skip', reasons=('below_floor',))
    return log


def _args(tmp_path, **over):
    base = dict(
        config=str(tmp_path / 'daecore.toml'), format='markdown',
        home=str(tmp_path / 'home'), salience_limit=None,
        aging=False, proposed=False, relay_skips=False,
    )
    base.update(over)
    return types.SimpleNamespace(**base)


def test_inspect_salience_renders_decisions(tmp_path, monkeypatch, capsys):
    _seed_log(tmp_path, monkeypatch)
    assert cmd_inspect_salience(_args(tmp_path)) == 0
    out = capsys.readouterr().out
    assert 'Salience decisions' in out
    assert 'fire' in out and 'nudge' in out and 'skip' in out
    assert 'below_relevance' in out


def test_inspect_salience_json_format(tmp_path, monkeypatch, capsys):
    _seed_log(tmp_path, monkeypatch)
    assert cmd_inspect_salience(_args(tmp_path, format='json')) == 0
    payload = json.loads(capsys.readouterr().out)
    decisions = [d['decision'] for d in payload['decisions']]
    assert set(decisions) == {'fire', 'nudge', 'skip'}


def test_inspect_salience_empty_log(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv('DAECORE_SALIENCE_LOG', '1')
    monkeypatch.setenv('DAECORE_SALIENCE_LOG_PATH', str(tmp_path / 'absent.jsonl'))
    assert cmd_inspect_salience(_args(tmp_path)) == 0
    assert 'no firing decisions logged yet' in capsys.readouterr().out


def test_inspect_salience_deferred_flags_empty(tmp_path, monkeypatch, capsys):
    _seed_log(tmp_path, monkeypatch)
    cmd_inspect_salience(_args(tmp_path, proposed=True))
    assert 'empty in v1' in capsys.readouterr().out


def test_no_mcp_tool_can_author_procedural_rules():
    # The firing-rule authoring path was retired; no MCP tool may stamp the
    # procedural memory_kind or any (now-removed) trigger payload.
    tools_dir = Path(daecore.__file__).resolve().parent / 'server' / 'tools'
    for f in sorted(tools_dir.glob('*.py')):
        src = f.read_text(encoding='utf-8')
        assert 'memory_kind' not in src, f'{f.name} references memory_kind'
        assert 'trigger_condition' not in src, f'{f.name} references trigger_condition'
