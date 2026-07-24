"""CLI behavior for operator inspect commands."""
from __future__ import annotations

from types import SimpleNamespace

from daecore.cli import inspect_commands
from daecore.memory.inspection import MemoryInspectionError


def _record(memory_id: str, content: str) -> dict[str, object]:
    return {
        'id': memory_id,
        'tier': 'short',
        'attention': 'established',
        'content_types': ['observation'],
        'origin': 'authored',
        'origin_subtype': 'agent',
        'workspace_id': None,
        'facet_confidence': 0.7,
        'strength': 0.55,
        'created_at': '2026-05-22T00:00:00Z',
        'updated_at': '2026-05-22T00:00:00Z',
        'content': content,
        'tags': [],
        'evidence': {},
        'metadata': {},
        'linked_memory_ids': [],
        'distinct_recall_queries': [],
        'superseded_by': None,
    }


def test_cmd_inspect_record_outputs_json(monkeypatch, capsys):
    config = SimpleNamespace()
    calls: dict[str, object] = {}

    def _inspect(config_arg, memory_id):
        calls['inspect'] = (config_arg, memory_id)
        return {
            'kind': 'memory_record_inspection',
            'memory_id': memory_id,
            'record': _record(memory_id, 'hello'),
            'events': [],
            'edges': [],
            'linked_records': [],
            'audit_log': 'archon.jsonl',
        }

    monkeypatch.setattr(inspect_commands, '_load_config', lambda _args: config)
    monkeypatch.setattr(inspect_commands, 'inspect_memory_record', _inspect)

    args = SimpleNamespace(
        inspect_target='record',
        memory_id='mem_123',
        format='json',
    )

    assert inspect_commands.cmd_inspect(args) == 0
    assert calls['inspect'] == (config, 'mem_123')
    assert '"memory_id": "mem_123"' in capsys.readouterr().out


def test_cmd_inspect_accepts_direct_memory_id_shortcut(monkeypatch, capsys):
    monkeypatch.setattr(inspect_commands, '_load_config', lambda _args: SimpleNamespace())
    monkeypatch.setattr(
        inspect_commands,
        'inspect_memory_record',
        lambda _config, memory_id: {
            'kind': 'memory_record_inspection',
            'memory_id': memory_id,
            'record': _record(memory_id, 'shortcut'),
            'events': [],
            'edges': [],
            'linked_records': [],
            'audit_log': 'archon.jsonl',
        },
    )

    args = SimpleNamespace(
        inspect_target='mem_shortcut',
        memory_id=None,
        format='markdown',
    )

    assert inspect_commands.cmd_inspect(args) == 0
    out = capsys.readouterr().out
    assert '# Memory record mem_shortcut' in out
    assert 'shortcut' in out


def test_cmd_inspect_reports_missing_record(monkeypatch, capsys):
    monkeypatch.setattr(inspect_commands, '_load_config', lambda _args: SimpleNamespace())

    def _missing(_config, _memory_id):
        raise MemoryInspectionError('memory record not found: mem_missing')

    monkeypatch.setattr(inspect_commands, 'inspect_memory_record', _missing)

    args = SimpleNamespace(
        inspect_target='record',
        memory_id='mem_missing',
        format='markdown',
    )

    assert inspect_commands.cmd_inspect(args) == 1
    assert 'memory record not found' in capsys.readouterr().err
