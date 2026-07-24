"""Native-import inventory and detach command contracts."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from daecore.cli import exit_codes, native_import_commands
from daecore.cli.parser import build_parser
from daecore.memory.native_import import NativeDetachPlan, NativeImportFamily
from daecore.operations.registry import cli_entrypoint_path


def test_import_list_markdown_renders_family_and_source(monkeypatch, capsys):
    monkeypatch.setattr(native_import_commands, '_load_config', lambda _args: object())
    monkeypatch.setattr(
        native_import_commands,
        'list_native_import_families',
        lambda _config: [
            NativeImportFamily(
                family='imported:codex',
                kind='codex',
                record_count=2,
                source_paths=('C:/Users/example/.codex/memories',),
                last_sync_at=None,
                consent_enabled=False,
                transient_unavailable_records=0,
            ),
        ],
    )

    code = native_import_commands.cmd_store_import_list(
        SimpleNamespace(format='markdown')
    )

    captured = capsys.readouterr()
    assert code == exit_codes.OK
    assert captured.err == ''
    assert 'imported:codex' in captured.out
    assert '2 record(s); detached' in captured.out
    assert 'C:/Users/example/.codex/memories' in captured.out


def test_import_list_json_uses_one_machine_data_channel(monkeypatch, capsys):
    monkeypatch.setattr(native_import_commands, '_load_config', lambda _args: object())
    monkeypatch.setattr(
        native_import_commands,
        'list_native_import_families',
        lambda _config: [
            NativeImportFamily(
                family='imported:codex',
                kind='codex',
                record_count=3,
                source_paths=('C:/Users/example/.codex/memories',),
                last_sync_at='2030-01-01T00:00:00Z',
                consent_enabled=True,
                transient_unavailable_records=1,
            ),
        ],
    )

    code = native_import_commands.cmd_store_import_list(
        SimpleNamespace(format='json')
    )

    captured = capsys.readouterr()
    assert code == exit_codes.OK
    assert captured.err == ''
    payload = json.loads(captured.out)
    assert payload['families'][0]['family'] == 'imported:codex'
    assert payload['families'][0]['record_count'] == 3
    assert 'lifecycle:' not in captured.out


def test_import_list_failure_stays_machine_parseable(monkeypatch, capsys):
    monkeypatch.setattr(native_import_commands, '_load_config', lambda _args: object())
    monkeypatch.setattr(
        native_import_commands,
        'list_native_import_families',
        lambda _config: (_ for _ in ()).throw(RuntimeError('key unavailable')),
    )

    code = native_import_commands.cmd_store_import_list(
        SimpleNamespace(format='json')
    )

    captured = capsys.readouterr()
    assert code == exit_codes.FAILED
    assert captured.err == ''
    assert json.loads(captured.out) == {
        'error': 'key unavailable',
        'ok': False,
        'operation': 'native import inventory failed',
    }


def test_import_detach_json_dry_run_never_mutates(monkeypatch, capsys):
    plan = NativeDetachPlan(
        family='imported:codex',
        record_ids=('mem-1', 'mem-2'),
        source_paths=('C:/Users/example/.codex/memories',),
        consent_enabled=True,
    )
    monkeypatch.setattr(native_import_commands, '_load_config', lambda _args: object())
    monkeypatch.setattr(
        native_import_commands,
        'plan_native_import_detach',
        lambda _config, _family: plan,
    )
    monkeypatch.setattr(
        native_import_commands,
        'detach_native_import_family',
        lambda *_args: pytest.fail('dry-run must not detach'),
    )

    code = native_import_commands.cmd_store_import_detach(SimpleNamespace(
        family='codex',
        dry_run=True,
        yes=False,
        format='json',
    ))

    captured = capsys.readouterr()
    assert code == exit_codes.OK
    assert captured.err == ''
    payload = json.loads(captured.out)
    assert payload == {
        'dry_run': True,
        'plan': {
            'consent_enabled': True,
            'family': 'imported:codex',
            'record_count': 2,
            'record_ids': ['mem-1', 'mem-2'],
            'source_paths': ['C:/Users/example/.codex/memories'],
        },
    }


def test_import_detach_yes_applies_exact_reviewed_plan(monkeypatch, capsys):
    plan = NativeDetachPlan(
        family='imported:codex',
        record_ids=('mem-1',),
        source_paths=('C:/Users/example/.codex/memories',),
        consent_enabled=True,
    )
    applied = []
    monkeypatch.setattr(native_import_commands, '_load_config', lambda _args: object())
    monkeypatch.setattr(
        native_import_commands,
        'plan_native_import_detach',
        lambda _config, _family: plan,
    )
    monkeypatch.setattr(
        native_import_commands,
        'detach_native_import_family',
        lambda _config, resolved: applied.append(resolved) or 1,
    )

    code = native_import_commands.cmd_store_import_detach(SimpleNamespace(
        family='codex',
        dry_run=False,
        yes=True,
        format='markdown',
    ))

    captured = capsys.readouterr()
    assert code == exit_codes.OK
    assert applied == [plan]
    assert 'detached imported:codex; deleted 1 imported record(s)' in captured.out


def test_import_is_a_namespace_without_the_retired_flat_archive_form():
    parser = build_parser()
    archive = parser.parse_args(['store', 'import', 'archive', 'backup.tar.gz'])
    inventory = parser.parse_args(['store', 'import', 'list'])
    detach = parser.parse_args([
        'store', 'import', 'detach', 'imported:codex', '--dry-run',
    ])

    assert cli_entrypoint_path(archive) == 'store import archive'
    assert cli_entrypoint_path(inventory) == 'store import list'
    assert cli_entrypoint_path(detach) == 'store import detach'
    with pytest.raises(SystemExit) as exc_info:
        parser.parse_args(['store', 'import', 'backup.tar.gz'])
    assert exc_info.value.code == exit_codes.USAGE
