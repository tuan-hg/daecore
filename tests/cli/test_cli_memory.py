"""CLI wiring tests for delegated setup/install and memory subcommands."""

from __future__ import annotations

import sys
import types
from pathlib import Path

import pytest


def _stub_deps() -> None:
    if 'sqlite_vec' not in sys.modules:
        m = types.ModuleType('sqlite_vec')
        m.load = lambda _c: None
        m.serialize_float32 = lambda v: v
        sys.modules['sqlite_vec'] = m


_stub_deps()
from daecore import cli  # noqa: E402
from daecore.cli.parser import build_parser  # noqa: E402
from daecore.memory.schema import MemoryTier  # noqa: E402


@pytest.mark.parametrize('argv', [
    ['remember', 'a note', '--tier', 'working'],
    ['memory', 'search', 'needle', '--tier', 'working'],
])
def test_tier_flag_rejects_removed_working_tier(argv: list[str]) -> None:
    # WORKING was removed from MemoryTier; the CLI --tier vocabulary must not
    # advertise it. argparse must reject 'working' at parse time, before
    # cmd_remember / cmd_memory_search reach MemoryTier(args.tier) (which would
    # otherwise raise ValueError on a stale literal).
    with pytest.raises(SystemExit):
        build_parser().parse_args(argv)


@pytest.mark.parametrize(('argv', 'expected_tier'), [
    (['remember', 'a note', '--tier', 'short'], 'short'),
    (['remember', 'a note', '--tier', 'long'], 'long'),
    (['remember', 'a note'], 'short'),
    (['memory', 'search', 'needle', '--tier', 'long'], 'long'),
])
def test_tier_flag_accepts_surviving_tiers(argv: list[str], expected_tier: str) -> None:
    ns = build_parser().parse_args(argv)
    assert ns.tier == expected_tier
    assert ns.tier in {t.value for t in MemoryTier}


@pytest.mark.parametrize('subcommand', ['setup', 'install'])
def test_delegated_subcommands_receive_global_config_before_subcommand(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    subcommand: str,
) -> None:
    config = tmp_path / 'custom.toml'
    seen: list[list[str]] = []

    if subcommand == 'setup':
        from daecore.setup import cli as setup_cli
        monkeypatch.setattr(setup_cli, 'main', lambda argv: seen.append(list(argv)) or 0)
    else:
        from daecore.setup import install
        monkeypatch.setattr(install, 'main', lambda argv: seen.append(list(argv)) or 0)

    monkeypatch.setattr(
        sys,
        'argv',
        ['daecore', '--config', str(config), subcommand, '--yes'],
    )

    with pytest.raises(SystemExit) as exc:
        cli.main()
    assert exc.value.code == 0  # main always exits with the handler's rc
    assert seen == [['--config', str(config), '--yes']]


@pytest.mark.parametrize('subcommand', ['setup', 'install'])
def test_delegated_subcommand_config_overrides_global_config(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    subcommand: str,
) -> None:
    global_config = tmp_path / 'global.toml'
    local_config = tmp_path / 'local.toml'
    seen: list[list[str]] = []

    if subcommand == 'setup':
        from daecore.setup import cli as setup_cli
        monkeypatch.setattr(setup_cli, 'main', lambda argv: seen.append(list(argv)) or 0)
    else:
        from daecore.setup import install
        monkeypatch.setattr(install, 'main', lambda argv: seen.append(list(argv)) or 0)

    monkeypatch.setattr(
        sys,
        'argv',
        [
            'daecore',
            '--config',
            str(global_config),
            subcommand,
            '--config',
            str(local_config),
            '--yes',
        ],
    )

    with pytest.raises(SystemExit) as exc:
        cli.main()
    assert exc.value.code == 0  # main always exits with the handler's rc
    assert seen == [['--config', str(local_config), '--yes']]


@pytest.mark.parametrize(
    ('argv', 'handler_name', 'expected'),
    [
        (
            ['daecore', 'memory', 'search', 'needle', '--limit', '3'],
            'cmd_memory_search',
            {'memory_cmd': 'search', 'query': 'needle', 'limit': 3},
        ),
        (
            ['daecore', 'memory', 'decay', '--apply'],
            'cmd_memory_decay',
            {'memory_cmd': 'decay', 'apply': True},
        ),
        (
            ['daecore', 'memory', 'compact'],
            'cmd_memory_compact',
            {'memory_cmd': 'compact', 'apply': False},
        ),
        (
            ['daecore', 'memory', 'sync-native', '--confirm-detected', '--format', 'json'],
            'cmd_memory_sync_native',
            {'memory_cmd': 'sync-native', 'confirm_detected': True, 'format': 'json'},
        ),
        (
            ['daecore', 'memory', 'revert-correction', 'corr_123', '--reason', 'oops'],
            'cmd_correction_revert',
            {'cmd': 'memory', 'memory_cmd': 'revert-correction', 'correction_id': 'corr_123', 'reason': 'oops'},
        ),
        (
            ['daecore', 'store', 'export', '--format', 'portable', 'backup.jsonl'],
            'cmd_export',
            {'cmd': 'store', 'store_cmd': 'export', 'format': 'portable', 'archive': 'backup.jsonl'},
        ),
        (
            ['daecore', 'store', 'import', 'backup.jsonl', '--force'],
            'cmd_import',
            {'cmd': 'store', 'store_cmd': 'import', 'archive': 'backup.jsonl', 'force': True},
        ),
        (
            ['daecore', 'store', 'backup', '--force', 'full-backup'],
            'cmd_backup',
            {'cmd': 'store', 'store_cmd': 'backup', 'path': 'full-backup', 'force': True},
        ),
        (
            [
                'daecore',
                'store',
                'restore',
                'full-backup',
                '--force',
                '--confirm-key-migration',
            ],
            'cmd_restore',
            {
                'cmd': 'store',
                'store_cmd': 'restore',
                'path': 'full-backup',
                'force': True,
                'confirm_key_migration': True,
            },
        ),
        (
            ['daecore', 'report', 'inspect', 'record', 'mem_123', '--format', 'json'],
            'cmd_inspect',
            {
                'cmd': 'report',
                'report_cmd': 'inspect',
                'inspect_target': 'record',
                'memory_id': 'mem_123',
                'format': 'json',
            },
        ),
        (
            ['daecore', 'report', 'inspect', 'mem_123'],
            'cmd_inspect',
            {
                'cmd': 'report',
                'report_cmd': 'inspect',
                'inspect_target': 'mem_123',
                'memory_id': None,
                'format': 'markdown',
            },
        ),
        (
            ['daecore', 'store', 'forget', '--scope', 'repo'],
            'cmd_forget',
            {
                'cmd': 'store',
                'store_cmd': 'forget',
                'scope': 'repo',
                'before': None,
                'by': 'created_at',
                'all': False,
                'status': None,
                'cancel': None,
                'execute_due': False,
            },
        ),
        (
            ['daecore', 'store', 'forget', '--before', '2025-01-01', '--by', 'observed_at'],
            'cmd_forget',
            {
                'cmd': 'store',
                'store_cmd': 'forget',
                'scope': None,
                'before': '2025-01-01',
                'by': 'observed_at',
                'all': False,
                'status': None,
                'cancel': None,
                'execute_due': False,
            },
        ),
        (
            ['daecore', 'store', 'forget', '--status'],
            'cmd_forget',
            {
                'cmd': 'store',
                'store_cmd': 'forget',
                'status': '',
            },
        ),
        (
            ['daecore', 'store', 'forget', '--cancel', 'fg_123'],
            'cmd_forget',
            {
                'cmd': 'store',
                'store_cmd': 'forget',
                'cancel': 'fg_123',
            },
        ),
        (
            ['daecore', 'store', 'forget', '--all'],
            'cmd_forget',
            {
                'cmd': 'store',
                'store_cmd': 'forget',
                'all': True,
            },
        ),
        (
            ['daecore', 'store', 'recover', '--from', 'snapshot-dir'],
            'cmd_recover',
            {
                'cmd': 'store',
                'store_cmd': 'recover',
                'snapshot': 'snapshot-dir',
            },
        ),
        (
            # The --incremental command-mode is retired (refresh = always a full
            # deliberate rebuild; the live per-chunk delta is the watcher's job).
            # A bare `refresh` dispatches to cmd_refresh.
            ['daecore', 'refresh'],
            'cmd_refresh',
            {
                'cmd': 'refresh',
            },
        ),
    ],
)
def test_cli_commands_dispatch_to_expected_handler(
    monkeypatch: pytest.MonkeyPatch,
    argv: list[str],
    handler_name: str,
    expected: dict[str, object],
) -> None:
    seen: list[object] = []

    def _handler(args) -> int:
        seen.append(args)
        return 0

    monkeypatch.setattr(cli, handler_name, _handler)
    monkeypatch.setattr(sys, 'argv', argv)

    with pytest.raises(SystemExit) as exc:
        cli.main()

    assert exc.value.code == 0
    assert len(seen) == 1
    args = seen[0]
    for attr, value in expected.items():
        assert getattr(args, attr) == value
