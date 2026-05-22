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

    assert cli.main() == 0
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

    assert cli.main() == 0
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
    ],
)
def test_memory_subcommands_dispatch_to_expected_handler(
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
