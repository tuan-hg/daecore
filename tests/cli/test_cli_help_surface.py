"""Help-surface tests for public vs dev-only CLI verbs."""
from __future__ import annotations

import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


def _run_cli(*args: str, env: dict[str, str] | None = None) -> subprocess.CompletedProcess[str]:
    run_env = os.environ.copy()
    src_path = str(ROOT / 'src')
    existing_pythonpath = run_env.get('PYTHONPATH')
    run_env['PYTHONPATH'] = (
        src_path if not existing_pythonpath else src_path + os.pathsep + existing_pythonpath
    )
    if env:
        run_env.update(env)
    return subprocess.run(
        [sys.executable, '-m', 'daecore', *args],
        cwd=ROOT,
        env=run_env,
        text=True,
        # The CLI reconfigures its streams to UTF-8 (cli/__init__); decoding
        # with the platform codepage would mojibake every non-ASCII glyph.
        encoding='utf-8',
        capture_output=True,
        check=False,
    )


def _screen_commands(stdout: str) -> set[str]:
    """First token of each aligned member row on a designed help screen.

    The argparse brace-wall is dead; the command inventory lives in the
    screens' two-space-indented ``name  description`` rows.
    """
    commands = set()
    for line in stdout.splitlines():
        match = re.match(r'^  (\S+)\s{2,}\S', line)
        if match:
            commands.add(match.group(1))
    return commands


def test_refresh_is_hidden_from_normal_and_developer_help() -> None:
    """Refresh stays callable; findings print its spelling. Help never lists it."""
    from daecore.cli.parser import build_parser

    for extra in ((), ('--all',)):
        result = _run_cli('--help', *extra)
        assert result.returncode == 0
        commands = _screen_commands(result.stdout)
        assert 'refresh' not in commands
        assert '    refresh' not in result.stdout
    assert build_parser().parse_args(['refresh']).cmd == 'refresh'
    assert build_parser().parse_args(['refresh', '--all', '--cold']).rebuild_global is True


def test_default_help_hides_dev_only_commands() -> None:
    result = _run_cli('--help')

    assert result.returncode == 0
    commands = _screen_commands(result.stdout)
    assert {'setup', 'doctor', 'update'} <= commands
    for hidden in ('install', 'restart', 'serve', 'models', 'archon'):
        assert hidden not in commands
        assert f'    {hidden}' not in result.stdout
    # Hidden is not retired: the sync and refresh findings that print
    # `daecore restart` must still name a command that parses.
    from daecore.cli.parser import build_parser
    assert build_parser().parse_args(['restart']).cmd == 'restart'


@pytest.mark.parametrize('flags', [('--help', '--all'), ('--all', '--help'), ('-h', '--all')])
def test_all_help_reveals_advanced_commands(flags) -> None:
    result = _run_cli(*flags)

    assert result.returncode == 0
    commands = _screen_commands(result.stdout)
    assert 'restart' in commands
    assert 'verify' not in commands
    assert 'maintenance' not in commands
    assert 'archon' not in commands


def test_internal_machine_bridges_never_appear_in_help() -> None:
    for extra in ((), ('--all',)):
        root = _run_cli('--help', *extra)
        assert root.returncode == 0
        commands = _screen_commands(root.stdout)
        assert 'maintenance' not in commands
        assert '_context-bind' not in commands
        # A hand-started `serve` bypasses the spawn guard and lifecycle lease.
        assert 'serve' not in commands
        assert 'relocate' not in commands

        recovery = _run_cli('memory', 'restore', '--help', *extra)
        assert recovery.returncode == 0 and '--dry-run' in recovery.stdout

        for retired in ('maintenance', 'verify'):
            command = _run_cli(retired, '--help', *extra)
            assert command.returncode == 2
            assert f"'{retired}' is not a" in command.stderr


def test_internal_commands_never_appear_in_typo_suggestions() -> None:
    for argv, hidden in (
        (('maintenanc',), 'maintenance'),
        (('verif',), 'verify'),
        (('memory', 'restor'), 'restore'),
    ):
        result = _run_cli(*argv)
        assert result.returncode != 0
        assert hidden not in result.stderr


def test_default_memory_help_hides_dev_only_subcommands() -> None:
    result = _run_cli('memory', '--help')

    assert result.returncode == 0
    commands = _screen_commands(result.stdout)
    assert commands == {'revert', 'send', 'receive', 'backup'}


def test_all_help_reveals_advanced_memory_subcommands() -> None:
    result = _run_cli('memory', '--help', '--all')

    assert result.returncode == 0
    commands = _screen_commands(result.stdout)
    assert commands == {
        'revert', 'send', 'receive', 'backup',
        'reclassify',
    }

    command_result = _run_cli(
        'memory', 'attribute', '--help', '--all',
    )
    assert command_result.returncode != 0
    assert "'attribute' is not a" in command_result.stderr


def test_add_has_no_config_selector() -> None:
    absorb = _run_cli('add', '--help')
    assert absorb.returncode == 0
    assert '--yes' in absorb.stdout
    assert '--dry-run' in absorb.stdout and '--json' in absorb.stdout
    for retired in (('--config', 'alternate.toml'),):
        assert retired[0] not in absorb.stdout
        result = _run_cli('add', *retired)
        assert result.returncode != 0, retired




def test_root_help_offers_no_lifecycle_fence_override() -> None:
    """The kill switch has no per-invocation escape hatch to advertise."""
    from daecore.cli.parser import build_parser

    assert '--while-disabled' not in build_parser().format_help()


@pytest.mark.parametrize('columns', [40, 80, 100, 140])
def test_update_help_describes_automatic_normal_data_convergence(columns) -> None:
    result = _run_cli('update', '--help', env={'COLUMNS': str(columns)})

    assert result.returncode == 0
    help_text = ' '.join(result.stdout.split())
    assert 'finishes any index rebuild or memory reclassification it needs' in help_text
    assert 'never starts a from-scratch rebuild on its own' in help_text
    assert 'exits 3' not in result.stdout
    assert '--verbose' not in result.stdout



def test_retired_help_environment_variable_cannot_reveal_commands():
    result = _run_cli('--help', env={'DAECORE_SHOW_DEV': '1'})
    assert result.returncode == 0
    assert 'restart' not in _screen_commands(result.stdout)


@pytest.mark.parametrize('argv', [('--all',), ('--all', 'status')])
def test_root_all_without_help_is_a_usage_error(argv):
    result = _run_cli(*argv)
    assert result.returncode == 2
    assert not result.stdout


def test_all_help_does_not_reinterpret_literal_arguments():
    ordinary = _run_cli('--help', '--', '--all')
    assert ordinary.returncode == 0
    assert 'restart' not in _screen_commands(ordinary.stdout)
    result = _run_cli('memory', '--', '--help', '--all')
    assert result.returncode == 2
    assert not result.stdout


@pytest.mark.parametrize('argv', [
    ('--all', 'setup', '--help'), ('setup', '--all', '--help'),
    ('setup', '--help', '--all'),
])
def test_all_help_reaches_the_delegated_setup_parser(argv):
    result = _run_cli(*argv)
    assert result.returncode == 0
    assert result.stdout.startswith('daecore setup\n')
    assert '--host' in result.stdout and '--confirm-detected' in result.stdout
    assert not result.stderr
