"""Help-surface tests for operator and internal CLI verbs."""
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
        [sys.executable, '-m', 'daecore.cli', *args],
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


def test_refresh_is_hidden_from_help() -> None:
    """Refresh stays callable; findings print its spelling. Help never lists it."""
    from daecore.cli.parser.builder import build_parser

    result = _run_cli('--help')
    assert result.returncode == 0
    commands = _screen_commands(result.stdout)
    assert 'refresh' not in commands
    assert '    refresh' not in result.stdout
    assert build_parser().parse_args(['refresh']).cmd == 'refresh'
    assert build_parser().parse_args(['refresh', '--all', '--cold']).rebuild_global is True


def test_default_help_lists_lifecycle_commands_and_hides_the_rest() -> None:
    result = _run_cli('--help')

    assert result.returncode == 0
    commands = _screen_commands(result.stdout)
    assert {'setup', 'doctor', 'update', 'enable', 'disable', 'restart'} <= commands
    for hidden in ('install', 'serve', 'models', 'archon'):
        assert hidden not in commands
        assert f'    {hidden}' not in result.stdout


def test_internal_machine_bridges_never_appear_in_help() -> None:
    root = _run_cli('--help')
    assert root.returncode == 0
    commands = _screen_commands(root.stdout)
    assert 'maintenance' not in commands
    assert '_context-bind' not in commands
    # A hand-started `serve` bypasses the spawn guard and lifecycle lease.
    assert 'serve' not in commands
    assert 'relocate' not in commands

    recovery = _run_cli('memory', 'restore', '--help')
    assert recovery.returncode == 0 and '--dry-run' in recovery.stdout

    for retired in ('maintenance', 'verify'):
        command = _run_cli(retired, '--help')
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


@pytest.mark.parametrize('installed', [False, True])
def test_default_memory_help_lists_every_operator_subcommand(configuration_authority, installed) -> None:
    from daecore.classifier.installation import publish_installation

    publish_installation(installed)
    result = _run_cli('memory', '--help')

    assert result.returncode == 0
    commands = _screen_commands(result.stdout)
    assert commands == ({'health', 'correct', 'revert', 'send', 'receive', 'backup'}
                        | ({'reclassify'} if installed else set()))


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
    from daecore.cli.parser.builder import build_parser

    assert '--while-disabled' not in build_parser().format_help()


@pytest.mark.parametrize('columns', [40, 80, 100, 140])
def test_update_help_describes_automatic_normal_data_convergence(columns) -> None:
    result = _run_cli('update', '--help', env={'COLUMNS': str(columns)})

    assert result.returncode == 0
    help_text = ' '.join(result.stdout.split())
    assert 'finishes any index rebuild it needs' in help_text
    assert 'reclassif' not in help_text
    assert 'never starts a from-scratch rebuild on its own' in help_text
    assert 'exits 3' not in result.stdout
    assert '--verbose' not in result.stdout


def test_retired_help_environment_variable_cannot_reveal_commands():
    result = _run_cli('memory', '--help', env={'DAECORE_SHOW_DEV': '1'})
    assert result.returncode == 0
    assert 'restore' not in _screen_commands(result.stdout)


@pytest.mark.parametrize('argv', [('--all',), ('--all', 'status')])
def test_root_all_without_help_is_a_usage_error(argv):
    result = _run_cli(*argv)
    assert result.returncode == 2
    assert not result.stdout


def test_all_help_does_not_reinterpret_literal_arguments():
    ordinary = _run_cli('memory', '--help', '--', '--all')
    assert ordinary.returncode == 0
    assert 'restore' not in _screen_commands(ordinary.stdout)
    for command in ('memory', 'setup'):
        result = _run_cli(command, '--', '--help', '--all')
        assert result.returncode == 2, command
        assert not result.stdout, command


def test_help_reaches_the_delegated_setup_parser():
    result = _run_cli('setup', '--help')
    assert result.returncode == 0
    assert result.stdout.startswith('daecore setup\n')
    assert '--host' in result.stdout and '--confirm-detected' in result.stdout
    assert not result.stderr


@pytest.mark.parametrize('installed', [False, True])
def test_search_focus_and_suggestions_follow_the_selected_classifier(configuration_authority, installed):
    from daecore.classifier.installation import publish_installation

    publish_installation(installed)
    result = _run_cli('search', '--help')
    assert result.returncode == 0
    assert ('--focus' in result.stdout) is installed
    if not installed:
        refused = _run_cli('search', 'text', '--focus', 'trap')
        assert refused.returncode == 2
        typo = _run_cli('memory', 'reclassif')
        assert 'reclassify' not in typo.stderr
