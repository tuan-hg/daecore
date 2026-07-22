"""Help-surface tests for public vs dev-only CLI verbs."""
from __future__ import annotations

import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def _run_cli(*args: str, env: dict[str, str] | None = None) -> subprocess.CompletedProcess[str]:
    run_env = os.environ.copy()
    run_env.pop('DAECORE_SHOW_DEV', None)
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


def test_default_help_hides_dev_only_commands() -> None:
    result = _run_cli('--help')

    assert result.returncode == 0
    commands = _screen_commands(result.stdout)
    assert {'install', 'setup', 'doctor', 'runtime'} <= commands
    for hidden in (
        'serve',
        'migrate-schema',
        'verify',
        'archon',
    ):
        assert hidden not in commands
        assert f'    {hidden}' not in result.stdout


def test_runtime_help_lists_rollback_and_versions() -> None:
    result = _run_cli('runtime', '--help')

    assert result.returncode == 0
    commands = _screen_commands(result.stdout)
    assert {'rollback', 'versions'} <= commands


def test_show_dev_reveals_dev_only_commands() -> None:
    result = _run_cli('--help', env={'DAECORE_SHOW_DEV': '1'})

    assert result.returncode == 0
    commands = _screen_commands(result.stdout)
    for visible in (
        'serve',
        'migrate-schema',
        'verify',
        'archon',
    ):
        assert visible in commands


def test_internal_machine_bridges_never_appear_in_help() -> None:
    for env in (None, {'DAECORE_SHOW_DEV': '1'}):
        root = _run_cli('--help', env=env)
        assert root.returncode == 0
        commands = _screen_commands(root.stdout)
        assert 'maintenance' not in commands
        assert '_context-bind' not in commands

        maintenance = _run_cli('maintenance', '--help', env=env)
        assert maintenance.returncode == 0
        maintenance_commands = _screen_commands(maintenance.stdout)
        assert 'status' not in maintenance_commands
        assert 'recover' not in maintenance_commands


def test_internal_commands_never_appear_in_typo_suggestions() -> None:
    for argv, hidden in (
        (('maintenanc',), 'maintenance'),
        (('maintenance', 'statuz'), 'status'),
    ):
        result = _run_cli(*argv)
        assert result.returncode != 0
        assert hidden not in result.stderr


def test_retired_adoption_bridges_are_not_parseable() -> None:
    for command in ('_adoption-record', '_adoption-summary'):
        result = _run_cli(command)
        assert result.returncode != 0
        assert command not in _screen_commands(_run_cli('--help').stdout)


def test_default_memory_help_hides_dev_only_subcommands() -> None:
    result = _run_cli('memory', '--help')

    assert result.returncode == 0
    commands = _screen_commands(result.stdout)
    assert {'search', 'reclassify', 'budget', 'graph', 'compact'} <= commands
    for hidden in (
        'conflicts',
        'apply-resolution',
        'revert-correction',
        'maintain',
        'synthesize',
        'bootstrap-golden',
        'eval',
        'eval-context',
        'capture-context',
        'baseline',
        'export-training',
    ):
        assert hidden not in commands
        assert f'    {hidden}' not in result.stdout


def test_show_dev_reveals_memory_dev_only_subcommands() -> None:
    result = _run_cli('memory', '--help', env={'DAECORE_SHOW_DEV': '1'})

    assert result.returncode == 0
    commands = _screen_commands(result.stdout)
    for visible in (
        'synthesize',
        'bootstrap-golden',
        'eval',
        'eval-context',
        'capture-context',
        'baseline',
        'export-training',
    ):
        assert visible in commands


def test_store_encrypt_help_limits_virtualized_fs_override() -> None:
    result = _run_cli('store', 'encrypt', '--help')

    assert result.returncode == 0
    assert 'name-based' in result.stdout
    assert 'does not override network' in result.stdout.lower()
    assert '--project' not in result.stdout
    assert '--all' not in result.stdout


def test_retired_store_attribute_is_not_registered() -> None:
    help_result = _run_cli(
        'store', '--help', env={'DAECORE_SHOW_DEV': '1'},
    )

    assert help_result.returncode == 0
    assert 'attribute' not in _screen_commands(help_result.stdout)

    command_result = _run_cli(
        'store', 'attribute', '--help', env={'DAECORE_SHOW_DEV': '1'},
    )
    assert command_result.returncode != 0
    assert "unknown command 'attribute'" in command_result.stderr


def test_hidden_memory_subcommands_still_work_by_name() -> None:
    result = _run_cli('memory', 'eval', '--help')

    assert result.returncode == 0
    assert '--golden' in result.stdout


def test_discover_and_report_info_help_document_the_config_flag() -> None:
    # `discover` and `report info` accept `--config` (it reaches the global,
    # position-independent flag injected by `_accept_config_after_subcommand`)
    # but declare no `--config` of their own, so their --help must not go
    # silent on it -- a suppressed injected flag would leave a working option
    # completely undocumented.
    for argv in (('discover', '--help'), ('report', 'info', '--help')):
        result = _run_cli(*argv)
        assert result.returncode == 0
        assert '--config' in result.stdout
        assert 'daecore.toml' in result.stdout
