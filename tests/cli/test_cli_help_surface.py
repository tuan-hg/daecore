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


def test_default_help_hides_dev_only_commands() -> None:
    result = _run_cli('--help')

    assert result.returncode == 0
    commands = _screen_commands(result.stdout)
    assert {'install', 'setup', 'doctor', 'runtime'} <= commands
    for hidden in ('restart', 'serve', 'verify', 'archon'):
        assert hidden not in commands
        assert f'    {hidden}' not in result.stdout
    # Hidden is not retired: the sync, refresh, and runtime findings that print
    # `daecore restart` must still name a command that parses.
    from daecore.cli.parser import build_parser
    assert build_parser().parse_args(['restart']).cmd == 'restart'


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
        'restart',
        'verify',
    ):
        assert visible in commands
    assert 'archon' not in commands


def test_internal_machine_bridges_never_appear_in_help() -> None:
    for env in (None, {'DAECORE_SHOW_DEV': '1'}):
        root = _run_cli('--help', env=env)
        assert root.returncode == 0
        commands = _screen_commands(root.stdout)
        assert 'maintenance' not in commands
        assert '_context-bind' not in commands
        # A hand-started `serve` bypasses the spawn guard and lifecycle lease.
        assert 'serve' not in commands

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


def test_retired_top_level_commands_are_not_parseable() -> None:
    for command in ('_adoption-record', '_adoption-summary', '_config-migrate', 'console'):
        result = _run_cli(command)
        assert result.returncode != 0
        assert command not in _screen_commands(_run_cli('--help').stdout)


def test_default_memory_help_hides_dev_only_subcommands() -> None:
    result = _run_cli('memory', '--help')

    assert result.returncode == 0
    commands = _screen_commands(result.stdout)
    assert {'search', 'reclassify', 'map'} <= commands
    for hidden in (
        'revert-correction',
        'maintain',
    ):
        assert hidden not in commands
        assert f'    {hidden}' not in result.stdout


def test_show_dev_reveals_memory_dev_only_subcommands() -> None:
    result = _run_cli('memory', '--help', env={'DAECORE_SHOW_DEV': '1'})

    assert result.returncode == 0
    commands = _screen_commands(result.stdout)
    for visible in (
        'revert-correction',
        'maintain',
    ):
        assert visible in commands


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


def test_absorb_and_report_stats_have_no_config_selector() -> None:
    absorb = _run_cli('absorb', '--help')
    assert absorb.returncode == 0
    assert '--yes' in absorb.stdout
    for retired in (('--dry-run',), ('--json',), ('--config', 'alternate.toml')):
        assert retired[0] not in absorb.stdout
        result = _run_cli('absorb', *retired)
        assert result.returncode != 0, retired
    report = _run_cli('reports', 'stats', '--help')
    assert report.returncode == 0
    assert '--config' not in report.stdout


def test_bare_reports_accepts_the_stats_json_mode() -> None:
    from daecore.cli.parser import build_parser

    args = build_parser().parse_args(['reports', '--json'])

    assert args.reports_cmd == 'stats'
    assert args.json is True


def test_root_help_offers_no_lifecycle_fence_override() -> None:
    """The kill switch has no per-invocation escape hatch to advertise."""
    from daecore.cli.parser import build_parser

    assert '--while-disabled' not in build_parser().format_help()


def test_update_help_describes_automatic_normal_data_convergence() -> None:
    result = _run_cli('update', '--help')

    assert result.returncode == 0
    assert 'complete any required index rebuild or memory restamp' in result.stdout
    assert 'never chooses the clean-room --cold path' in result.stdout
    assert 'exits 3' not in result.stdout
    assert '--verbose' not in result.stdout
