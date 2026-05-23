"""Phase 2c help-surface tests for public vs dev-only CLI verbs."""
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


def _usage_commands(stdout: str) -> set[str]:
    flattened = ' '.join(stdout.splitlines())
    match = re.search(r'\{([^}]+)\}', flattened)
    assert match is not None
    return set(match.group(1).split(','))


def test_default_help_hides_dev_only_commands() -> None:
    result = _run_cli('--help')

    assert result.returncode == 0
    commands = _usage_commands(result.stdout)
    assert {'install', 'setup', 'doctor'} <= commands
    for hidden in (
        'init',
        'serve',
        'bootstrap-golden-set',
        'maintain',
        'train',
        'publish',
    ):
        assert hidden not in commands
        assert f'    {hidden}' not in result.stdout


def test_show_dev_reveals_dev_only_commands() -> None:
    result = _run_cli('--help', env={'DAECORE_SHOW_DEV': '1'})

    assert result.returncode == 0
    commands = _usage_commands(result.stdout)
    for visible in (
        'init',
        'serve',
        'bootstrap-golden-set',
        'maintain',
        'train',
        'publish',
    ):
        assert visible in commands


def test_hidden_init_command_still_works_by_name() -> None:
    result = _run_cli('init', '--help')

    assert result.returncode == 0
    assert '--auto' in result.stdout
    assert '--template' in result.stdout


def test_default_memory_help_hides_dev_only_subcommands() -> None:
    result = _run_cli('memory', '--help')

    assert result.returncode == 0
    commands = _usage_commands(result.stdout)
    assert {'search', 'conflicts', 'budget', 'graph', 'compact'} <= commands
    for hidden in (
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
    commands = _usage_commands(result.stdout)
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


def test_hidden_memory_subcommands_still_work_by_name() -> None:
    result = _run_cli('memory', 'eval', '--help')

    assert result.returncode == 0
    assert '--golden' in result.stdout
