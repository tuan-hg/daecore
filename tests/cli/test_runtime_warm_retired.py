"""`runtime warm` is retired completely: absent from help AND from parsing.

No alias, no dev-gated escape hatch — model preparation moved to
`daecore models prepare`, and the daemon owns in-memory loading.
"""
from tests.cli.test_cli_help_surface import _run_cli, _screen_commands


def test_runtime_help_hides_dev_only_escape_hatches() -> None:
    result = _run_cli('runtime', '--help')
    assert result.returncode == 0
    commands = _screen_commands(result.stdout)
    assert {'rollback', 'versions'} <= commands
    # `runtime warm` is retired without an alias; models moved to their own
    # noun group. `hosts` stays dev-gated: hidden by default, visible with
    # DAECORE_SHOW_DEV — while `warm` stays gone even there.
    assert 'warm' not in commands
    assert 'hosts' not in commands
    dev = _run_cli('runtime', '--help', env={'DAECORE_SHOW_DEV': '1'})
    dev_commands = _screen_commands(dev.stdout)
    assert 'hosts' in dev_commands
    assert 'warm' not in dev_commands


def test_runtime_warm_is_not_parseable() -> None:
    result = _run_cli('runtime', 'warm', env={'DAECORE_SHOW_DEV': '1'})
    assert result.returncode == 2
    assert "unknown command 'warm'" in result.stderr
