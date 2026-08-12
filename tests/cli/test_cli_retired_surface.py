"""Retired CLI leaves are absent from both help and parsing."""
from daecore.cli.parser import build_parser
from tests.cli.test_cli_help_surface import _run_cli, _screen_commands


def test_retired_memory_leaves_are_not_parseable() -> None:
    # Retired verbs must be gone from parsing, not merely hidden.
    for verb in (
        'synthesize', 'budget', 'graph', 'compact',
        'bootstrap-golden', 'eval-context', 'capture-context', 'baseline',
        'eval', 'export-training',
    ):
        result = _run_cli('memory', verb, env={'DAECORE_SHOW_DEV': '1'})
        assert result.returncode == 2, verb
        assert f"unknown command '{verb}'" in result.stderr, verb


def test_discover_is_not_parseable() -> None:
    result = _run_cli('discover', env={'DAECORE_SHOW_DEV': '1'})

    assert result.returncode == 2
    assert "unknown command 'discover'" in result.stderr


def test_reports_help_hides_telemetry_instrumentation() -> None:
    result = _run_cli('reports', '--help')

    assert result.returncode == 0
    commands = _screen_commands(result.stdout)
    assert {'stats', 'ingestion', 'explain', 'inspect'} <= commands
    for hidden in ('telemetry', 'near-dup-shadow'):
        assert hidden not in commands
    # The retired shapes are gone from parsing entirely.
    for verb in ('oci', 'routing', 'observability', 'info'):
        result = _run_cli('reports', verb, env={'DAECORE_SHOW_DEV': '1'})
        assert result.returncode == 2, verb
        assert f"unknown command '{verb}'" in result.stderr, verb


def test_singular_report_is_not_parseable() -> None:
    result = _run_cli('report', 'stats')

    assert result.returncode == 2
    assert "unknown command 'report'" in result.stderr


def test_bare_reports_parses_as_stats() -> None:
    args = build_parser().parse_args(['reports'])

    assert args.cmd == 'reports'
    assert args.reports_cmd == 'stats'
    assert callable(args.reports_func)


def test_runtime_help_hides_dev_only_escape_hatches() -> None:
    result = _run_cli('runtime', '--help')
    assert result.returncode == 0
    commands = _screen_commands(result.stdout)
    assert {'rollback', 'versions', 'warm'} <= commands
    assert 'hosts' not in commands
    dev = _run_cli('runtime', '--help', env={'DAECORE_SHOW_DEV': '1'})
    dev_commands = _screen_commands(dev.stdout)
    assert 'hosts' in dev_commands
