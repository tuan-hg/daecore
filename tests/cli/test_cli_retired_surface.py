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
    for verb in ('oci', 'routing', 'observability', 'info', 'near-dup-shadow'):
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


def test_runtime_group_is_not_parseable() -> None:
    # The whole group retired without aliases: rollback moved behind the
    # activation transaction, hosts behind `daecore setup`, and the
    # installed-target/history inventory left the product surface. The
    # historical `warm` and `reranker-diagnostics` spellings stay gone too.
    result = _run_cli('runtime', env={'DAECORE_SHOW_DEV': '1'})
    assert result.returncode == 2
    assert "unknown command 'runtime'" in result.stderr
    for tail in (
        ('runtime', 'rollback'),
        ('runtime', 'versions'),
        ('runtime', 'hosts'),
        ('runtime', 'warm'),
        ('runtime', 'reranker-diagnostics'),
    ):
        result = _run_cli(*tail, env={'DAECORE_SHOW_DEV': '1'})
        assert result.returncode == 2, tail
        assert "unknown command 'runtime'" in result.stderr, tail


def test_models_status_is_not_parseable() -> None:
    # `status` owns the concise serving posture and Doctor owns the model
    # evidence; the separate command retired without an alias, while the
    # exact `models prepare` recovery route still parses.
    result = _run_cli('models', 'status', env={'DAECORE_SHOW_DEV': '1'})
    assert result.returncode == 2
    assert "unknown command 'status'" in result.stderr
    assert build_parser().parse_args(['models', 'prepare']).models_cmd == 'prepare'


def test_models_group_is_absent_from_every_help_mode() -> None:
    # The group survives only to carry the exact hidden recovery leaf; no
    # help inventory — normal or developer — may list it or its member.
    for env in (None, {'DAECORE_SHOW_DEV': '1'}):
        result = _run_cli('--help', env=env)
        assert result.returncode == 0
        assert 'models' not in _screen_commands(result.stdout)
    group_help = _run_cli('models', '--help', env={'DAECORE_SHOW_DEV': '1'})
    assert group_help.returncode == 0
    assert 'prepare' not in _screen_commands(group_help.stdout)
